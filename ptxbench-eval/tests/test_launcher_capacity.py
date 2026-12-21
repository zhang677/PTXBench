"""Exercise batch cancellation with real workers/registry and simulated Docker."""

import io
import json
import threading
from types import SimpleNamespace

import pytest

from ptxbench_eval import launcher
from ptxbench_eval.registry import Registry


def capacity_event(*, retry=False, code="serverOverloaded"):
    return {
        "event": "codex_app_server",
        "payload": {
            "method": "error",
            "params": {
                "willRetry": retry,
                "error": {
                    "codexErrorInfo": code,
                    "message": "Selected model is at capacity. Please try a different model.",
                },
            },
        },
    }


@pytest.mark.parametrize("event", [
    {},
    {"event": "codex_app_server", "payload": None},
    {"event": "codex_app_server", "payload": {"method": "error", "params": None}},
    {"event": "codex_app_server", "payload": {
        "method": "error", "params": {"willRetry": False, "error": "at capacity"},
    }},
    {"event": "non_json_output", "text": "Selected model is at capacity."},
    capacity_event(retry=True),
    capacity_event(retry=None),
    capacity_event(retry=0),
    capacity_event(code="other"),
])
def test_only_structured_terminal_capacity_errors_abort(event):
    assert launcher._codex_capacity_error(event) is None


class FakeAgent:
    def __init__(self, *, events=(), before=None, hang=False, returncode=0, late=False):
        self.pid = 123
        self.stdin = io.StringIO()
        self.started = threading.Event()
        self.stopped = threading.Event()
        self.reaped = False
        self.hang = hang
        self.returncode = returncode
        self.late = late
        self.stdout = self.stream(events, before)

    def stream(self, events, before):
        self.started.set()
        if before is not None:
            before()
        for event in events:
            yield json.dumps(event) + "\n"
        if self.hang:
            assert self.stopped.wait(5), "active agent was never stopped"

    def wait(self):
        if self.hang:
            assert self.stopped.wait(5), "agent process was never stopped"
        self.reaped = True
        return self.returncode


class FakeWatcher:
    def __init__(self):
        self.returncode = None
        self.terminated = False
        self.on_wait = lambda: None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        self.on_wait()
        self.returncode = 0
        return 0


@pytest.fixture
def batch(tmp_path, monkeypatch):
    registry = Registry(tmp_path / "experiment")
    manifest = {
        "schema_version": 1,
        "task_id": "task",
        "definition": "gemm",
        "workload_uuid": "workload",
        "language": "cuda",
        "binding": "tvm-ffi",
        "nvcc_gencode": "arch=compute_90a,code=sm_90a",
        "target_hardware": ["H100"],
        "definition_payload": {"name": "gemm", "reference": "def run(a): return a"},
    }
    auth = tmp_path / "auth.json"
    auth.write_text('{"auth_mode":"chatgpt"}')
    config = {
        "agent": "codex", "model": "test-model", "agent_image": "test-image",
        "codex_auth_file": str(auth), "language": "cuda", "gateway_url": "http://test",
        "max_parallel": 2, "runs": [],
    }
    agents = {}
    started = []
    stops = []
    watcher = FakeWatcher()
    state = SimpleNamespace(
        registry=registry, config=config, agents=agents, started=started, stops=stops,
        watcher=watcher, on_stop=lambda names: None,
    )

    def add(run_id, **kwargs):
        token = registry.create_run(
            run_id=run_id, manifest=manifest, agent_prompt="task", token_budget=1000,
            harness="codex", model="test-model", prompt_tag="test",
        )
        (registry.root / "secrets" / f"{run_id}.token").write_text(token)
        registry.prompt_path(run_id).write_text("task")
        workspace = registry.root / "workspaces" / run_id
        workspace.mkdir()
        (workspace / "kernel.cu").write_text("// saved kernel\n")
        config["runs"].append({"run_id": run_id})
        agents[run_id] = FakeAgent(**kwargs)
        return agents[run_id]

    def popen(command, **kwargs):
        if command[0] != "docker":
            assert "ptxbench_eval.token_watcher" in command
            return watcher
        name = command[command.index("--name") + 1]
        run_id = next(key for key in agents if launcher._container_name(key) == name)
        started.append(run_id)
        return agents[run_id]

    def stop(command, **kwargs):
        assert command[:4] == ["docker", "stop", "-t", "10"]
        names = command[4:]
        stops.append(names)
        state.on_stop(names)
        for run_id in list(started):
            agent = agents[run_id]
            if launcher._container_name(run_id) in names:
                if agent.late:
                    # Docker run was spawned, but its container did not exist
                    # when the first stop reached the daemon.
                    agent.late = False
                else:
                    agent.stopped.set()
        return SimpleNamespace(returncode=0)

    state.add = add
    monkeypatch.setattr(launcher, "_registry_for_launch", lambda config: registry)
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setattr(launcher.subprocess, "run", stop)
    return state


@pytest.mark.parametrize("agent", ["codex", "codex-persistent", "claude-persistent", "agy"])
@pytest.mark.parametrize("disable_web", [True, False])
def test_cli_uses_exchange(batch, agent, disable_web):
    config = dict(batch.config, agent=agent, language="cutedsl", disable_web=disable_web)
    args = launcher._evaluator_container_args(config, "diag")
    assert "PTXBENCH_EVAL_EXCHANGE_DIR=/workspace/.ptxbench-eval-exchange" in args
    assert "PTXBENCH_RUN_ID=diag" in args
    assert "PTXBENCH_KERNEL_LANGUAGE=cutedsl" in args
    assert "--env-file" not in args
    assert not any(arg.startswith("PTXBENCH_GATEWAY_URL=") for arg in args)
    command = launcher._agent_argv(config, "test")
    if agent != "agy":
        assert ("--disable-web" in command) is disable_web
    assert "--evaluation-via-mcp" not in command


@pytest.mark.parametrize("late", [False, True])
def test_capacity_stops_active_and_queued_runs_preserving_results(batch, monkeypatch, late):
    active = batch.add("active", hang=True, returncode=143, late=late)

    def wait_for_active():
        assert active.started.wait(5)

    source = batch.add("source", events=[capacity_event()], before=wait_for_active, hang=True)
    batch.add("queued")
    batch.add("completed")
    batch.registry.update_run("completed", status="completed", best_speedup=2.1)
    completed = batch.registry.run_path("completed").read_bytes()
    saved = {
        path: path.read_bytes()
        for path in [
            batch.registry.trajectory_path(run_id)
            for run_id in batch.agents
        ] + list((batch.registry.root / "workspaces").glob("*/kernel.cu"))
    }
    exchange_stops = []

    def start_exchange(*args):
        stop = threading.Event()
        exchange_stops.append(stop)
        return stop, SimpleNamespace(join=lambda timeout: None)

    monkeypatch.setattr(launcher, "_start_eval_exchange", start_exchange)

    def watcher_reconcile():
        # Simulate the watcher reconciling a coincident turn-limit crossing.
        for run_id in ("source", "active"):
            batch.registry.update_run(run_id, status="turn_limit_exhausted")

    batch.watcher.on_wait = watcher_reconcile
    with pytest.raises(RuntimeError, match="Model at capacity for source"):
        launcher.launch(batch.config)

    assert set(batch.started) == {"source", "active"}
    assert source.reaped and active.reaped
    assert source.stopped.is_set() and active.stopped.is_set()
    assert batch.watcher.terminated
    assert len(exchange_stops) == 2 and all(stop.is_set() for stop in exchange_stops)
    record = batch.registry.get_run("source")
    assert record["status"] == "infra_failed"
    assert record["failure"]["kind"] == "model_capacity"
    assert record["failure"]["error"] == capacity_event()["payload"]["params"]["error"]
    assert record["process"]["ended_at"]
    for run_id in ("active", "queued"):
        record = batch.registry.get_run(run_id)
        assert record["status"] == "cancelled"
        assert record["failure"]["source_run_id"] == "source"
    assert batch.registry.run_path("completed").read_bytes() == completed
    assert all(path.read_bytes() == data for path, data in saved.items())
    events = [json.loads(line) for line in batch.registry.harness_events_path("source").read_text().splitlines()]
    assert events[0]["payload"] == capacity_event()
    if late:
        assert sum("ptxbench-active" in names for names in batch.stops) >= 2


@pytest.mark.parametrize("event,returncode", [
    (capacity_event(retry=True), 0),
    (capacity_event(retry=None), 1),
    (capacity_event(code="other"), 1),
])
def test_non_capacity_failure_and_retryable_error_do_not_cancel_batch(batch, event, returncode):
    batch.config["max_parallel"] = 1
    batch.add("first", events=[event], returncode=returncode)
    batch.add("queued")
    assert launcher.launch(batch.config) == returncode
    assert batch.started == ["first", "queued"]
    assert batch.registry.get_run("queued")["status"] == "completed"
    assert batch.registry.get_run("first")["status"] == ("failed" if returncode else "completed")
    assert not batch.stops
    assert not batch.watcher.terminated


def test_capacity_during_preparation_prevents_late_worker_start(batch, monkeypatch):
    preparing = threading.Event()
    release = threading.Event()
    validate = launcher._validate_agent_task

    def delayed_validate(registry, run_id, manifest, task_view):
        if run_id == "preparing":
            preparing.set()
            assert release.wait(5)
        validate(registry, run_id, manifest, task_view)

    def wait_for_preparation():
        assert preparing.wait(5)

    batch.add("source", events=[capacity_event()], before=wait_for_preparation, hang=True)
    batch.add("preparing")
    batch.add("queued")
    batch.on_stop = lambda names: release.set()
    monkeypatch.setattr(launcher, "_validate_agent_task", delayed_validate)
    with pytest.raises(RuntimeError, match="Model at capacity"):
        launcher.launch(batch.config)
    assert batch.started == ["source"]
    assert batch.registry.get_run("preparing")["status"] == "cancelled"
    assert batch.registry.get_run("queued")["status"] == "cancelled"


def test_capacity_does_not_start_next_run_with_one_worker(batch):
    batch.config["max_parallel"] = 1
    batch.add("source", events=[capacity_event()], hang=True)
    batch.add("queued")
    with pytest.raises(RuntimeError, match="Model at capacity"):
        launcher.launch(batch.config)
    assert batch.started == ["source"]
    assert batch.registry.get_run("queued")["status"] == "cancelled"


def test_capacity_cancels_siblings_before_originating_worker_finishes(batch):
    active = batch.add("active", hang=True)
    stopping_source = threading.Event()
    batch_stop = threading.Event()

    def wait_for_active():
        assert active.started.wait(5)

    batch.add("source", events=[capacity_event()], before=wait_for_active, hang=True)

    def slow_source_stop(names):
        if names == ["ptxbench-source"]:
            stopping_source.set()
            assert batch_stop.wait(5), "batch waited for the failed worker to finish"
        else:
            assert stopping_source.wait(5)
            batch_stop.set()

    batch.on_stop = slow_source_stop
    with pytest.raises(RuntimeError, match="Model at capacity"):
        launcher.launch(batch.config)
    assert active.stopped.is_set()
    assert batch.registry.get_run("active")["status"] == "cancelled"


def test_persistent_capacity_checkpoints_then_resumes_only_unfinished_runs(batch):
    batch.config['agent'] = 'codex-persistent'
    batch.config['max_parallel'] = 1
    error = capacity_event()['payload']['params']['error']
    batch.add('source', events=[capacity_event(), {'event': 'codex_capacity_checkpoint', 'error': error}], hang=True)
    batch.add('queued')
    batch.add('completed')
    batch.registry.update_run('completed', status='completed', best_speedup=2.1)
    completed = batch.registry.run_path('completed').read_bytes()
    assert launcher.launch(batch.config) == 75
    assert batch.started == ['source']
    assert batch.registry.get_run('source')['status'] == 'waiting_for_capacity'
    assert batch.registry.get_run('queued')['status'] == 'waiting_for_capacity'
    assert batch.registry.run_path('completed').read_bytes() == completed
    assert batch.registry.canonical_turn_count('source') == 0
    batch.agents['source'] = FakeAgent(events=[{'event': 'result', 'source': 'codex_app_server',
        'result': {'status': 'completed', 'usage': {'total_tokens': 25, 'input_tokens': 25}}}])
    batch.watcher.returncode = None
    assert launcher.launch(batch.config) == 0
    assert batch.started == ['source', 'source', 'queued']
    assert batch.registry.run_path('completed').read_bytes() == completed
    assert batch.registry.usage_snapshot('source')['usage']['total_tokens'] == 25
    events = [json.loads(line) for line in batch.registry.harness_events_path('source').read_text().splitlines()]
    assert [e['line_number'] for e in events] == [1, 2, 3]


def test_persistent_raw_capacity_does_not_stop_before_checkpoint(batch):
    batch.config['agent'] = 'codex-persistent'
    batch.add('source', events=[capacity_event()], returncode=1)
    assert launcher.launch(batch.config) == 1
    assert not batch.stops
    assert batch.registry.get_run('source')['status'] == 'failed'


def test_recovery_starts_one_run_before_restoring_parallelism(batch):
    batch.config['agent'] = 'codex-persistent'
    (batch.registry.root / 'capacity.json').write_text('{"status":"available"}')
    def before_output():
        assert batch.started == ['first']
    first = batch.add('first', events=[{'event': 'codex_model_available'}], before=before_output, hang=True)
    batch.add('second', before=lambda: first.stopped.set())
    assert launcher.launch(batch.config) == 0
    assert batch.started == ['first', 'second']


def test_first_resumed_non_capacity_failure_does_not_start_siblings(batch):
    batch.config['agent'] = 'codex-persistent'
    (batch.registry.root / 'capacity.json').write_text('{"status":"available"}')
    batch.add('first', returncode=1)
    batch.add('second')
    with pytest.raises(RuntimeError, match='first resumed Codex run failed'):
        launcher.launch(batch.config)
    assert batch.started == ['first']


def save_codex_session(batch, run_id, *, thread_id='thread-1', snapshot_offset=None):
    """Give run_id a previous attempt and a saved Codex session; snapshot_offset is seconds after its start."""
    from datetime import datetime, timezone
    started = datetime(2026, 12, 17, 12, tzinfo=timezone.utc)
    batch.registry.update_run(run_id, process={'pid': 1, 'container_name': 'old', 'started_at': started.isoformat()})
    state = batch.registry.root / 'codex_home' / run_id / 'persistent'
    state.mkdir(parents=True)
    (state / 'session.json').write_text(json.dumps({'thread_id': thread_id, 'submitted': True}))
    if snapshot_offset is not None:
        (state / 'snapshot.json').write_text(json.dumps(
            {'directory': 'snapshot-x', 'saved_at': started.timestamp() + snapshot_offset}))


@pytest.mark.parametrize('snapshot_offset', [None, -60])
def test_persistent_codex_refuses_to_rewind_a_hard_killed_session(batch, snapshot_offset):
    batch.config['agent'] = 'codex-persistent'
    batch.config['max_parallel'] = 1
    batch.add('killed')
    batch.add('other')
    save_codex_session(batch, 'killed', snapshot_offset=snapshot_offset)
    assert launcher.launch(batch.config) == 1
    assert batch.started == ['other']
    record = batch.registry.get_run('killed')
    assert record['status'] == 'infra_failed'
    failure = record['failure']
    assert failure['kind'] == 'codex_session_not_snapshotted'
    assert failure['thread_id'] == 'thread-1'
    assert failure['snapshot_saved_at'] == (None if snapshot_offset is None else failure['attempt_started_at'] - 60)
    assert 'Refusing to resume' in failure['message']


@pytest.mark.parametrize('session', [
    {'snapshot_offset': 30},                      # clean exit: snapshot taken after the attempt started
    {'thread_id': None, 'snapshot_offset': None},  # killed before Codex created a thread: nothing to rewind
])
def test_persistent_codex_resumes_snapshotted_or_threadless_sessions(batch, session):
    batch.config['agent'] = 'codex-persistent'
    batch.add('resumed')
    save_codex_session(batch, 'resumed', **session)
    assert launcher.launch(batch.config) == 0
    assert batch.started == ['resumed']


def test_rewind_check_is_codex_only(batch):
    batch.config['agent'] = 'claude-persistent'
    batch.config['claude_auth_file'] = str(batch.registry.root / 'token')
    (batch.registry.root / 'token').write_text('sk-ant-oat01-test')
    batch.add('claude')
    save_codex_session(batch, 'claude', snapshot_offset=None)
    assert launcher.launch(batch.config) == 0
    assert batch.started == ['claude']


@pytest.mark.parametrize("inputs,expected", [(7199, "completed"), (7200, "budget_exhausted")])
def test_persistent_weighted_budget_on_resume_and_exit(batch, inputs, expected):
    batch.config["agent"] = "codex-persistent"
    batch.add("resume", events=[{
        "event": "result", "source": "codex_app_server",
        "result": {"usage": {"input_tokens": inputs, "output_tokens": 100}},
    }])
    batch.add("exhausted")
    for run_id, previous in [("resume", 5000), ("exhausted", 7200)]:
        batch.registry.update_run(run_id, token_budget_accounting="weighted")
        batch.registry.update_usage(run_id, {"input_tokens": previous, "output_tokens": 100},
                                    source_event=1)
    assert launcher.launch(batch.config) == 0
    assert batch.started == ["resume"]
    assert batch.registry.get_run("exhausted")["status"] == "budget_exhausted"
    record = batch.registry.get_run("resume")
    assert record["status"] == expected
    if expected == "budget_exhausted":
        assert record["budget_crossing"]["process_ended_before_watcher_stop"]
        assert record["budget_crossing"]["overshoot"] == 0


@pytest.mark.parametrize("mode", ["request-review", "auto", None])
def test_agy_stops_on_missing_sandbox(batch, monkeypatch, mode):
    batch.config.update(agent="agy", disable_web=True, agy_sandbox_shell=True)
    monkeypatch.setattr(launcher, "_start_eval_exchange", lambda *args: (None, None))
    init = {"event": "init", "init": {"permission_mode": mode}}
    agent = batch.add("sandbox", events=[init], hang=True)
    assert launcher.launch(batch.config) == 1
    record = batch.registry.get_run("sandbox")
    assert agent.stopped.is_set()
    assert record["status"] == "infra_failed"
    assert record["failure"]["kind"] == "agy_sandbox_unavailable"


def test_agy_bash_startup_blocks_outer_network_and_clears_key():
    import os
    import subprocess
    from pathlib import Path

    namespace = Path("/proc/self/ns/net")
    if not namespace.exists():
        pytest.skip("Linux network namespaces required")
    startup = Path(__file__).resolve().parents[1] / "docker/agy-bashenv"
    env = dict(os.environ, BASH_ENV=str(startup), GEMINI_API_KEY="test-only",
               PTXBENCH_AGENT_NETNS=os.readlink(namespace))
    blocked = subprocess.run(["bash", "-c", "echo unexpected"], env=env, capture_output=True)
    assert blocked.returncode == 125 and not blocked.stdout
    env["PTXBENCH_AGENT_NETNS"] = "simulated-outer-namespace"
    subprocess.run(["bash", "-c", 'test -z "$GEMINI_API_KEY" && test -z "$BASH_ENV"'],
                   env=env, check=True)


@pytest.mark.parametrize("disable_web", [True, False])
def test_agy_continues_after_cli_feedback_only_with_progress(batch, disable_web):
    batch.config.update(agent="agy", disable_web=disable_web, agy_sandbox_shell=disable_web,
                        add_goal_command=False, target_speedup=4.0, task_view="multiturn",
                        feedback_style="multiturn", max_turns=9)
    result = {"event": "result", "result": {"status": "SUCCESS", "conversation_id": "session"}}
    def submit():
        batch.registry.append_turn(run_id="cli", action_id="one", source="kernel", feedback="passed",
                                   traces=[], all_passed=True, min_speedup=1.1,
                                   usage_snapshot=None, replay_count=0)

    batch.add("cli", before=submit, events=[result])
    record = batch.registry.get_run("cli")
    batch.registry.update_run("cli", max_turns=9, manifest=dict(record["manifest"], target_speedup=4.0))
    run = batch.config["runs"][0]
    assert launcher._launch_session(batch.config, batch.registry, run) is None
    expected = [{"after_turn": 1, "conversation_id": "session"}]
    assert batch.registry.get_run("cli")["agy_continuations"] == expected
    batch.agents["cli"] = FakeAgent(events=[result])
    assert launcher._launch_session(batch.config, batch.registry, run) == 0
    final = batch.registry.get_run("cli")
    assert final["completion_validation"]["reason"] == "no_new_submission"
    assert final["agy_continuations"] == expected
