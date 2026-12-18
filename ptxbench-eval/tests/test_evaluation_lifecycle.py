import json
import subprocess
from unittest.mock import Mock, call

import pytest
from fastapi.testclient import TestClient

from ptxbench_eval import launcher, server, token_watcher
from ptxbench_eval.registry import Registry
from ptxbench_eval.util import file_lock, utc_now


@pytest.fixture
def registry(tmp_path):
    registry = Registry(tmp_path)
    registry.create_run(
        run_id="run", agent_prompt="test", token_budget=100, harness="claude",
        model="test", prompt_tag="test", token="token",
        manifest={
            "schema_version": 1, "task_id": "test", "definition": "test",
            "workload_uuid": "uuid", "language": "triton", "target_hardware": ["H100"],
            "definition_payload": {"name": "test", "reference": "def run(x): return x"},
        },
    )
    registry.update_run("run", status="running")
    return registry


def watch(registry):
    return token_watcher.watch_once(registry, tool_start_grace=0)


def commit_first_turn(registry):
    snapshot = registry.update_usage("run", {"total_tokens": 42}, source_event=1)
    registry.append_turn(
        run_id="run", action_id="first", source="pass", feedback="invalid",
        traces=None, all_passed=False, min_speedup=0, usage_snapshot=snapshot,
        replay_count=0,
    )


def test_terminal_action_drains_only_after_agent_exit_and_gateway_unlock(registry):
    registry.set_process("run", pid=123, container_name="agent")
    registry.update_run("run", max_turns=1)
    with file_lock(registry.run_action_lock_path("run")):
        registry.begin_action("run", "first")
        commit_first_turn(registry)
        registry.update_run("run", status="turn_limit_exhausted")
        assert watch(registry) == (True, False)
        registry.update_run("run", process={"pid": 123, "ended_at": utc_now(), "returncode": 143})
        assert watch(registry) == (True, False)
        assert registry.get_run("run")["active_actions"]
    # Simulate a lost end_action write after the gateway committed the last turn.
    assert watch(registry) == (True, True)
    record = registry.get_run("run")
    assert record["active_actions"] == [] and record["active_action"] is None
    assert record["status"] == "turn_limit_exhausted"
    assert registry.canonical_turn_count("run") == 1


def test_stale_action_waits_for_process_exit_and_preserves_budget_reconciliation(registry):
    registry.set_process("run", pid=123, container_name="agent")
    registry.begin_action("run", "orphan")
    registry.update_run("run", status="completed")
    registry.update_usage("run", {"total_tokens": 105}, source_event=5)
    assert watch(registry) == (True, False)
    assert registry.get_run("run")["active_actions"]
    registry.update_run("run", process={"pid": 123, "ended_at": utc_now(), "returncode": 0})
    assert watch(registry) == (True, True)
    assert registry.get_run("run")["budget_crossing"]["overshoot"] == 5


def test_stuck_watcher_is_terminated_and_reaped():
    watcher = Mock()
    watcher.wait.side_effect = [subprocess.TimeoutExpired("watcher", 1), 0]
    with pytest.raises(TimeoutError, match="token watcher"):
        launcher._finish_token_watcher(watcher, launch_error=None, timeout=1)
    watcher.terminate.assert_called_once()
    assert watcher.wait.call_args_list == [call(timeout=1), call(timeout=10)]


def submit(client, registry, action):
    # CPU-only validation failure still commits a real evaluation turn.
    return client.post("/v1/evaluate", headers={"Authorization": "Bearer token"}, json={
        "run_id": "run", "action_id": action, "source": "pass",
        "workload": registry.get_run("run")["manifest"],
    })


def gateway(registry):
    return TestClient(server.create_app(root=str(registry.root), profile_base_url="http://unused"))


@pytest.mark.parametrize("harness", ["claude", "codex", "antigravity"])
def test_evaluations_do_not_require_usage_advancement(registry, harness, monkeypatch):
    registry.update_run("run", harness=harness, max_turns=4)
    # Count provider reads instead of relying on a wall-clock time assertion.
    read = Mock(wraps=Registry.usage_snapshot)
    monkeypatch.setattr(Registry, "usage_snapshot", lambda self, run_id: read(self, run_id))
    with gateway(registry) as client:
        registry.update_usage("run", {"total_tokens": 42}, source_event=1)
        for action in ("first", "second", "third"):
            response = submit(client, registry, action)
            assert response.status_code == 200
            checkpoint = registry.last_canonical_usage_checkpoint("run")
            assert checkpoint["source_event"] == 1
            assert checkpoint["total_tokens"] == 42
            assert checkpoint.get("reused", False) == (action != "first")
        assert read.call_count == 3
        assert submit(client, registry, "third").json()["idempotent_replay"]
        assert read.call_count == 3
        registry.update_usage("run", {"total_tokens": 50}, source_event=2)
        assert submit(client, registry, "fourth").status_code == 200
        checkpoint = registry.last_canonical_usage_checkpoint("run")
        assert checkpoint["source_event"] == 2 and checkpoint["total_tokens"] == 50
        assert "reused" not in checkpoint
        assert submit(client, registry, "fifth").status_code == 409
    assert read.call_count == 4
    assert registry.canonical_turn_count("run") == 4
    assert registry.get_run("run")["stop_request"] is None
    events = [json.loads(line)["event"] for line in registry.raw_events_path("run").read_text().splitlines()]
    assert events.count("usage_checkpoint_reused") == 2
    assert "usage_checkpoint_stalled" not in events


def test_evaluation_before_first_report_and_late_budget_crossing(registry):
    with gateway(registry) as client:
        response = submit(client, registry, "first")
        assert response.status_code == 200
        assert response.json()["cumulative_usage_at_kernel_request"] is None
        assert registry.canonical_turn_count("run") == 1
        assert registry.get_run("run")["active_actions"] == []
        assert watch(registry) == (True, False)
        assert registry.get_run("run")["status"] == "running"
        registry.update_usage("run", {"total_tokens": 50}, source_event=1)
        assert submit(client, registry, "second").status_code == 200
        assert registry.last_canonical_total("run") == 50
    registry.update_usage("run", {"total_tokens": 105}, source_event=2)
    assert watch(registry) == (True, False)
    assert registry.get_run("run")["status"] == "budget_exhausted"
    assert registry.get_run("run")["budget_crossing"]["overshoot"] == 5
    assert registry.last_canonical_total("run") == 50
    messages = json.loads(registry.trajectory_path("run").read_text())["messages"]
    for message in messages[2:4]:
        assert message["extra"]["ptxbench"]["cumulative_usage_at_kernel_request"] is None


def test_budget_crossing_during_evaluation_preserves_inflight_turn(registry, monkeypatch):
    registry.update_usage("run", {"total_tokens": 95}, source_event=1)

    def validate(source, *, language):
        registry.update_usage("run", {"total_tokens": 110}, source_event=2)
        assert watch(registry) == (True, False)
        assert registry.get_run("run")["status"] == "budget_exhausted"
        assert watch(registry) == (True, False)  # Gateway still owns the action.
        return "Invalid kernel"

    monkeypatch.setattr("ptxbench_eval.evaluator.python_validation_error", validate)
    with gateway(registry) as client:
        assert submit(client, registry, "inflight").status_code == 200
        assert submit(client, registry, "after-stop").status_code == 409
    assert watch(registry) == (True, True)
    assert registry.canonical_turn_count("run") == 1
    assert registry.last_canonical_total("run") == 95
    assert registry.get_run("run")["budget_crossing"]["overshoot"] == 10


@pytest.mark.parametrize("status", ["running", "completed"])
def test_weighted_budget_tracks_fractional_usage_and_raw_total(registry, status, capsys):
    registry.update_run("run", status=status, token_budget_accounting="weighted")
    usage = {"input_tokens": 639, "output_tokens": 20, "cache_read_tokens": 500, "thinking_tokens": 5}
    registry.update_usage("run", usage, source_event=1)
    watch(registry)
    assert registry.get_run("run")["status"] == status
    launcher.print_status(registry.root)
    assert "99.875/100" in capsys.readouterr().out

    registry.update_usage("run", dict(usage, input_tokens=641), source_event=2)
    watch(registry)
    record = registry.get_run("run")
    assert record["status"] == "budget_exhausted"
    crossing = record["budget_crossing"]
    assert crossing["budget_tokens"] == 100.125
    assert crossing["overshoot"] == 0.125
    assert crossing["total_tokens"] == registry.usage_snapshot("run")["usage"]["total_tokens"] == 661
    assert crossing.get("reconciled_after_process_exit", False) == (status == "completed")


def test_default_budget_uses_input_plus_output(registry):
    assert registry.get_run("run")["token_budget_accounting"] == "default"
    registry.update_usage("run", {"input_tokens": 80, "output_tokens": 20, "total_tokens": 110},
                          source_event=1)
    watch(registry)
    crossing = registry.get_run("run")["budget_crossing"]
    assert crossing["budget_tokens"] == 100
    assert crossing["overshoot"] == 0
    assert crossing["total_tokens"] == 110


def test_weighted_crossing_waits_for_matching_raw_checkpoint(registry):
    registry.update_run("run", token_budget_accounting="weighted")
    # The previous evaluation's raw total exceeds the new weighted charge.
    with gateway(registry) as client:
        registry.update_usage("run", {"input_tokens": 400}, source_event=1)
        assert submit(client, registry, "first").status_code == 200
        registry.update_usage("run", {"input_tokens": 800}, source_event=2)
        token_watcher.watch_once(registry, tool_start_grace=60)
        assert registry.get_run("run")["status"] == "running"
        assert submit(client, registry, "second").status_code == 200
        assert registry.last_canonical_total("run") == 800
        token_watcher.watch_once(registry, tool_start_grace=60)
        assert registry.get_run("run")["status"] == "budget_exhausted"
