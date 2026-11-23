import json

from ptxbench_eval import submission_usage as su
from ptxbench_eval.registry import Registry

from test_export_success import append, make_run

RUN = "exp_kda_bwd_000"


def exec_call(at, cmd, extra=""):
    source = f'{extra}const r = await tools.exec_command({{cmd:{json.dumps(cmd)},"workdir":"/workspace"}});'
    return {"timestamp": at, "type": "response_item",
            "payload": {"type": "custom_tool_call", "name": "exec", "input": source}}


def token_count(at, reasoning, output=None):
    total = {"input_tokens": 1000, "cached_input_tokens": 500, "output_tokens": output or 2 * reasoning,
             "reasoning_output_tokens": reasoning, "total_tokens": 1000 + (output or 2 * reasoning)}
    return {"timestamp": at, "type": "event_msg",
            "payload": {"type": "token_count", "info": {"total_token_usage": total}}}


def write_run(root, items, starts):
    home = root / "codex_home" / RUN / "sessions"
    home.mkdir(parents=True)
    (home / "rollout-1.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    raw = root / "raw_profile_events" / f"{RUN}.jsonl"
    raw.parent.mkdir(exist_ok=True)
    raw.write_text("".join(json.dumps({"event": "evaluation_started", "action_id": a, "timestamp": t}) + "\n"
                           for a, t in starts))
    return root / "codex_home" / RUN, raw


EVAL = "ptxbench-eval /workspace/kernel.cu /opt/ptxbench/workload.json"
GOAL = 'const g = await tools.create_goal({objective:"iterate until the latest ptxbench-eval passes"});\n'


def test_submitting_response_is_included_and_mentions_are_not_submissions(tmp_path):
    home, raw = write_run(tmp_path, [
        # goal text and a plan mention ptxbench-eval but run nothing
        exec_call("2026-11-19T16:00:00Z", "cat /opt/ptxbench/workload.json", extra=GOAL),
        token_count("2026-11-19T16:00:05Z", 15),
        exec_call("2026-11-19T16:01:00Z", "ptxbench-eval --help"),
        token_count("2026-11-19T16:01:02Z", 40),
        # the response that wrote and submitted the kernel; its usage is written after the tool returns
        exec_call("2026-11-19T16:02:00Z", "python3 -m py_compile k.py && " + EVAL),
        token_count("2026-11-19T16:09:00Z", 1049),
    ], [("a1", "2026-11-19T16:02:01Z")])
    checkpoints, unresolved = su.submission_usage(su.rollouts(home), raw)
    assert unresolved == []
    assert checkpoints["a1"]["thinking_tokens"] == 1049
    assert checkpoints["a1"]["cache_read_tokens"] == 500
    assert checkpoints["a1"]["semantics"] == su.SEMANTICS


def test_queued_evaluation_counts_only_through_its_launching_response(tmp_path):
    home, raw = write_run(tmp_path, [
        exec_call("2026-11-19T16:00:00Z", EVAL + " > out.txt 2>&1 &"),
        token_count("2026-11-19T16:00:03Z", 100),
        exec_call("2026-11-19T16:00:10Z", "sleep 60; cat out.txt"),
        token_count("2026-11-19T16:01:20Z", 300),
    ], [("a1", "2026-11-19T16:01:00Z")])   # started late: it waited in the profiler queue
    checkpoints, _ = su.submission_usage(su.rollouts(home), raw)
    assert checkpoints["a1"]["thinking_tokens"] == 100


def test_mcp_evaluate_kernel_and_unresolved(tmp_path):
    home, raw = write_run(tmp_path, [
        {"timestamp": "2026-11-19T16:00:00Z", "type": "response_item",
         "payload": {"type": "function_call", "name": "mcp__ptxbench-eval__evaluate_kernel", "arguments": "{}"}},
        token_count("2026-11-19T16:03:00Z", 70),
    ], [("before", "2026-11-19T15:59:00Z"), ("a1", "2026-11-19T16:00:01Z")])
    checkpoints, unresolved = su.submission_usage(su.rollouts(home), raw)
    assert checkpoints["a1"]["thinking_tokens"] == 70
    assert unresolved == ["before"]


def test_record_writes_trajectory_next_to_request_checkpoint(tmp_path):
    registry = make_run(tmp_path)
    append(registry, "a1")
    home, _ = write_run(tmp_path, [exec_call("2026-11-19T16:00:00Z", EVAL),
                                   token_count("2026-11-19T16:05:00Z", 1049)],
                        [("a1", "2026-11-19T16:00:01Z")])
    result = su.record(registry, RUN, home)
    assert result["recorded"] == 1 and result["unresolved"] == []
    messages = json.loads(registry.trajectory_path(RUN).read_text())["messages"]
    tagged = [m["extra"]["ptxbench"] for m in messages
              if ((m.get("extra") or {}).get("ptxbench") or {}).get("action_id") == "a1"]
    assert len(tagged) == 2
    for ptxbench in tagged:
        assert "cumulative_usage_at_kernel_request" in ptxbench
        assert ptxbench[su.CHECKPOINT_KEY]["thinking_tokens"] == 1049
    assert su.main(["--run-dir", str(tmp_path)]) == 0     # backfill is idempotent


def test_record_skips_runs_without_a_rollout(tmp_path):
    registry = make_run(tmp_path)
    result = su.record(registry, RUN, tmp_path / "codex_home" / RUN)
    assert result["recorded"] == 0 and result["skipped"] == "no Codex rollout"
