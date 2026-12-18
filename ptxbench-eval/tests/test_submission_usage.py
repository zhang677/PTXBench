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


# --- Claude Code transcripts (agent=claude-persistent) ---

def claude_entry(at, message_id, blocks, output, cache_read=900, session="s1"):
    usage = {"input_tokens": 10, "cache_creation_input_tokens": 90, "cache_read_input_tokens": cache_read,
             "output_tokens": output, "output_tokens_details": {"thinking_tokens": output // 2}}
    return {"type": "assistant", "timestamp": at, "sessionId": session,
            "message": {"id": message_id, "content": blocks, "usage": usage}}


def bash(command):
    return {"type": "tool_use", "name": "Bash", "input": {"command": command}}


def write_claude_run(root, sessions, starts):
    home = root / "claude_home" / RUN
    for name, entries in sessions.items():
        path = home / "persistent" / "config" / "projects" / "-workspace" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(e) + "\n" for e in entries))
    raw = root / "raw_profile_events" / f"{RUN}.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("".join(json.dumps({"event": "evaluation_started", "action_id": a, "timestamp": t}) + "\n"
                           for a, t in starts))
    return home, raw


def test_claude_submitting_call_is_included_with_final_usage(tmp_path):
    home, raw = write_claude_run(tmp_path, {"s1": [
        claude_entry("2026-12-17T21:39:30Z", "m1", [bash("cat /opt/ptxbench/workload.json")], 100),
        # mentions and --help are not submissions
        claude_entry("2026-12-17T21:39:40Z", "m2", [bash("ptxbench-eval --help; echo 'run ptxbench-eval later'")], 50),
        # the submitting call is split into entries per block; usage repeats (final values)
        claude_entry("2026-12-17T21:44:23Z", "m3", [{"type": "thinking", "thinking": ""}], 2475),
        claude_entry("2026-12-17T21:44:24Z", "m3",
                     [bash("timeout 590 ptxbench-eval /workspace/kernel.cu /opt/ptxbench/workload.json")], 2475),
        # a later call (after feedback) must not count toward the first evaluation
        claude_entry("2026-12-17T21:46:00Z", "m4", [{"type": "text", "text": "next"}], 9999),
    ]}, [("a1", "2026-12-17T21:44:24.6Z")])
    checkpoints, unresolved = su.claude_submission_usage(su.claude_transcripts(home), raw)
    assert unresolved == []
    usage = checkpoints["a1"]
    assert usage["output_tokens"] == 100 + 50 + 2475
    assert usage["thinking_tokens"] == 50 + 25 + 1237
    assert usage["input_tokens"] == 3 * 1000 and usage["cache_read_tokens"] == 3 * 900
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]
    assert usage["source"] == "claude_transcript" and usage["message_id"] == "m3"
    assert usage["semantics"] == su.SEMANTICS


def test_claude_queued_evaluation_and_resumed_sessions(tmp_path):
    home, raw = write_claude_run(tmp_path, {
        "s1": [claude_entry("2026-12-17T10:00:00Z", "m1", [bash("ptxbench-eval /workspace/kernel.cu w.json &")], 10),
               claude_entry("2026-12-17T10:00:10Z", "m2", [{"type": "text", "text": "waiting"}], 20)],
        # a resumed attempt under a new session id continues the same run
        "s2": [claude_entry("2026-12-17T11:00:00Z", "m3", [bash("ptxbench-eval /workspace/kernel.cu w.json")], 30)],
    }, [("queued", "2026-12-17T10:30:00Z"), ("second", "2026-12-17T11:00:01Z"), ("orphan", "2026-12-17T09:00:00Z")])
    checkpoints, unresolved = su.claude_submission_usage(su.claude_transcripts(home), raw)
    assert unresolved == ["orphan"]
    # the queued evaluation counts only through its launching call, not the waiting one
    assert checkpoints["queued"]["output_tokens"] == 10
    assert checkpoints["second"]["output_tokens"] == 10 + 20 + 30


def test_claude_record_reports_missing_transcript(tmp_path):
    registry = Registry(tmp_path)
    registry.raw_events_path(RUN).write_text("")
    result = su.record(registry, RUN, tmp_path / "claude_home" / RUN, "claude-persistent")
    assert result["skipped"] == "no Claude transcript"


def command_start(at, command=EVAL):
    from datetime import datetime

    item = {"type": "commandExecution", "startedAtMs": int(datetime.fromisoformat(at + "+00:00").timestamp() * 1000),
            "command": f"/bin/bash -lc '{command}'"}
    return json.dumps({"payload": {"event": "codex_app_server", "payload": {
        "method": "item/started", "params": {"item": item}}}}) + "\n"


def test_dynamic_commands_use_launching_response_and_refresh_summary(tmp_path):
    registry = make_run(tmp_path)
    for action in ("first", "second"):
        append(registry, action)
    registry.update_run(RUN, submission_usage={"recorded": 0, "unresolved": ["first", "second"]})
    helper = {"type": "custom_tool_call", "name": "exec", "input": 'await eval(load("bench"))()'}
    write_run(tmp_path, [
        # The helper invocation contains no literal command. Polling while queued must not count.
        {"timestamp": "2026-11-19T16:00:05Z", "type": "response_item", "payload": helper},
        token_count("2026-11-19T16:00:07Z", 20),
        exec_call("2026-11-19T16:00:10Z", "cat progress"),
        token_count("2026-11-19T16:00:12Z", 30),
        {"timestamp": "2026-11-19T16:01:10Z", "type": "response_item", "payload": helper},
        token_count("2026-11-19T16:01:12Z", 40),
    ], [("first", "2026-11-19T16:01:00Z"), ("second", "2026-11-19T16:01:11Z")])
    registry.harness_events_path(RUN).write_text(
        command_start("2026-11-19T16:00:05.400") +
        command_start("2026-11-19T16:00:11", "ptxbench-eval --help") +
        command_start("2026-11-19T16:01:10.500"))
    assert su.main(["--run-dir", str(tmp_path)]) == 0
    assert registry.get_run(RUN)["submission_usage"]["recorded"] == 2
    messages = json.loads(registry.trajectory_path(RUN).read_text())["messages"]
    tagged = [(m.get("extra") or {}).get("ptxbench", {}) for m in messages]
    assert [m[su.CHECKPOINT_KEY]["thinking_tokens"] for m in tagged if m.get("action_id")] == [20, 20, 40, 40]


def test_missing_submission_cannot_reuse_a_previous_checkpoint(tmp_path):
    registry = make_run(tmp_path)
    for action in ("first", "second"):
        append(registry, action)
    home, raw = write_run(tmp_path, [
        exec_call("2026-11-19T16:00:00Z", EVAL),
        token_count("2026-11-19T16:00:03Z", 100),
    ], [("first", "2026-11-19T16:00:01Z"), ("second", "2026-11-19T16:01:00Z")])
    checkpoints, unresolved = su.submission_usage(su.rollouts(home), raw)
    assert list(checkpoints) == ["first"] and unresolved == ["second"]
    registry.set_submission_usage(RUN, dict.fromkeys(["first", "second"], checkpoints["first"]))
    assert su.record(registry, RUN, home)["unresolved"] == ["second"]
    messages = json.loads(registry.trajectory_path(RUN).read_text())["messages"]
    assert all(su.CHECKPOINT_KEY not in m["extra"]["ptxbench"] for m in messages[-2:])


def test_two_commands_queued_before_either_evaluation_starts(tmp_path):
    home, raw = write_run(tmp_path, [
        exec_call("2026-11-19T16:00:00Z", EVAL),
        token_count("2026-11-19T16:00:03Z", 100),
        exec_call("2026-11-19T16:00:10Z", EVAL),
        token_count("2026-11-19T16:00:13Z", 200),
    ], [("a1", "2026-11-19T16:01:00Z"), ("a2", "2026-11-19T16:02:00Z")])
    checkpoints, unresolved = su.submission_usage(su.rollouts(home), raw)
    assert not unresolved
    assert [c["thinking_tokens"] for c in checkpoints.values()] == [100, 200]
