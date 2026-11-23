"""Codex usage through the model response that submitted each kernel.

`extra.ptxbench.cumulative_usage_at_kernel_request` is the run's usage known when the evaluation started. Codex
reports a response's usage (`token_count`) only after that response's tool calls return, and the evaluation runs
inside one of those tool calls, so that checkpoint always leaves out the response that wrote and submitted the
kernel. On a first kernel it can be 15 of 1049 reasoning tokens. The submitting response's usage does not exist yet
when the evaluation starts, so it is recorded afterwards from the Codex session rollout:

  * a response is the rollout items up to its `token_count` event (cumulative `total_token_usage`);
  * a response submits if one of its tool calls runs `ptxbench-eval <kernel> ...` through `exec_command` (or a
    legacy shell `function_call`), or calls the MCP `evaluate_kernel` tool;
  * each evaluation is attributed to the last submitting response that began no later than its
    `evaluation_started` (+ CLOCK_SLACK_SECONDS for container/gateway clock skew), so tokens spent while it waited
    in the profiler queue do not count toward it.

`record()` writes the result as `extra.ptxbench.cumulative_usage_through_submission` next to the request checkpoint;
the launcher calls it when a Codex run's process ends. Backfill saved runs with

  python -m ptxbench_eval.submission_usage --run-dir <root> [--run-id ID ...]
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Iterable

from .models import normalized_usage

SEMANTICS = "run_cumulative_through_submitting_response"
CHECKPOINT_KEY = "cumulative_usage_through_submission"
CLOCK_SLACK_SECONDS = 1.0
CODEX_AGENTS = frozenset({"codex", "codex-persistent"})

EVAL_COMMAND = re.compile(r"(?:^|[\s;&|(])ptxbench-eval\s+(?!--help)[^\s;&|)]")
_JS_STRING = r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|`(?:[^`\\]|\\.)*`'
# A cmd key inside the object literal passed to tools.exec_command (the Codex `exec` tool's JavaScript input).
_EXEC_CMD = re.compile(r"tools\.exec_command\(\s*\{[^{}]*?[\"']?\bcmd[\"']?\s*:\s*(" + _JS_STRING + ")", re.S)


def _timestamp(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def _js_string(literal: str) -> str:
    if literal[0] == '"':
        try:
            return json.loads(literal)
        except json.JSONDecodeError:
            pass
    return literal[1:-1]


def _commands(payload: dict[str, Any]) -> list[str]:
    """Shell commands a rollout tool call runs."""
    if payload.get("type") == "custom_tool_call":
        return [_js_string(m.group(1)) for m in _EXEC_CMD.finditer(payload.get("input") or "")]
    if payload.get("type") == "function_call":
        try:
            arguments = json.loads(payload.get("arguments") or "{}")
        except json.JSONDecodeError:
            return []
        if not isinstance(arguments, dict):
            return []
        command = arguments.get("cmd", arguments.get("command"))
        if isinstance(command, list):
            command = " ".join(str(part) for part in command)
        return [command] if isinstance(command, str) else []
    return []


def submits_kernel(payload: dict[str, Any]) -> bool:
    """Whether one rollout tool call submits a kernel for evaluation."""
    if payload.get("type") in {"function_call", "custom_tool_call"} and str(
        payload.get("name") or ""
    ).endswith("evaluate_kernel"):
        return True
    return any(EVAL_COMMAND.search(command) for command in _commands(payload))


def _usage(total: dict[str, Any]) -> dict[str, int]:
    return normalized_usage({
        "input_tokens": total.get("input_tokens"),
        "output_tokens": total.get("output_tokens"),
        "thinking_tokens": total.get("reasoning_output_tokens"),
        "cache_read_tokens": total.get("cached_input_tokens"),
        "total_tokens": total.get("total_tokens"),
    })


def responses(rollout: Path) -> list[dict[str, Any]]:
    """Responses that made tool calls: when the first submitting call began, and the cumulative usage after them."""
    out: list[dict[str, Any]] = []
    calls: list[tuple[float, bool]] = []
    with rollout.open() as stream:
        for line in stream:
            item = json.loads(line)
            payload = item.get("payload") or {}
            if item.get("type") == "response_item" and payload.get("type") in {"custom_tool_call", "function_call"}:
                calls.append((_timestamp(item["timestamp"]), submits_kernel(payload)))
            elif item.get("type") == "event_msg" and payload.get("type") == "token_count" and payload.get("info"):
                if calls:
                    submitting = [at for at, submits in calls if submits]
                    out.append({"began_at": submitting[0] if submitting else calls[0][0],
                                "submits": bool(submitting),
                                "usage": _usage(payload["info"]["total_token_usage"]),
                                "rollout_timestamp": item["timestamp"]})
                calls = []
    return out


def evaluation_starts(raw_events: Path) -> dict[str, float]:
    starts: dict[str, float] = {}
    with raw_events.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("event") == "evaluation_started":
                starts.setdefault(event["action_id"], _timestamp(event["timestamp"]))
    return starts


def rollouts(agent_home: Path) -> list[Path]:
    return sorted(agent_home.glob("**/rollout-*.jsonl"))


def submission_usage(rollout_files: Iterable[Path], raw_events: Path) -> tuple[dict[str, dict], list[str]]:
    """(action_id -> checkpoint, unresolved action_ids) for one run."""
    found = [r for path in rollout_files for r in responses(path)]
    found.sort(key=lambda r: r["began_at"])
    out, unresolved = {}, []
    for action, started in sorted(evaluation_starts(raw_events).items(), key=lambda kv: kv[1]):
        submitting = [r for r in found if r["submits"] and r["began_at"] <= started + CLOCK_SLACK_SECONDS]
        if not submitting:
            unresolved.append(action)
            continue
        response = submitting[-1]
        out[action] = {"schema_version": 1, "semantics": SEMANTICS, "provider_reported": True,
                       **response["usage"], "source": "codex_rollout",
                       "response_token_count_at": response["rollout_timestamp"]}
    return out, unresolved


def record(registry, run_id: str, agent_home: Path) -> dict[str, Any]:
    """Compute the run's checkpoints from its rollout and write them into the trajectory."""
    files = rollouts(agent_home)
    raw_events = registry.raw_events_path(run_id)
    if not files or not raw_events.exists():
        return {"run_id": run_id, "recorded": 0, "unresolved": [],
                "skipped": "no Codex rollout" if not files else "no raw profile events"}
    checkpoints, unresolved = submission_usage(files, raw_events)
    written = registry.set_submission_usage(run_id, checkpoints)
    return {"run_id": run_id, "recorded": written, "unresolved": unresolved,
            "rollouts": [str(p.relative_to(registry.root)) for p in files]}


def main(argv: list[str] | None = None) -> int:
    from .launcher import _agent_home
    from .registry import Registry

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path, help="experiment root (holds trajectories/)")
    parser.add_argument("--run-id", action="append", help="default: every run with a Codex home")
    args = parser.parse_args(argv)
    registry = Registry(args.run_dir)
    run_ids = args.run_id or sorted(p.stem for p in (registry.root / "trajectories").glob("*.json")
                                    if _agent_home(registry, p.stem, "codex").is_dir())
    failed = 0
    for run_id in run_ids:
        result = record(registry, run_id, _agent_home(registry, run_id, "codex"))
        failed += bool(result["unresolved"] or result.get("skipped"))
        print(json.dumps(result))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
