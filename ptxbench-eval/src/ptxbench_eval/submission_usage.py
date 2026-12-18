"""Codex usage through the model response that submitted each kernel.

`extra.ptxbench.cumulative_usage_at_kernel_request` is the usage known when evaluation starts. This can omit
the submitting response or include later polling while a request waits in the queue. Instead, use the rollout:

  * a response is the rollout items up to its `token_count` event (cumulative `total_token_usage`);
  * match actual command starts in harness_events to the enclosing response. This covers dynamic commands
    and JavaScript helpers. Keep MCP calls and fall back to literal commands for older logs;
  * match submissions to evaluations in order, without carrying a prior submission into another evaluation.

Claude Code (agent=claude-persistent) has the same gap: its stream reports a message's usage when the message
starts. Its session transcript records each API call's final usage, so for Claude a "response" is one API call
(assistant message id) and the run-cumulative usage through it is the sum of the final usage of every call up to
and including it, in conversation order (resumed attempts included). A call submits if one of its Bash tool uses
runs `ptxbench-eval <kernel> ...`; attribution to evaluations follows the same rule as for Codex.

`record()` writes the result as `extra.ptxbench.cumulative_usage_through_submission` next to the request checkpoint;
the launcher calls it when a Codex or Claude run's process ends. Backfill saved runs with

  python -m ptxbench_eval.submission_usage --run-dir <root> [--run-id ID ...]
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shlex
from typing import Any, Iterable

from .models import normalized_usage

SEMANTICS = "run_cumulative_through_submitting_response"
CHECKPOINT_KEY = "cumulative_usage_through_submission"
CLOCK_SLACK_SECONDS = 1.0
CODEX_AGENTS = frozenset({"codex", "codex-persistent"})
CLAUDE_AGENTS = frozenset({"claude-persistent"})
AGENTS = CODEX_AGENTS | CLAUDE_AGENTS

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
    mcp = False
    with rollout.open() as stream:
        for line in stream:
            item = json.loads(line)
            payload = item.get("payload") or {}
            if item.get("type") == "response_item" and payload.get("type") in {"custom_tool_call", "function_call"}:
                calls.append((_timestamp(item["timestamp"]), submits_kernel(payload)))
                mcp |= str(payload.get("name") or "").endswith("evaluate_kernel")
            elif item.get("type") == "event_msg" and payload.get("type") == "token_count" and payload.get("info"):
                if calls:
                    submitting = [at for at, submits in calls if submits]
                    out.append({"began_at": submitting[0] if submitting else calls[0][0],
                                "first_call_at": calls[0][0], "mcp": mcp,
                                "submits": bool(submitting),
                                "usage": _usage(payload["info"]["total_token_usage"]),
                                "rollout_timestamp": item["timestamp"]})
                calls = []
                mcp = False
    return out


def _command_starts(path: Path) -> list[int]:
    """Codex logs the expanded shell command even when the rollout only calls a stored helper."""
    if not path.is_file():
        return []
    starts = []
    with path.open() as stream:
        for line in stream:
            event = json.loads(line).get("payload")
            if not isinstance(event, dict) or event.get("event") != "codex_app_server":
                continue
            message = event.get("payload")
            if not isinstance(message, dict) or message.get("method") != "item/started":
                continue
            item = (message.get("params") or {}).get("item") or {}
            at, command = item.get("startedAtMs"), item.get("command")
            if item.get("type") != "commandExecution" or not isinstance(at, int):
                continue
            if not isinstance(command, str) or "ptxbench-eval" not in command:
                continue
            # The app server wraps the unexpanded shell program in /bin/bash -lc '...'.
            try:
                argv = shlex.split(command)
            except ValueError:
                continue
            if len(argv) == 3 and Path(argv[0]).name in {"bash", "sh", "zsh"} and argv[1] in {"-c", "-lc"}:
                command = argv[2]
            if EVAL_COMMAND.search(command):
                starts.append(at)
    return sorted(set(starts))


def _executed_submissions(found: list[dict[str, Any]], starts: list[int]) -> list[dict[str, Any]]:
    """Only attribute a command to a unique response, deduplicating overlapping session snapshots."""
    if not starts:
        return [r for r in found if r["submits"]]
    submissions = [r for r in found if r["mcp"]]
    windows = [(r["first_call_at"], _timestamp(r["rollout_timestamp"]), r) for r in found]
    for ms in starts:
        at = ms / 1000
        matches = [r for begin, end, r in windows if begin <= at <= end]
        if matches and all(r == matches[0] for r in matches):
            submissions.append({**matches[0], "began_at": at, "submits": True})
    return submissions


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


def claude_transcripts(agent_home: Path) -> list[Path]:
    return sorted(agent_home.glob("persistent/config/projects/*/*.jsonl"))


def claude_responses(transcripts: Iterable[Path]) -> list[dict[str, Any]]:
    """One entry per Claude API call, in conversation order, with run-cumulative final usage through it."""
    from .claude_persistent_runner import add_usage, max_usage, normalize_usage

    calls: dict[str, dict[str, Any]] = {}
    for path in transcripts:
        with path.open() as stream:
            for line in stream:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                message = entry.get("message") if isinstance(entry, dict) else None
                if (entry.get("type") != "assistant" or entry.get("isSidechain")
                        or not isinstance(message, dict) or not message.get("id")):
                    continue
                at = _timestamp(entry["timestamp"]) if entry.get("timestamp") else None
                # One API call is split into an entry per content block; the
                # final usage is the per-field maximum over its entries.
                call = calls.setdefault(message["id"], {"index": len(calls), "first_at": at,
                                                        "timestamp": entry.get("timestamp"),
                                                        "submit_at": None, "usage": {}})
                call["usage"] = max_usage(call["usage"], normalize_usage(message.get("usage")))
                for block in message.get("content") or []:
                    command = (block.get("input") or {}).get("command") if isinstance(block, dict) else None
                    if (block.get("type") == "tool_use" and block.get("name") == "Bash"
                            and isinstance(command, str) and EVAL_COMMAND.search(command)
                            and call["submit_at"] is None):
                        call["submit_at"] = at if at is not None else call["first_at"]
    ordered = sorted(calls.items(), key=lambda kv: (kv[1]["first_at"] or 0.0, kv[1]["index"]))
    out, cumulative = [], {}
    for message_id, call in ordered:
        cumulative = add_usage(cumulative, call["usage"])
        submits = call["submit_at"] is not None
        out.append({"began_at": call["submit_at"] if submits else (call["first_at"] or 0.0),
                    "submits": submits, "usage": dict(cumulative), "message_id": message_id,
                    "transcript_timestamp": call["timestamp"]})
    return out


def _attribute(found: list[dict[str, Any]], raw_events: Path, provenance, *,
               consume: bool = False) -> tuple[dict[str, dict], list[str]]:
    """Match submitted commands to evaluations, allowing for container/gateway clock skew."""
    found = sorted((r for r in found if r["submits"]), key=lambda r: r["began_at"])
    out, unresolved = {}, []
    actions = sorted(evaluation_starts(raw_events).items(), key=lambda kv: kv[1])
    # Several launches can queue before the first evaluation starts. With a complete
    # sequence, pair in submission order instead of charging the last launch twice.
    ordered = consume and len(found) == len(actions) and all(
        r["began_at"] <= started + CLOCK_SLACK_SECONDS for r, (_, started) in zip(found, actions)
    )
    for i, (action, started) in enumerate(actions):
        submitting = [found[i]] if ordered else [r for r in found if r["began_at"] <= started + CLOCK_SLACK_SECONDS]
        if not submitting:
            unresolved.append(action)
            continue
        response = submitting[-1]
        if consume and not ordered:
            # Never silently reuse an old checkpoint when a later submission was missed.
            found = [r for r in found if r["began_at"] > response["began_at"]]
        out[action] = {"schema_version": 1, "semantics": SEMANTICS, "provider_reported": True,
                       **response["usage"], **provenance(response)}
    return out, unresolved


def submission_usage(rollout_files: Iterable[Path], raw_events: Path) -> tuple[dict[str, dict], list[str]]:
    """(action_id -> checkpoint, unresolved action_ids) for one Codex run."""
    found = [r for path in rollout_files for r in responses(path)]
    harness = raw_events.parent.parent / "harness_events" / raw_events.name
    found = _executed_submissions(found, _command_starts(harness))
    return _attribute(found, raw_events, lambda r: {
        "source": "codex_rollout", "response_token_count_at": r["rollout_timestamp"]}, consume=True)


def claude_submission_usage(transcripts: Iterable[Path], raw_events: Path) -> tuple[dict[str, dict], list[str]]:
    """(action_id -> checkpoint, unresolved action_ids) for one Claude run."""
    return _attribute(claude_responses(transcripts), raw_events, lambda r: {
        "source": "claude_transcript", "message_id": r["message_id"],
        "transcript_timestamp": r["transcript_timestamp"]})


def record(registry, run_id: str, agent_home: Path, agent: str = "codex") -> dict[str, Any]:
    """Compute the run's checkpoints from its rollout/transcript and write them into the trajectory."""
    claude = agent in CLAUDE_AGENTS
    files = claude_transcripts(agent_home) if claude else rollouts(agent_home)
    raw_events = registry.raw_events_path(run_id)
    if not files or not raw_events.exists():
        missing = ("no Claude transcript" if claude else "no Codex rollout") if not files else "no raw profile events"
        return {"run_id": run_id, "recorded": 0, "unresolved": [], "skipped": missing}
    checkpoints, unresolved = (claude_submission_usage if claude else submission_usage)(files, raw_events)
    written = registry.set_submission_usage(run_id, checkpoints, unresolved=unresolved if not claude else ())
    return {"run_id": run_id, "recorded": written, "unresolved": unresolved,
            ("transcripts" if claude else "rollouts"): [str(p.relative_to(registry.root)) for p in files]}


def main(argv: list[str] | None = None) -> int:
    from .launcher import _agent_home
    from .registry import Registry

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path, help="experiment root (holds trajectories/)")
    parser.add_argument("--run-id", action="append", help="default: every run with a Codex or Claude home")
    args = parser.parse_args(argv)
    registry = Registry(args.run_dir)

    def agent_of(run_id):
        for agent in ("claude-persistent", "codex"):
            if _agent_home(registry, run_id, agent).is_dir():
                return agent
        return None

    run_ids = args.run_id or sorted(p.stem for p in (registry.root / "trajectories").glob("*.json")
                                    if agent_of(p.stem))
    failed = 0
    for run_id in run_ids:
        agent = agent_of(run_id) or "codex"
        result = record(registry, run_id, _agent_home(registry, run_id, agent), agent)
        if not result.get("skipped") and registry.get_run(run_id).get("submission_usage") != result:
            registry.update_run(run_id, submission_usage=result)
        failed += bool(result["unresolved"] or result.get("skipped"))
        print(json.dumps(result))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
