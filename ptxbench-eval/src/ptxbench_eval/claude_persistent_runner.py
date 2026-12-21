#!/usr/bin/env python3
"""Durable Claude Code sessions for leased PTXBench runs.

Counterpart of codex_persistent_runner.py for agent=claude-persistent. Runs
`claude -p` with a Claude subscription OAuth token read from stdin (API keys
are refused), translates its stream-json output into PTXBench harness events,
and keeps the session resumable across container restarts:

* exit 0/1 when the session finishes (completed/failed);
* exit 75 (CAPACITY_EXIT) after checkpointing when the subscription is rate
  limited or the API is overloaded; the host pauses the batch, probes with
  `--probe`, and relaunches this runner, which resumes the saved session.

Standalone: the agent image copies this file without the package.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import uuid

CAPACITY_EXIT = 75
SOURCE = "claude_code"
CONTINUE_PROMPT = (
    "Continue the existing task from its saved conversation and workspace. "
    "Read /workspace/.ptxbench-resume.json if present: it contains feedback "
    "committed while the batch was stopping. Preserve completed work and the "
    "remaining evaluation/token budgets; do not repeat completed evaluations."
)
PROBE_PROMPT = "Reply with OK only. Do not use tools."
# Review on Claude Code upgrades (tested with 2.1.352). Keep native tools by
# default. Workflow can spawn agents independently of Agent and its Task alias.
DISALLOWED_TOOLS = (
    "Agent", "Task", "Workflow", "ListAgents", "SendMessage",
    "CronCreate", "CronDelete", "CronList", "ScheduleWakeup",
    "Skill", "AskUserQuestion",
)
WEB_TOOLS = ("WebFetch", "WebSearch")
# Variables that would replace the subscription login with API billing or
# another endpoint. Removed from the child environment unconditionally.
FORBIDDEN_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
                 "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")
CAPACITY_STATUSES = {429, 529}
CAPACITY_TEXT = re.compile(r"usage limit|rate limit|hit your limit|overloaded|limit reached", re.I)


class ClaudeRunnerError(RuntimeError):
    pass


def emit(event: dict[str, Any]) -> None:
    print(json.dumps(event, separators=(",", ":")), flush=True)


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def duration_seconds(value: str) -> float:
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(ms|s|m|h|d)?", value.strip())
    if not match:
        raise ValueError(f"invalid timeout: {value}")
    units = {None: 1.0, "ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
    seconds = float(match.group(1)) * units[match.group(2)]
    if seconds <= 0:
        raise ValueError("timeout must be positive")
    return seconds


def read_oauth_token(stream=None) -> str:
    """The token comes from `claude setup-token` (subscription), never an API key."""
    payload = (stream or sys.stdin).read(64 * 1024 + 1)
    if len(payload) > 64 * 1024:
        raise ClaudeRunnerError("Claude OAuth token is unexpectedly large")
    token = payload.strip()
    if not token or any(c.isspace() for c in token):
        raise ClaudeRunnerError("Claude subscription OAuth token was not provided")
    if token.startswith("{"):
        raise ClaudeRunnerError("expected a `claude setup-token` token, not a JSON credentials file")
    if token.startswith("sk-ant-api"):
        raise ClaudeRunnerError("Claude API keys are rejected; use a subscription token from `claude setup-token`")
    return token


def child_environment(token: str, config_dir: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in FORBIDDEN_ENV}
    env.update(
        CLAUDE_CODE_OAUTH_TOKEN=token,
        CLAUDE_CONFIG_DIR=str(config_dir),
        DISABLE_AUTOUPDATER="1",
        DISABLE_TELEMETRY="1",
        DISABLE_ERROR_REPORTING="1",
        # Keep the harness close to Codex's: no cross-turn memory files or bundled skills.
        CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
        CLAUDE_CODE_DISABLE_BUNDLED_SKILLS="1",
    )
    return env


def normalize_usage(raw: Any) -> dict[str, int]:
    """Anthropic usage -> PTXBench usage (cached input is a subset of input)."""
    if not isinstance(raw, dict):
        raw = {}

    def count(name: str) -> int:
        try:
            return max(int(raw.get(name) or 0), 0)
        except (TypeError, ValueError):
            return 0

    cache_read = count("cache_read_input_tokens")
    inputs = count("input_tokens") + count("cache_creation_input_tokens") + cache_read
    output = count("output_tokens")
    details = raw.get("output_tokens_details")
    thinking = 0
    if isinstance(details, dict):
        try:
            thinking = max(int(details.get("thinking_tokens") or 0), 0)
        except (TypeError, ValueError):
            thinking = 0
    return {"input_tokens": inputs, "output_tokens": output, "thinking_tokens": thinking,
            "cache_read_tokens": cache_read, "total_tokens": inputs + output}


def add_usage(*values: dict[str, int]) -> dict[str, int]:
    keys = ("input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens", "total_tokens")
    return {key: sum(int(v.get(key, 0)) for v in values) for key in keys}


def max_usage(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    keys = ("input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens")
    merged = {key: max(int(a.get(key, 0)), int(b.get(key, 0))) for key in keys}
    merged["total_tokens"] = merged["input_tokens"] + merged["output_tokens"]
    return merged


class TranscriptUsage:
    """Final per-message usage from Claude Code's session transcript.

    stream-json reports each assistant message's usage as a snapshot taken
    when the message starts (output_tokens of 2-16 for messages that end with
    tens of thousands of thinking tokens); the transcript JSONL records the
    final usage. Read incrementally: the file only grows during a session.
    """

    def __init__(self, paths):
        self.paths = paths
        self.offsets: dict[Path, int] = {}
        self.partial: dict[Path, bytes] = {}
        self.messages: dict[str, dict[str, int]] = {}

    def poll(self) -> dict[str, dict[str, int]]:
        for path in self.paths():
            try:
                size = path.stat().st_size
            except OSError:
                continue
            offset = self.offsets.get(path, 0)
            if size < offset:  # Rewritten: rescan; per-message maxima stay valid.
                offset, self.partial[path] = 0, b""
            if size == offset:
                continue
            with path.open("rb") as stream:
                stream.seek(offset)
                data = stream.read(size - offset)
            self.offsets[path] = offset + len(data)
            lines = (self.partial.get(path, b"") + data).split(b"\n")
            self.partial[path] = lines.pop()
            for line in lines:
                try:
                    entry = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                message = entry.get("message") if isinstance(entry, dict) else None
                if entry.get("type") != "assistant" or not isinstance(message, dict):
                    continue
                identifier = message.get("id")
                usage = normalize_usage(message.get("usage"))
                if identifier and usage["total_tokens"]:
                    self.messages[identifier] = max_usage(self.messages.get(identifier, {}), usage)
        return self.messages


def usage_event(usage: dict[str, int]) -> dict[str, Any]:
    # Fixed step index: each cumulative update replaces the previous one.
    return {"event": "step_update", "source": SOURCE, "step_update": {
        "step_index": 0, "state": "DONE", "type": "agent_response", "usage": usage}}


class StreamTranslator:
    """Tracks one claude process's usage and capacity signals from stream-json."""

    def __init__(self, base_usage: dict[str, int] | None = None, now=time.time,
                 transcript: TranscriptUsage | None = None):
        self.base = add_usage(base_usage or {})
        self.transcript = transcript
        self.emitted: dict[str, int] | None = None
        self.messages: dict[str, dict[str, int]] = {}
        self.result_usage: dict[str, int] | None = None
        self.result: dict[str, Any] | None = None
        self.session_id: str | None = None
        self.rate_limit: dict[str, Any] | None = None
        self.available = False
        self.now = now

    def attempt_usage(self) -> dict[str, int]:
        streamed = add_usage(*self.messages.values())
        # The final result's usage is authoritative (stream snapshots can
        # undercount output); never let the cumulative value decrease.
        return max_usage(streamed, self.result_usage) if self.result_usage else streamed

    def total_usage(self) -> dict[str, int]:
        fallback = add_usage(self.base, self.attempt_usage())
        recorded = self.transcript.messages if self.transcript else {}
        if not recorded:
            return fallback
        # The transcript spans every attempt of the session; merge it with this
        # attempt's stream per message, and never report less than before.
        merged = add_usage(*(max_usage(recorded.get(i, {}), self.messages.get(i, {}))
                             for i in set(recorded) | set(self.messages)))
        return max_usage(fallback, merged)

    def usage_update(self) -> list[dict[str, Any]]:
        """One cumulative usage event when the total changed since the last one."""
        if self.transcript is not None:
            self.transcript.poll()
        total = self.total_usage()
        if not total["total_tokens"] or total == self.emitted:
            return []
        self.emitted = total
        return [usage_event(total)]

    def handle(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        kind = event.get("type")
        if isinstance(event.get("session_id"), str):
            self.session_id = event["session_id"]
        if kind == "assistant":
            message = event.get("message") or {}
            if not self.available:
                self.available = True
                out.append({"event": "claude_model_available"})
            identifier = message.get("id") or event.get("uuid")
            usage = normalize_usage(message.get("usage"))
            if identifier and usage["total_tokens"]:
                # One API message may be split across several stream events.
                previous = self.messages.get(identifier, {})
                self.messages[identifier] = max_usage(previous, usage)
        elif kind == "rate_limit_event":
            info = event.get("rate_limit_info")
            if isinstance(info, dict):
                self.rate_limit = info
        elif kind == "result":
            self.result = event
            if isinstance(event.get("usage"), dict):
                self.result_usage = normalize_usage(event["usage"])
        if kind in {"assistant", "user", "result"}:
            # By a tool result the previous message is final in the transcript.
            out.extend(self.usage_update())
        return out

    def capacity_error(self) -> dict[str, Any] | None:
        """A rate-limit/overload failure that is worth waiting out."""
        result = self.result
        info = self.rate_limit or {}
        rejected = info.get("status") == "rejected"
        if result is not None and not result.get("is_error"):
            return None
        status = (result or {}).get("api_error_status")
        text = str((result or {}).get("result") or "")
        if not (rejected or status in CAPACITY_STATUSES or (result and CAPACITY_TEXT.search(text))):
            return None
        retry_after = 0
        resets = info.get("resetsAt")
        if rejected and isinstance(resets, (int, float)) and not isinstance(resets, bool):
            retry_after = max(0, int(resets - self.now()))
        return {"kind": "rate_limited" if rejected or status == 429 else "overloaded",
                "message": text[:500] or "Claude subscription rate limited",
                "api_error_status": status, "rate_limit_type": info.get("rateLimitType"),
                "retryAfterSeconds": retry_after}


def denied_tools(*, disable_web: bool) -> tuple[str, ...]:
    return DISALLOWED_TOOLS + (WEB_TOOLS if disable_web else ())


def claude_command(*, prompt: str, model: str, effort: str | None, settings: Path,
                   session_id: str, resume: bool, probe: bool, disable_web: bool,
                   goal: bool = False) -> list[str]:
    command = ["claude", "-p", prompt, "--model", model, "--output-format", "stream-json",
               "--verbose", "--settings", str(settings), "--strict-mcp-config",
               "--setting-sources", "", "--permission-mode", "dontAsk" if probe else "auto"]
    # Claude also treats the built-in /goal as a slash command. The Skill tool
    # and bundled skills stay disabled in goal sessions.
    if not goal:
        command.append("--disable-slash-commands")
    if probe:
        command += ["--tools", "", "--max-turns", "1", "--no-session-persistence"]
    else:
        command += ["--disallowedTools", *denied_tools(disable_web=disable_web), "--tools", "default"]
        command += ["--resume", session_id] if resume else ["--session-id", session_id]
    if effort:
        command += ["--effort", effort]
    return command


def settings_payload(*, disable_web: bool, probe: bool = False) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "permissions": {"defaultMode": "dontAsk" if probe else "auto",
                        "deny": list(denied_tools(disable_web=disable_web))},
        "disableWorkflows": True,
        "includeCoAuthoredBy": False,
        "autoMemoryEnabled": False,
        "cleanupPeriodDays": 3650,
    }
    if disable_web and not probe:
        # Keep the evaluator reachable through the workspace file exchange.
        # Refuse an unsandboxed fallback if bubblewrap is unavailable.
        payload["sandbox"] = {"enabled": True, "failIfUnavailable": True,
                              "autoAllowBashIfSandboxed": False,
                              "allowUnsandboxedCommands": False,
                              "filesystem": {"allowWrite": ["/tmp"]},
                              "network": {"allowedDomains": []}}
    return payload


class Runner:
    def __init__(self, args, token: str):
        self.args = args
        self.token = token
        self.process: subprocess.Popen | None = None
        self.timed_out = False

    def run_claude(self, command, env, translator: StreamTranslator, on_usage) -> int:
        self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, bufsize=1, env=env,
                                        cwd="/workspace" if Path("/workspace").is_dir() else None,
                                        start_new_session=True)
        timer = threading.Timer(duration_seconds(self.args.print_timeout), self.timeout)
        timer.daemon = True
        timer.start()
        stderr_lines: list[str] = []
        reader = threading.Thread(target=lambda: stderr_lines.extend(self.process.stderr), daemon=True)
        reader.start()
        try:
            for line in self.process.stdout:
                line = line.rstrip("\n")
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    emit({"event": "non_json_output", "text": line})
                    continue
                if not isinstance(event, dict):
                    continue
                emit({"event": "claude_stream", "payload": event})
                for derived in translator.handle(event):
                    emit(derived)
                    if derived.get("event") == "step_update":
                        on_usage()
            returncode = self.process.wait()
        finally:
            timer.cancel()
            reader.join(timeout=5)
        if stderr_lines:
            emit({"event": "claude_stderr", "text": "".join(stderr_lines)[-20000:]})
        return returncode

    def timeout(self):
        self.timed_out = True
        self.terminate()

    def terminate(self):
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def probe(args, token: str) -> int:
    with tempfile.TemporaryDirectory(prefix="ptxbench-claude-probe-") as temporary:
        directory = Path(temporary)
        settings = directory / "settings.json"
        save_json(settings, settings_payload(disable_web=True, probe=True))
        translator = StreamTranslator()
        runner = Runner(args, token)
        command = claude_command(prompt=PROBE_PROMPT, model=args.model, effort=args.effort,
                                 settings=settings, session_id="", resume=False, probe=True, disable_web=True)
        returncode = runner.run_claude(command, child_environment(token, directory / "config"),
                                       translator, lambda: None)
        if translator.capacity_error():
            return CAPACITY_EXIT
        result = translator.result or {}
        return 0 if returncode == 0 and not result.get("is_error") else 1


def run_session(args, token: str) -> int:
    state_directory = Path(os.environ.get("PTXBENCH_CLAUDE_STATE_DIR", "/var/ptxbench-claude-state"))
    state_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    config_dir = state_directory / "config"
    config_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (state_directory / "runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = state_directory / "session.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    identity = dict(prompt_sha256=hashlib.sha256(args.prompt.encode()).hexdigest(),
                    model=args.model, effort=args.effort, disable_web=args.disable_web, goal=args.goal,
                    tools="default", disallowed_tools=list(denied_tools(disable_web=args.disable_web)))
    if state and state.get("identity") != identity:
        raise ClaudeRunnerError("saved Claude session does not match this run")
    session_id = state.get("session_id") or str(uuid.uuid4())
    resume = bool(state.get("submitted"))
    base_usage = state.get("usage") or {}

    def transcript_paths():
        ids = {session_id, translator.session_id, *state.get("previous_session_ids", [])}
        return [path for sid in sorted(i for i in ids if i)
                for path in sorted(config_dir.glob(f"projects/*/{sid}.jsonl"))]

    translator = StreamTranslator(base_usage, transcript=TranscriptUsage(transcript_paths))
    settings = state_directory / "settings.json"
    save_json(settings, settings_payload(disable_web=args.disable_web))

    def checkpoint(**changes):
        state.update(changes, identity=identity, session_id=session_id,
                     usage=translator.total_usage(), updated_at=time.time())
        save_json(state_path, state)

    checkpoint(status="running", attempts=int(state.get("attempts", 0)) + 1)
    runner = Runner(args, token)
    previous_handlers = {}

    def stop(signum, _frame):
        runner.terminate()
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[signum] = signal.signal(signum, stop)
    # Claude Code's /goal keeps the session working until the objective holds
    # (counterpart of Codex's thread goal). A resumed session keeps its goal;
    # re-issuing /goal would replace the objective, so resume plainly.
    first_prompt = f"/goal {args.prompt}" if args.goal else args.prompt
    command = claude_command(prompt=CONTINUE_PROMPT if resume else first_prompt, model=args.model,
                             effort=args.effort, settings=settings, session_id=session_id,
                             resume=resume, probe=False, disable_web=args.disable_web, goal=args.goal)
    # Marked before launch: once claude starts, the session file may exist.
    checkpoint(submitted=True)
    try:
        returncode = runner.run_claude(command, child_environment(token, config_dir), translator,
                                       lambda: checkpoint())
    finally:
        # Runs stopped at a turn/token limit never get a final result event;
        # the transcript still has every completed message's final usage.
        for event in translator.usage_update():
            emit(event)
        checkpoint()
        # Never leave a credential file behind in the persistent state.
        (config_dir / ".credentials.json").unlink(missing_ok=True)
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        lock.close()
    if translator.session_id and translator.session_id != session_id:
        # A resumed conversation may continue under a new id; follow it.
        state.setdefault("previous_session_ids", []).append(session_id)
        session_id = translator.session_id
        checkpoint()
    capacity = translator.capacity_error()
    if capacity is not None:
        checkpoint(status="waiting_for_capacity", error=capacity)
        emit({"event": "claude_capacity_checkpoint", "error": capacity, "session_id": session_id})
        return CAPACITY_EXIT
    result = translator.result or {}
    completed = returncode == 0 and result.get("subtype") == "success" and not result.get("is_error")
    status = "completed" if completed else "failed"
    checkpoint(status=status)
    emit({"event": "result", "source": SOURCE, "result": {
        "status": status, "session_id": session_id, "returncode": returncode,
        "timed_out": runner.timed_out, "subtype": result.get("subtype"),
        "num_turns": result.get("num_turns"), "usage": translator.total_usage()}})
    return 0 if completed else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt")
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort")
    parser.add_argument("--disable-web", action="store_true")
    parser.add_argument("--goal", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--print-timeout", default="24h")
    args = parser.parse_args(argv)
    if not args.probe and args.prompt is None:
        parser.error("--prompt is required unless --probe is used")
    for name in FORBIDDEN_ENV:
        os.environ.pop(name, None)
    try:
        token = read_oauth_token()
        return probe(args, token) if args.probe else run_session(args, token)
    except (ClaudeRunnerError, OSError, subprocess.SubprocessError, ValueError) as exc:
        emit({"event": "claude_runner_error", "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
