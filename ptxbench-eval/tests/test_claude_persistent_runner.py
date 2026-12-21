import io
import json

import pytest

from ptxbench_eval import claude_persistent_runner as runner
from ptxbench_eval import launcher
from ptxbench_eval.codex_persistent_runner import CapacitySettings, PERSISTENT_AGENTS


def assistant(message_id, **usage):
    return {"type": "assistant", "session_id": "s1",
            "message": {"id": message_id, "content": [{"type": "text", "text": "x"}], "usage": usage}}


def test_normalize_usage_counts_cache_inside_input():
    usage = runner.normalize_usage({"input_tokens": 2, "cache_creation_input_tokens": 10,
                                    "cache_read_input_tokens": 100, "output_tokens": 7,
                                    "output_tokens_details": {"thinking_tokens": 3}})
    assert usage == {"input_tokens": 112, "output_tokens": 7, "thinking_tokens": 3,
                     "cache_read_tokens": 100, "total_tokens": 119}
    # The launcher must not add cache reads a second time for this source.
    event = runner.usage_event(usage)
    assert launcher._usage_from_event(event, {}) == usage


def test_translator_dedupes_message_ids_and_trusts_result():
    translator = runner.StreamTranslator(base_usage={"input_tokens": 1000, "output_tokens": 10,
                                                     "total_tokens": 1010})
    out = translator.handle(assistant("m1", input_tokens=5, output_tokens=1))
    assert out[0] == {"event": "claude_model_available"}
    translator.handle(assistant("m1", input_tokens=5, output_tokens=4))  # same message, later block
    translator.handle(assistant("m2", input_tokens=6, output_tokens=2))
    assert translator.attempt_usage()["output_tokens"] == 6
    assert translator.total_usage()["total_tokens"] == 1010 + 11 + 6
    translator.handle({"type": "result", "subtype": "success", "is_error": False, "session_id": "s1",
                       "usage": {"input_tokens": 11, "output_tokens": 30}})
    assert translator.attempt_usage() == {"input_tokens": 11, "output_tokens": 30, "thinking_tokens": 0,
                                          "cache_read_tokens": 0, "total_tokens": 41}
    assert translator.total_usage()["total_tokens"] == 1010 + 41
    assert translator.capacity_error() is None


def test_rate_limited_result_is_a_capacity_error_with_retry_after():
    translator = runner.StreamTranslator(now=lambda: 1000)
    translator.handle({"type": "rate_limit_event", "rate_limit_info": {
        "status": "rejected", "resetsAt": 4600, "rateLimitType": "five_hour"}})
    translator.handle({"type": "result", "subtype": "success", "is_error": True,
                       "api_error_status": 429, "result": "Claude AI usage limit reached"})
    error = translator.capacity_error()
    assert error["kind"] == "rate_limited" and error["retryAfterSeconds"] == 3600
    assert error["rate_limit_type"] == "five_hour"


def test_overload_and_ordinary_failures():
    overloaded = runner.StreamTranslator()
    overloaded.handle({"type": "result", "is_error": True, "api_error_status": 529, "result": "Overloaded"})
    assert overloaded.capacity_error()["kind"] == "overloaded"
    failed = runner.StreamTranslator()
    failed.handle({"type": "result", "is_error": True, "api_error_status": 400, "result": "bad request"})
    assert failed.capacity_error() is None
    allowed = runner.StreamTranslator()
    allowed.handle({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected"}})
    allowed.handle({"type": "result", "is_error": False, "result": "done"})
    assert allowed.capacity_error() is None


def test_oauth_token_rejects_api_keys_and_blank_input():
    assert runner.read_oauth_token(io.StringIO("sk-ant-oat01-abc\n")) == "sk-ant-oat01-abc"
    for payload in ("", "  \n", "sk-ant-api03-xyz", "two words", '{"claudeAiOauth":{}}'):
        with pytest.raises(runner.ClaudeRunnerError):
            runner.read_oauth_token(io.StringIO(payload))


def test_child_environment_drops_api_billing(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-secret")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://elsewhere")
    env = runner.child_environment("tok", tmp_path)
    assert "ANTHROPIC_API_KEY" not in env and "ANTHROPIC_BASE_URL" not in env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "tok" and env["CLAUDE_CONFIG_DIR"] == str(tmp_path)
    assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"


def test_claude_preserves_goal_without_enabling_skill_tool(tmp_path):
    command = runner.claude_command(prompt="/goal task", model="claude-opus-5-5", effort="xhigh",
                                    settings=tmp_path / "s.json", session_id="sid",
                                    resume=False, probe=False, disable_web=True, goal=True)
    assert "--disable-slash-commands" not in command
    assert "Skill" in command
    assert command[command.index("--effort") + 1] == "xhigh"


@pytest.mark.parametrize("disable_web", [False, True])
def test_session_tool_permissions_on_start_and_resume(monkeypatch, tmp_path, disable_web):
    monkeypatch.setenv("PTXBENCH_CLAUDE_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "read_oauth_token", lambda: "fake")
    commands = []

    def run_claude(self, command, env, translator, on_usage):
        commands.append(command)
        translator.result = {"subtype": "success"}
        return 0

    monkeypatch.setattr(runner.Runner, "run_claude", run_claude)
    config = {"agent": "claude-persistent", "model": "claude-opus-5-5", "disable_web": disable_web}
    argv = launcher._agent_argv(config, "task")[1:]
    expected = {"Agent", "Task", "Workflow", "ListAgents", "SendMessage",
                "CronCreate", "CronDelete", "CronList", "ScheduleWakeup", "Skill", "AskUserQuestion"}
    if disable_web:
        expected |= {"WebFetch", "WebSearch"}
    for flag in ("--session-id", "--resume"):
        assert runner.main(argv) == 0
        command = commands[-1]
        assert command[command.index(flag) + 1] == json.loads((tmp_path / "session.json").read_text())["session_id"]
        assert command[command.index("--permission-mode") + 1] == "auto"
        assert command[command.index("--setting-sources") + 1] == ""
        assert "--disable-slash-commands" in command
        assert "--dangerously-skip-permissions" not in command
        assert "--strict-mcp-config" in command
        tools = command[command.index("--tools") + 1]
        settings = json.loads((tmp_path / "settings.json").read_text())
        permissions = settings["permissions"]
        denied = command[command.index("--disallowedTools") + 1:command.index("--tools")]
        assert tools == "default" and "--allowedTools" not in command
        assert set(denied) == expected
        assert permissions == {"defaultMode": "auto", "deny": denied}
        assert settings["disableWorkflows"] and not settings["autoMemoryEnabled"]
        if disable_web:
            sandbox = settings["sandbox"]
            assert sandbox["enabled"] and sandbox["failIfUnavailable"]
            assert not sandbox["allowUnsandboxedCommands"] and not sandbox["autoAllowBashIfSandboxed"]
            assert sandbox["network"]["allowedDomains"] == []
        else:
            assert "sandbox" not in settings
        identity = json.loads((tmp_path / "session.json").read_text())["identity"]
        assert identity["tools"] == tools and identity["disallowed_tools"] == denied


def test_capacity_probe_has_no_tools(monkeypatch):
    def run_claude(self, command, env, translator, on_usage):
        assert command[command.index("--permission-mode") + 1] == "dontAsk"
        assert command[command.index("--tools") + 1] == ""
        assert "--no-session-persistence" in command
        with open(command[command.index("--settings") + 1]) as settings:
            payload = json.load(settings)
        assert "sandbox" not in payload
        assert payload["permissions"]["defaultMode"] == "dontAsk"
        return 0

    monkeypatch.setattr(runner.Runner, "run_claude", run_claude)
    monkeypatch.setattr(runner, "read_oauth_token", lambda: "fake")
    assert runner.main(["--probe", "--model", "claude-opus-5-5"]) == 0


def test_launcher_claude_auth_argv_and_container_args(tmp_path):
    token = tmp_path / "token"
    token.write_text("sk-ant-oat01-abc\n")
    config = {"agent": "claude-persistent", "model": "claude-opus-5-5", "effort": "xhigh",
              "disable_web": True, "claude_auth_file": str(token), "print_timeout": "24h"}
    assert launcher._agent_kind(config) in PERSISTENT_AGENTS
    assert launcher._agent_harness("claude-persistent") == "claude"
    assert launcher._agent_auth(config, "claude-persistent") == "sk-ant-oat01-abc"
    assert launcher._agent_argv(config, "PROMPT") == [
        "ptxbench-claude-persistent", "--prompt", "PROMPT", "--model", "claude-opus-5-5",
        "--effort", "xhigh", "--disable-web", "--print-timeout", "24h"]
    assert "systempaths=unconfined" in launcher._agent_container_security_args("claude-persistent")
    assert launcher._agent_container_tmpfs_args("claude-persistent") == []
    CapacitySettings.from_config({**config, "codex_persistent": {"gpu_policy": "retain"}})
    token.write_text("sk-ant-api03-key")
    with pytest.raises(ValueError, match="API keys"):
        launcher._agent_auth(config, "claude-persistent")
    goal = launcher._agent_argv({**config, "add_goal_command": True}, "PROMPT")
    assert goal[goal.index("--disable-web") + 1] == "--goal"
    # The runner adds /goal itself; the stored prompt stays identical to Codex's.
    assert launcher._prompt_for_agent("claude-persistent", "BASE", add_goal_command=True) == "BASE"
    with pytest.raises(ValueError, match="Codex-only"):
        launcher._agent_argv({**config, "serviceTier": "priority"}, "PROMPT")


def test_claude_prompt_uses_native_cli_policy():
    prompt = launcher._prompt_for_agent("claude-persistent", "BASE", disable_web=True)
    codex = launcher._prompt_for_agent("codex-persistent", "BASE", disable_web=True)
    assert prompt == codex and "provided `ptxbench-eval`" in prompt


def test_forbidden_web_tool_detects_claude_tool_use():
    event = {"event": "claude_stream", "payload": {"type": "assistant", "message": {
        "content": [{"type": "tool_use", "name": "WebFetch", "input": {}}]}}}
    assert launcher._forbidden_web_tool(event) == "WebFetch"
    event["payload"]["message"]["content"][0]["name"] = "Bash"
    assert launcher._forbidden_web_tool(event) is None
    assert launcher._forbidden_web_tool({"event": "claude_stream", "payload": {"type": "user"}}) is None


def test_probe_model_uses_claude_runner(monkeypatch, tmp_path):
    token = tmp_path / "token"
    token.write_text("sk-ant-oat01-abc")
    calls = []

    class Result:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return Result()

    from ptxbench_eval import codex_persistent_runner
    monkeypatch.setattr(codex_persistent_runner.subprocess, "run", fake_run)
    config = {"agent": "claude-persistent", "agent_image": "img", "model": "claude-opus-5-5",
              "effort": "xhigh", "claude_auth_file": str(token), "experiment_root": str(tmp_path)}
    assert codex_persistent_runner.probe_model(config) is True
    command, kwargs = calls[0]
    assert "ptxbench-claude-persistent" in command and "--probe" in command
    assert kwargs["input"] == "sk-ant-oat01-abc"
    assert json.loads((tmp_path / "capacity-probes.jsonl").read_text())["returncode"] == 0


def transcript_line(message_id, **usage):
    return json.dumps({"type": "assistant", "message": {"id": message_id, "usage": usage}}) + "\n"


def test_transcript_supplies_final_output_tokens_incrementally(tmp_path):
    path = tmp_path / "session.jsonl"
    path.write_text(json.dumps({"type": "user", "message": {"content": "hi"}}) + "\n")
    reader = runner.TranscriptUsage(lambda: [path])
    translator = runner.StreamTranslator(transcript=reader)
    # The stream reports a start-of-message snapshot (output_tokens=2).
    translator.handle(assistant("m1", input_tokens=10, cache_read_input_tokens=90, output_tokens=2))
    assert translator.total_usage()["output_tokens"] == 2
    with path.open("a") as stream:  # Final usage lands in the transcript, half a line at first.
        line = transcript_line("m1", input_tokens=10, cache_read_input_tokens=90, output_tokens=16000)
        stream.write(line[:20])
    assert translator.usage_update() == []  # incomplete line is held back
    with path.open("a") as stream:
        stream.write(line[20:])
    events = translator.handle({"type": "user", "message": {"content": []}})
    assert events[-1]["step_update"]["usage"] == {"input_tokens": 100, "output_tokens": 16000,
                                                  "thinking_tokens": 0, "cache_read_tokens": 90,
                                                  "total_tokens": 16100}
    assert translator.usage_update() == []  # unchanged totals are not re-emitted


def test_transcript_spans_resumed_attempts_without_double_counting(tmp_path):
    path = tmp_path / "session.jsonl"
    path.write_text(transcript_line("old", input_tokens=500, output_tokens=5000)
                    + transcript_line("new", input_tokens=700, output_tokens=300))
    # Base usage saved by the first attempt undercounted output (stream snapshot).
    translator = runner.StreamTranslator(base_usage=runner.normalize_usage({"input_tokens": 500,
                                                                            "output_tokens": 3}),
                                         transcript=runner.TranscriptUsage(lambda: [path]))
    translator.handle(assistant("new", input_tokens=700, output_tokens=4))
    total = translator.total_usage()
    assert total["input_tokens"] == 1200 and total["output_tokens"] == 5300
    assert total["total_tokens"] == 6500
