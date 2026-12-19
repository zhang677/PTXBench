from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

from .candidate_policy import policy_metadata, validate_policy
from .cutedsl import source_snapshot
from .eval_exchange import EvalExchangeBroker
from . import submission_usage
from .codex_persistent_runner import CapacitySettings, PERSISTENT_AGENTS, unsnapshotted_session
from .feedback import BLIND_REFINEMENT_PROMPT, feedback_style_from_config
from .models import WorkloadManifest, normalized_usage, validate_language_contract
from .registry import Registry, TERMINAL_STATES
from .task_view import agent_task_payload, task_view_from_config, validate_task_view
from .token_budget import budget_crossing, budget_tokens, validate_token_budget_accounting
from .util import append_jsonl, atomic_write_json, json_digest, read_json, utc_now


def resolve_run_options(config: dict[str, Any]) -> dict[str, Any]:
    """Validate experiment-wide options and apply an optional shared context tag."""
    validate_token_budget_accounting(config.get("token_budget_accounting", "default"))
    shell = config.get("agy_sandbox_shell", False)
    if not isinstance(shell, bool):
        raise ValueError("agy_sandbox_shell must be true or false")
    if shell and (_agent_kind(config) != "agy" or not _disable_web(config)):
        raise ValueError("agy_sandbox_shell requires agent=agy and disable_web=true")
    validate_policy(config.get("kernel_policy", "default"), config.get("language"))
    for run in config.get("runs") or []:
        for key in ("token_budget", "token_budget_accounting", "max_turns", "kernel_policy", "agy_sandbox_shell"):
            if key in run:
                raise ValueError(f"{key} is experiment-wide and must be set at the top level")
    if "prompt_tag" not in config:
        return config
    tag = _required_config_string(config, "prompt_tag")
    return dict(config, runs=[dict(run, prompt_tag=tag) for run in config.get("runs", [])])


def _kernel_policy(config: dict[str, Any]) -> dict[str, str] | None:
    """Keep legacy runs without policy provenance equivalent to the default."""
    policy = config.get("kernel_policy", "default")
    return None if policy == "default" else policy_metadata(policy)


def _matches_kernel_policy(saved: Any, expected: dict[str, str] | None) -> bool:
    """The policy ID defines compatibility. The digest records the implementation."""
    if expected is None:
        return saved is None
    return isinstance(saved, dict) and saved.get("id") == expected["id"]


def _iterative_prompt(config: dict[str, Any]) -> bool:
    """Use the same goal-free instructions in both paper refinement conditions."""
    return (config.get("feedback_style") in ("multiturn", "blind")
            and config.get("task_view") == "multiturn"
            and config.get("add_goal_command") is False and not config.get("target_speedup"))


def _load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("experiment config must be a JSON object")
    value["_config_dir"] = str(path.resolve().parent)
    return resolve_run_options(value)


def _resolve(config: dict[str, Any], value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(config["_config_dir"]) / path


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _required_config_string(config: dict[str, Any], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} is required")
    return value.strip()


def _disable_web(config: dict[str, Any]) -> bool:
    value = config.get("disable_web", False)
    if not isinstance(value, bool):
        raise ValueError("disable_web must be true or false")
    return value


def _codex_service_tier(config: dict[str, Any]) -> str | None:
    value = config.get("serviceTier")
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("serviceTier must be a non-empty string")
    return value.strip()


_WORKLOAD_SELECTOR_KEYS = ("task_id", "definition", "workload_uuid")
_AGY_PTXBENCH_MCP_TIMEOUT_SECONDS = 960


def _workload_config_for_run(
    config: dict[str, Any], run: dict[str, Any]
) -> dict[str, Any]:
    """Return config with one run's workload selectors applied.

    Workload selectors may be supplied either together on the run or together
    at the experiment top level for compatibility with existing configs.
    """

    present = [key for key in _WORKLOAD_SELECTOR_KEYS if key in run]
    if present and len(present) != len(_WORKLOAD_SELECTOR_KEYS):
        missing = [key for key in _WORKLOAD_SELECTOR_KEYS if key not in run]
        run_id = run.get("run_id", "<unknown>")
        raise ValueError(
            f"run {run_id} has incomplete workload selectors; missing: "
            + ", ".join(missing)
        )
    if not present:
        return config
    merged = dict(config)
    for key in _WORKLOAD_SELECTOR_KEYS:
        merged[key] = run[key]
    return merged


def _profile_get_json(base_url: str, path: str) -> Any:
    url = f"{base_url.rstrip('/')}{path}"
    try:
        response = requests.get(url, timeout=(3, 10))
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, TypeError, ValueError) as exc:
        raise ValueError(f"profiling request failed for {url}: {exc}") from exc


def _service_workload_manifest(config: dict[str, Any]) -> WorkloadManifest:
    """Resolve one immutable workload manifest from the profiling service."""

    base_url = _required_config_string(config, "profile_base_url").rstrip("/")
    definition_name = _required_config_string(config, "definition")
    workload_uuid = _required_config_string(config, "workload_uuid")

    health = _profile_get_json(base_url, "/health")
    if not isinstance(health, dict):
        raise ValueError("profiling-service health response is not an object")
    backends = health.get("backends") or health.get("workers") or []
    healthy = (
        health.get("status") == "ok"
        and isinstance(backends, list)
        and bool(backends)
        and all(
            isinstance(backend, dict) and backend.get("healthy") is True
            for backend in backends
        )
        and int(health.get("queue_size") or 0) == 0
    )
    if not healthy:
        raise ValueError(
            "profiling service is not ready: "
            + json.dumps(health, sort_keys=True)
        )

    encoded_definition = quote(definition_name, safe="")
    definition_path = f"/definitions/{encoded_definition}"
    workloads_path = f"{definition_path}/workloads"
    definition_payload = _profile_get_json(base_url, definition_path)
    if not isinstance(definition_payload, dict):
        raise ValueError(
            f"profiling definition {definition_name} is not an object"
        )
    if definition_payload.get("name") != definition_name:
        raise ValueError(
            "profiling service returned the wrong definition: "
            f"expected {definition_name}, got {definition_payload.get('name')}"
        )

    workloads = _profile_get_json(base_url, workloads_path)
    if not isinstance(workloads, list):
        raise ValueError(
            f"profiling workloads for {definition_name} are not a list"
        )
    matches = [
        workload
        for workload in workloads
        if isinstance(workload, dict)
        and (workload.get("uuid") or workload.get("workload_uuid"))
        == workload_uuid
    ]
    if len(matches) != 1:
        raise ValueError(
            f"profiling service has {len(matches)} matches for workload "
            f"{workload_uuid} under definition {definition_name}"
        )

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "task_id": _required_config_string(config, "task_id"),
        "definition": definition_name,
        "workload_uuid": workload_uuid,
        "language": _required_config_string(config, "language"),
        "target_hardware": config.get("target_hardware"),
        "definition_payload": definition_payload,
        "workload_payload": matches[0],
        "profile_source": {
            "base_url": base_url,
            "definition_path": definition_path,
            "workloads_path": workloads_path,
        },
    }
    validate_language_contract(config)
    if config["language"] == "cuda":
        manifest["binding"] = config["binding"]
        manifest["nvcc_gencode"] = config["nvcc_gencode"]
    if "target_speedup" in config:
        manifest["target_speedup"] = config["target_speedup"]
    return WorkloadManifest.parse(manifest)


def _workload_manifest(config: dict[str, Any]) -> WorkloadManifest:
    if "workload_manifest" in config:
        raise ValueError(
            "workload_manifest is forbidden; select definition and workload_uuid "
            "from profile_base_url"
        )
    return _service_workload_manifest(config)


def _load_prompt_hub(path: Path) -> dict[str, list[str]]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read prompt-tag hub from {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"prompt-tag hub must be a JSON object: {path}")
    hub: dict[str, list[str]] = {}
    for tag, items in value.items():
        if (
            not isinstance(tag, str)
            or not isinstance(items, list)
            or not all(isinstance(item, str) for item in items)
        ):
            raise ValueError(
                f"invalid prompt-tag hub entry for {tag!r}; expected a list of strings"
            )
        hub[tag] = items
    return hub


def _prompt_tag_files(
    prompt_tag: str,
    hub: dict[str, list[str]],
    *,
    stack: tuple[str, ...] = (),
) -> list[str]:
    if prompt_tag in stack:
        cycle = " -> ".join((*stack, prompt_tag))
        raise ValueError(f"cycle in prompt-tag hub: {cycle}")
    if prompt_tag not in hub:
        raise ValueError(f"prompt_tag is not present in the prompt-tag hub: {prompt_tag}")

    files: list[str] = []
    for item in hub[prompt_tag]:
        if item in hub:
            files.extend(
                _prompt_tag_files(item, hub, stack=(*stack, prompt_tag))
            )
            continue
        if Path(item).suffix.lower() not in {".md", ".h"}:
            raise ValueError(
                f"prompt tag {prompt_tag!r} references unsupported context file: {item}"
            )
        files.append(item)
    return files


def _prompt_context_sources(
    prompt_tag: str,
    hub: dict[str, list[str]],
    root: Path,
) -> list[tuple[str, Path]]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"prompt_files_root is not a directory: {root}")
    sources: list[tuple[str, Path]] = []
    for relative_value in _prompt_tag_files(prompt_tag, hub):
        relative = Path(relative_value)
        if relative.is_absolute():
            raise ValueError(f"prompt-tag context path must be relative: {relative_value}")
        source = (root / relative).resolve()
        try:
            source.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"prompt-tag context path escapes prompt_files_root: {relative_value}"
            ) from exc
        if not source.is_file():
            raise ValueError(f"prompt-tag context file does not exist: {source}")
        sources.append((relative.as_posix(), source))
    return sources


def _example_key(language: str) -> str:
    return {"cuda": "tvm_ffi_example", "cutedsl": "cutedsl_example", "triton": "triton_example"}[language]


def _language_label(language: str) -> str:
    return {"cuda": "TVM-FFI", "cutedsl": "CuTeDSL", "triton": "Triton"}[language]


def _materialize_prompt_context(
    workspace: Path,
    sources: list[tuple[str, Path]],
    example_source_path: Path | None,
    *,
    language: str = "cuda",
) -> dict[str, Any]:
    markdown_sources = [item for item in sources if item[1].suffix.lower() == ".md"]
    header_sources = [item for item in sources if item[1].suffix.lower() == ".h"]
    markdown = "".join(path.read_text() + "\n\n" for _, path in markdown_sources)
    knowledge = markdown.rstrip() + "\n"
    if example_source_path is not None:
        example_intro = (
            "\n\n## CuTeDSL integration example\n\n"
            "Follow this destination-passing wrapper, DLPack conversion, dynamic-layout "
            "marking, CUDA stream handling, and compile-once/execute-many pattern.\n\n```python\n"
            if language == "cutedsl" else
            "\n\n## Triton integration example\n\n"
            "Follow this destination-passing Python wrapper and Triton kernel launch pattern.\n\n```python\n"
            if language == "triton" else
            "\n\n## Required TVM-FFI wrapper example\n\n"
            "Use this exact registration and destination-passing pattern.\n\n```cpp\n"
        )
        knowledge = markdown.rstrip() + (
            example_intro
            + example_source_path.read_text().rstrip()
            + "\n```\n"
        )
    (workspace / "knowledge_pack.md").write_text(knowledge)

    header_names: dict[str, Path] = {}
    for _, source in header_sources:
        previous = header_names.get(source.name)
        if previous is not None and previous != source:
            raise ValueError(
                f"prompt-tag headers have the same basename: {previous} and {source}"
            )
        header_names[source.name] = source
        shutil.copyfile(source, workspace / source.name)

    def provenance(relative: str, source: Path, workspace_path: str) -> dict[str, str]:
        content = source.read_text()
        return {
            "path": relative,
            "source": str(source),
            "workspace_path": workspace_path,
            "sha256": _sha256_text(content),
        }

    result = {
        "knowledge_pack_sha256": _sha256_text(knowledge),
        "knowledge_pack_sources": [
            provenance(relative, source, "knowledge_pack.md")
            for relative, source in markdown_sources
        ],
        "header_files": [
            provenance(relative, source, source.name)
            for relative, source in header_sources
        ],
    }
    if example_source_path is not None:
        example_key = _example_key(language)
        result.update({
            f"{example_key}_sha256": _sha256_text(example_source_path.read_text()),
            f"{example_key}_source": str(example_source_path),
        })
    return result


def _cutedsl_source(config: dict[str, Any]) -> dict[str, Any] | None:
    if config.get("language") != "cutedsl":
        return None
    path = _resolve(config, _required_config_string(config, "cutedsl_source")).resolve()
    return source_snapshot(path)


def _cutedsl_mount_args(config: dict[str, Any]) -> list[str]:
    if config.get("language") != "cutedsl":
        return []
    path = _resolve(config, _required_config_string(config, "cutedsl_source")).resolve()
    return ["-v", f"{path}:/workspace/cutedsl:ro"]


_CODEX_AGENTS = frozenset({"codex", "codex-persistent"})
# Agents with a shell that submit through the native `ptxbench-eval` command
# (or Codex's optional MCP tool); AGY submits through MCP only.
_CLI_AGENTS = _CODEX_AGENTS | {"claude-persistent"}


def _agent_kind(config: dict[str, Any]) -> str:
    value = str(config.get("agent", "agy")).strip().lower()
    if value == "antigravity":
        value = "agy"
    if value not in {"agy", "codex", "codex-persistent", "claude-persistent"}:
        raise ValueError(f"unsupported coding agent: {value}")
    return value


def _add_goal_command(config: dict[str, Any], agent: str) -> bool:
    value = config.get("add_goal_command", agent == "agy")
    if not isinstance(value, bool):
        raise ValueError("add_goal_command must be true or false")
    return value


def _codex_use_mcp(config: dict[str, Any]) -> bool:
    value = config.get("codex_use_mcp", False)
    if not isinstance(value, bool):
        raise ValueError("codex_use_mcp must be true or false")
    return value


def _agent_harness(agent: str) -> str:
    if agent == "agy":
        return "antigravity"
    return "claude" if agent == "claude-persistent" else "codex"


_AGY_NO_WEB_AGENT = "ptxbench-no-web"


def _agy_no_web_agent_definition(*, sandbox_shell: bool = False) -> str:
    if sandbox_shell:
        tools = "  - read_file\n  - write_file\n  - edit_file\n  - run_command"
        policy = "sandbox"
        scope = "with sandboxed local commands"
        instructions = (
            "Work only with files under /workspace and the provided workload.\n"
            "Use sandboxed commands such as ls, find, and grep to discover local files.\n"
            "Do not request unsandboxed commands. Do not use browser, URL-reading, "
        )
    else:
        tools = """  - list_dir
  - view_file
  - grep_search
  - write_to_file
  - replace_file_content
  - multi_replace_file_content"""
        policy = "off"
        scope = "without web or shell access"
        instructions = (
            "Work only with the files under /workspace. Do not use terminal, command,\n"
            "browser, URL-reading, "
        )
    return f"""---
name: ptxbench-no-web
description: Implements and evaluates one PTXBench CUDA kernel {scope}.
tools:
{tools}
mainAgent: true
subagent: false
inheritMcp: true
commandExecutionPolicy: {policy}
---

# PTXBench no-web agent

{instructions}web-search, subagent, or external-network tools.

Create and revise /workspace/kernel.cu with the file tools. Evaluate it only by
calling the `ptxbench-eval` MCP server's `evaluate_kernel` tool. That tool
takes no arguments, evaluates the fixed kernel and workload paths, and waits
for complete feedback. Never try to invoke `ptxbench-eval` through a shell.
"""


def _agent_home(registry: Registry, run_id: str, agent: str) -> Path:
    directory = {"agy": "antigravity_home", "claude-persistent": "claude_home"}.get(agent, "codex_home")
    return registry.root / directory / run_id


def _unsnapshotted_codex_session(
    registry: Registry, run_id: str, record: dict[str, Any]
) -> dict[str, Any] | None:
    """Prelaunch failure record when resuming the run's Codex session would rewind it."""
    started_at = (record.get("process") or {}).get("started_at")
    stale = unsnapshotted_session(
        _agent_home(registry, run_id, "codex-persistent") / "persistent",
        datetime.fromisoformat(started_at).timestamp() if started_at else None,
    )
    if stale is None:
        return None
    return {
        "kind": "codex_session_not_snapshotted",
        "scope": "prelaunch",
        "observed_at": utc_now(),
        "message": (
            f"{run_id}: the previous attempt (started {started_at}) left Codex thread "
            f"{stale['thread_id']} without a snapshot taken after it started, so it was killed "
            "hard; resuming would rewind the conversation behind /workspace and the recorded "
            "evaluations. Refusing to resume."
        ),
        **stale,
    }


def _agent_credential_env(agent: str) -> str | None:
    return "GEMINI_API_KEY" if agent == "agy" else None


def _codex_plan_auth(config: dict[str, Any]) -> str:
    value = config.get("codex_auth_file")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("codex_auth_file is required for Codex plan authentication")
    path = _resolve(config, value)
    try:
        payload = path.read_text()
        auth = json.loads(payload)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read Codex plan authentication from {path}") from exc
    if not isinstance(auth, dict) or auth.get("auth_mode") != "chatgpt":
        raise ValueError(f"Codex auth file is not a ChatGPT plan login: {path}")
    # Pass only the ChatGPT-plan credentials to the container. Codex-managed
    # auth files can contain an OPENAI_API_KEY placeholder even in ChatGPT mode;
    # do not propagate that field, regardless of whether it is null or populated.
    auth.pop("OPENAI_API_KEY", None)
    return json.dumps(auth, separators=(",", ":"))


def _claude_plan_auth(config: dict[str, Any]) -> str:
    """Subscription OAuth token from `claude setup-token`; API keys are rejected."""
    value = config.get("claude_auth_file")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("claude_auth_file is required for Claude subscription authentication")
    path = _resolve(config, value)
    try:
        token = path.read_text().strip()
    except OSError as exc:
        raise ValueError(f"could not read Claude subscription token from {path}") from exc
    if not token or any(c.isspace() for c in token):
        raise ValueError(f"Claude token file must hold one `claude setup-token` token: {path}")
    if token.startswith("sk-ant-api"):
        raise ValueError(f"Claude API keys are not allowed; use a subscription token: {path}")
    if token.startswith("{"):
        # ~/.claude/.credentials.json holds a short-lived access token plus a
        # rotating refresh token; refreshing it in containers would race the
        # host login. Use a long-lived token from `claude setup-token`.
        raise ValueError(f"{path} is a JSON credentials file; claude_auth_file must hold "
                         "the token printed by `claude setup-token`")
    return token


def _agent_auth(config: dict[str, Any], agent: str) -> str | None:
    """Credential passed on the agent container's stdin (never argv/env files)."""
    if agent in _CODEX_AGENTS:
        return _codex_plan_auth(config)
    if agent == "claude-persistent":
        return _claude_plan_auth(config)
    return None


def _agent_argv(config: dict[str, Any], prompt: str) -> list[str]:
    agent = _agent_kind(config)
    disable_web = _disable_web(config)
    if agent == "claude-persistent":
        if _codex_use_mcp(config) or config.get("serviceTier"):
            raise ValueError("codex_use_mcp and serviceTier are Codex-only")
        command = ["ptxbench-claude-persistent", "--prompt", prompt, "--model", config["model"]]
        if config.get("effort"):
            command.extend(["--effort", config["effort"]])
        if disable_web:
            command.append("--disable-web")
        if _add_goal_command(config, agent):
            command.append("--goal")
        command.extend(["--print-timeout", config.get("print_timeout", "24h")])
        return command
    if agent == "agy":
        command = ["agy", "-p", prompt, "--model", config["model"]]
        if config.get("agy_sandbox_shell"):
            # Avoid AGY's auto mode, which can approve commands outside the sandbox.
            command = ["ptxbench-agy-sandbox", *command, "--sandbox", "--mode", "accept-edits"]
        effort = config.get("effort")
        if effort:
            command.extend(["--effort", effort])
        command.extend(
            [
                "--output-format",
                "stream-json",
                *(
                    ["--agent", _AGY_NO_WEB_AGENT]
                    if disable_web
                    else []
                ),
                *([] if disable_web else ["--dangerously-skip-permissions"]),
                "--print-timeout",
                config.get("print_timeout", "24h"),
            ]
        )
        return command

    command = [
        "ptxbench-codex-persistent" if agent == "codex-persistent" else "ptxbench-codex",
        "--prompt",
        prompt,
        "--model",
        config["model"],
    ]
    service_tier = _codex_service_tier(config)
    if service_tier is not None:
        command.extend(["--service-tier", service_tier])
    effort = config.get("effort")
    if effort:
        command.extend(["--effort", effort])
    if disable_web:
        command.append("--disable-web")
    if _codex_use_mcp(config):
        command.append("--evaluation-via-mcp")
    if _add_goal_command(config, agent):
        command.append("--goal")
    command.extend(["--print-timeout", config.get("print_timeout", "24h")])
    return command


def _goal_instructions(target_speedup: float | int | None) -> str:
    completion = "passes all correctness tests"
    if target_speedup is not None:
        completion += f" and reports `min_speedup >= {target_speedup}`"
    return f"""The goal is complete only when the latest `ptxbench-eval` result {completion}.
Compilation errors, numerical failures, timeouts, placeholder kernels,
scaffolds, or conclusions that the task is too complex are not completion.
Continue revising and evaluating until the goal is complete. Believe in yourself, you have succeeded before.
"""


def _prompt_for_agent(
    agent: str,
    base_prompt: str,
    *,
    add_goal_command: bool = False,
    disable_web: bool = False,
    evaluation_via_mcp: bool = False,
    agy_sandbox_shell: bool = False,
) -> str:
    prompt = base_prompt
    if disable_web:
        if agy_sandbox_shell:
            policy = (
                "Use local files only. Use sandboxed commands such as ls, find, and grep "
                "to discover the available headers. Never request unsandboxed execution. "
                "Do not use web search, browser, URL-reading, or network tools. "
                "Submit only through the `ptxbench-eval` MCP server's `evaluate_kernel` tool."
            )
        elif agent == "agy":
            policy = (
                "Don't use web search. Only refer to local files.\n"
                "Do not use browser, URL-reading, terminal, or command tools. The only "
                "permitted external operation is calling the "
                "`ptxbench-eval` MCP server's `evaluate_kernel` tool."
            )
        elif evaluation_via_mcp:
            policy = (
                "Don't use web search. Only refer to local files.\n"
                "Do not use browser or URL-reading tools. Submit kernels only by calling "
                "the `ptxbench-eval` MCP server's `evaluate_kernel` tool."
            )
        else:
            policy = (
                "Don't use web search. Only refer to local files.\n"
                "Do not use browser or URL-reading tools. The only permitted external "
                "operation is submitting kernels with the provided `ptxbench-eval` "
                "command."
            )
        prompt = f"{prompt.rstrip()}\n\n{policy}\n"
    if add_goal_command and agent == "agy":
        return f"/goal {prompt}"
    return prompt


def _agent_prompt(
    *,
    target_speedup: float | int | None,
    evaluation_via_mcp: bool = False,
    task_view: str = "full",
    language: str = "cuda",
    cutedsl_version: str | None = None,
    iterative: bool = False,
) -> str:
    task_view = validate_task_view(task_view)
    goal_instructions = (
        "Continue iteratively improving the kernel's correctness and performance. "
        "Submit each complete candidate for evaluation."
        if iterative else _goal_instructions(target_speedup)
    )
    if evaluation_via_mcp:
        evaluation_instructions = """Read and edit /workspace/kernel.cu. Submit every candidate by calling the
`ptxbench-eval` MCP server's `evaluate_kernel` tool. It accepts no arguments
and always evaluates /workspace/kernel.cu against /opt/ptxbench/workload.json.

The evaluation tool will return feedback eventually although it might sometimes take minutes. Only submit complete kernels. It can only provide feedback for kernels that implrment the workload.
While the profiling is running, you may also reflect and improve /workspace/kernel.cu.
You must not submit another candidate until the current feedback arrives because the gateway rejects concurrent submissions for the same run with HTTP 409. If you receive HTTP 409, wait for the in-flight request's feedback instead of retrying immediately."""
    else:
        evaluation_instructions = """Read and edit /workspace/kernel.cu. Submit every candidate using exactly:

   `ptxbench-eval /workspace/kernel.cu /opt/ptxbench/workload.json`

`ptxbench-eval` will return feedback eventually although it might sometimes take minutes. Only submit complete kernels. `ptxbench-eval` can only provide feedback for kernels that implrment the workload.
While the profiling is running, you may also reflect and improve /workspace/kernel.cu.
You must not submit another candidate until the current feedback arrives because the gateway rejects concurrent submissions for the same run with HTTP 409. If you receive HTTP 409, wait for the in-flight request's feedback instead of retrying immediately."""
    task_description = (
        "The file is the authoritative task definition; use it to determine the reference behavior,\n"
        "input and output contract, symbolic shapes, dtypes, and constraints."
        if task_view == "multiturn"
        else "The file is the authoritative task specification; use it to determine the reference behavior,\n"
        "input and output contract, shapes, dtypes, constraints, and target hardware."
    )
    implementation_instructions = """Your task is to implement an optimized CUDA-PTX kernel with a host `run`
function that implements the reference specified in that file.

Create and work in /workspace/kernel.cu. The GPU architecture knowledge and the required TVM-FFI wrapper example are merged into /workspace/knowledge_pack.md. Helper headers are listed as individual .h files in /workspace.
The headers and wrapper example are reference material. Keep kernel.cu self-contained and not rely on these local helper files because only kernel.cu is submitted and the evaluation environment doesn't have those local heeader files in /workspace.
You must optimize the CUDA kernels with architecure-specific PTX instructions. Naive for-loop kernels are not acceptable."""
    environment_instructions = "The current environment doesn't have any CUDA related software."
    if language == "cutedsl":
        evaluation_instructions = evaluation_instructions.replace("kernel.cu", "kernel.py")
        implementation_instructions = f"""Your task is to implement an optimized CuTeDSL kernel in /workspace/kernel.py.
Define a Python `run` function receiving all definition inputs followed by all
preallocated definition outputs, each in definition order. Write results into
those outputs without allocating or replacing them. Use CuTeDSL for GPU computation;
PyTorch may provide tensor views and the current stream, but must not compute the result.

GPU architecture knowledge and a CuTeDSL integration example are in
/workspace/knowledge_pack.md. The CuTeDSL
{cutedsl_version or 'service-matched'} source is mounted read-only at /workspace/cutedsl.
Keep kernel.py self-contained: only that file is submitted. In the submitted
kernel, import cutlass and cuda normally; those packages are installed in the
profiling service. The local CuTeDSL snapshot is for source inspection only and
cannot be imported in this agent environment because its compiled runtime libraries
are absent.
Use architecture-specific CuTeDSL operations to optimize the kernel."""
        environment_instructions = (
            "This is a CPU-only agent environment. CuTeDSL JIT compilation and GPU execution "
            "happen in the profiling service through the provided evaluator."
        )
    elif language == "triton":
        evaluation_instructions = evaluation_instructions.replace("kernel.cu", "kernel.py")
        implementation_instructions = """Your task is to implement an optimized Triton kernel in /workspace/kernel.py.
Define a Python `run` function receiving all definition inputs followed by all
preallocated definition outputs, each in definition order. Write results into
those outputs without allocating or replacing them. Use Triton for GPU computation;
PyTorch may provide tensor views, but must not compute the result.

GPU architecture knowledge and a Triton integration example are in
/workspace/knowledge_pack.md. Keep kernel.py self-contained: only that file is
submitted. Import triton and triton.language normally; those packages are
installed in the profiling service. The Python run wrapper should launch your
@triton.jit kernels with the supplied tensors.
Use architecture-specific Triton operations to optimize the kernel."""
        environment_instructions = (
            "This is a CPU-only agent environment. Triton JIT compilation and GPU execution "
            "happen in the profiling service through the provided evaluator."
        )
    revision = "Use the returned feedback to revise the implementation."
    if iterative:
        revision = "After each submission, revise the implementation."
        implementation_instructions = implementation_instructions.replace(
            "Helper headers are listed as individual .h files", "Any supplied helper headers are individual .h files"
        )
        evaluation_instructions = evaluation_instructions.rsplit("\n\n", 1)[0] + (
            "\n\nOnly submit complete kernels. Wait for each response before submitting another "
            "candidate. Evaluation can take several minutes."
        )
    return f"""{goal_instructions}

Do not write or edit any code before reading `/opt/ptxbench/workload.json` completely.
{task_description}

{implementation_instructions}

{evaluation_instructions}
Do not use unbounded `tail -f`, `watch`, or infinite polling loops. Use bounded inspection such as `tail -n`, a finite retry loop, or `timeout` so control always returns to you.
{environment_instructions}
Do not call the profiling service directly or create an alternative evaluator or benchmark.
{revision} You can also store positive and negative experiences in `/workspace` to augment yourself.
Keep optimizing after correctness.
"""


def prepare(config: dict[str, Any]) -> Registry:
    config = resolve_run_options(config)
    kernel_policy = _kernel_policy(config)
    accounting = config.get("token_budget_accounting", "default")
    validate_language_contract(config)
    cutedsl_source = _cutedsl_source(config)
    feedback_style = feedback_style_from_config(config)
    task_view = task_view_from_config(config)
    agent = _agent_kind(config)
    CapacitySettings.from_config(config)
    add_goal_command = _add_goal_command(config, agent)
    codex_use_mcp = _codex_use_mcp(config)
    if codex_use_mcp and agent not in _CODEX_AGENTS:
        raise ValueError("codex_use_mcp is only supported for the Codex agent")
    disable_web = _disable_web(config)
    if agent in _CODEX_AGENTS:
        _codex_service_tier(config)
    harness = _agent_harness(agent)
    root = Path(config["experiment_root"]).expanduser().resolve()
    registry = Registry(root)
    hub_value = config.get("prompt_hub")
    if not isinstance(hub_value, str) or not hub_value.strip():
        raise ValueError("prompt_hub is required")
    hub_path = _resolve(config, hub_value).resolve()
    hub = _load_prompt_hub(hub_path)
    prompt_root_value = config.get("prompt_files_root")
    if not isinstance(prompt_root_value, str) or not prompt_root_value.strip():
        raise ValueError("prompt_files_root is required")
    prompt_root = _resolve(config, prompt_root_value).resolve()
    example_key = _example_key(config["language"])
    example_value = _required_config_string(config, example_key)
    example_source_path = _resolve(config, example_value).resolve()
    example_source = example_source_path.read_text()
    manifests: dict[tuple[str, str, str], WorkloadManifest] = {}
    for run in config["runs"]:
        workload_config = _workload_config_for_run(config, run)
        selector = tuple(
            _required_config_string(workload_config, key)
            for key in _WORKLOAD_SELECTOR_KEYS
        )
        manifest = manifests.get(selector)
        if manifest is None:
            manifest = _workload_manifest(workload_config)
            manifests[selector] = manifest
        prompt = _prompt_for_agent(
            agent,
            _agent_prompt(
                target_speedup=manifest.data.get("target_speedup"),
                iterative=_iterative_prompt(config),
                evaluation_via_mcp=(codex_use_mcp if agent in _CLI_AGENTS else disable_web),
                task_view=task_view,
                language=config["language"],
                cutedsl_version=cutedsl_source["version"] if cutedsl_source else None,
            ),
            add_goal_command=add_goal_command,
            disable_web=disable_web,
            evaluation_via_mcp=codex_use_mcp,
            agy_sandbox_shell=config.get("agy_sandbox_shell", False),
        )
        if kernel_policy:
            prompt += (
                "\nDo not use Triton autotuning, benchmarking or timing in the submission. "
                "Use explicit launch parameters or deterministic tensor metadata heuristics.\n"
            )
        extra_user_prompt_tag = run.get("extra_user_prompt_tag")
        extra_user_prompt_sources: list[tuple[str, Path]] = []
        if extra_user_prompt_tag is not None:
            if (
                not isinstance(extra_user_prompt_tag, str)
                or not extra_user_prompt_tag.strip()
            ):
                raise ValueError("extra_user_prompt_tag must be a non-empty string")
            extra_user_prompt_tag = extra_user_prompt_tag.strip()
            extra_user_prompt_sources = _prompt_context_sources(
                extra_user_prompt_tag, hub, prompt_root
            )
            extra_user_prompt = "\n\n".join(
                source.read_text().rstrip()
                for _, source in extra_user_prompt_sources
            )
            if extra_user_prompt:
                prompt = f"{prompt.rstrip()}\n\n{extra_user_prompt}\n"
        run_id = run["run_id"]
        prompt_tag = run["prompt_tag"]
        context_sources = _prompt_context_sources(prompt_tag, hub, prompt_root)
        if registry.run_path(run_id).exists():
            existing = registry.get_run(run_id)
            if existing.get("token_budget_accounting", "default") != accounting:
                raise ValueError(f"existing run {run_id} has a different token_budget_accounting")
            if existing.get("task_view", "full") != task_view:
                raise ValueError(f"existing run {run_id} has a different task_view; use a new experiment_root")
            if existing.get("feedback_style", "default") != feedback_style:
                raise ValueError(f"existing run {run_id} has a different feedback_style")
            if agent in PERSISTENT_AGENTS:
                # A reacquired lease changes only the service endpoint. Preserve
                # the original manifest/digest while validating every payload.
                saved_source = existing["manifest"].get("profile_source")
                if isinstance(saved_source, dict) and "base_url" in saved_source:
                    resumed = dict(manifest.data)
                    resumed["profile_source"] = {
                        **resumed["profile_source"], "base_url": saved_source["base_url"]
                    }
                    manifest = WorkloadManifest.parse(resumed)
            if existing["manifest_digest"] != manifest.digest:
                raise ValueError(f"existing run {run_id} has a different workload")
            _validate_agent_task(registry, run_id, manifest, task_view)
            if existing.get("agent_prompt_sha256") != _sha256_text(prompt):
                raise ValueError(f"existing run {run_id} has a different agent prompt")
            if existing.get("harness") != harness:
                raise ValueError(f"existing run {run_id} has a different coding agent")
            if existing.get("model") != config["model"]:
                raise ValueError(f"existing run {run_id} has a different model")
            existing_provenance = existing.get("artifact_provenance") or {}
            if not _matches_kernel_policy(existing_provenance.get("kernel_policy"), kernel_policy):
                raise ValueError(f"existing run {run_id} has a different kernel_policy")
            if existing_provenance.get("cutedsl_source") != cutedsl_source:
                raise ValueError(f"existing run {run_id} has different CuTeDSL source")
            expected_context_files = [
                {
                    "path": relative,
                    "sha256": _sha256_text(source.read_text()),
                }
                for relative, source in context_sources
            ]
            if existing_provenance.get("prompt_context_files") != expected_context_files:
                raise ValueError(f"existing run {run_id} has different prompt-tag files")
            if extra_user_prompt_tag is not None:
                expected_extra_user_prompt_files = [
                    {
                        "path": relative,
                        "sha256": _sha256_text(source.read_text()),
                    }
                    for relative, source in extra_user_prompt_sources
                ]
                if (
                    existing_provenance.get("extra_user_prompt_tag")
                    != extra_user_prompt_tag
                    or existing_provenance.get("extra_user_prompt_files")
                    != expected_extra_user_prompt_files
                ):
                    raise ValueError(
                        f"existing run {run_id} has different extra user-prompt files"
                    )
            if existing_provenance.get(f"{example_key}_sha256") != _sha256_text(
                example_source
            ):
                example_label = _language_label(config["language"])
                raise ValueError(f"existing run {run_id} has a different {example_label} example")
            token_path = registry.root / "secrets" / f"{run_id}.token"
            env_path = registry.root / "secrets" / f"{run_id}.env"
            if token_path.exists() and not env_path.exists():
                env_path.write_text(
                    f"PTXBENCH_RUN_TOKEN={token_path.read_text().strip()}\n"
                )
                env_path.chmod(0o600)
            continue
        workspace = registry.root / "workspaces" / run_id
        workspace.mkdir(parents=True, exist_ok=True)
        context_provenance = _materialize_prompt_context(
            workspace, context_sources, example_source_path, language=config["language"]
        )
        if kernel_policy:
            context_provenance["kernel_policy"] = kernel_policy
        if cutedsl_source is not None:
            (workspace / "cutedsl").mkdir(exist_ok=True)
            context_provenance["cutedsl_source"] = cutedsl_source
        context_provenance.update(
            {
                "prompt_hub_sha256": _sha256_text(hub_path.read_text()),
                "prompt_hub_source": str(hub_path),
                "prompt_context_files": [
                    {
                        "path": relative,
                        "sha256": _sha256_text(source.read_text()),
                    }
                    for relative, source in context_sources
                ],
            }
        )
        if extra_user_prompt_tag is not None:
            context_provenance.update(
                {
                    "extra_user_prompt_tag": extra_user_prompt_tag,
                    "extra_user_prompt_files": [
                        {
                            "path": relative,
                            "sha256": _sha256_text(source.read_text()),
                        }
                        for relative, source in extra_user_prompt_sources
                    ],
                }
            )
        atomic_write_json(registry.manifest_path(run_id), manifest.data)
        registry.manifest_path(run_id).chmod(0o444)
        if task_view == "multiturn":
            atomic_write_json(registry.task_path(run_id), agent_task_payload(manifest, task_view))
            registry.task_path(run_id).chmod(0o444)
        registry.prompt_path(run_id).write_text(prompt)
        agent_home = _agent_home(registry, run_id, agent)
        agent_home.mkdir(parents=True, exist_ok=True)
        if agent == "agy":
            settings = agent_home / ".gemini" / "antigravity-cli" / "settings.json"
            settings.parent.mkdir(parents=True, exist_ok=True)
            settings_payload: dict[str, Any] = {"modelProvider": "gemini"}
            if disable_web:
                sandbox_shell = config.get("agy_sandbox_shell", False)
                if sandbox_shell:
                    settings_payload.update(agentMode="accept-edits", toolPermission="proceed-in-sandbox")
                settings_payload.update(
                    {
                        "enableTerminalSandbox": sandbox_shell,
                        "internetPolicy": "deny",
                        "permissions": {
                            "allow": [
                                "read_file(/workspace)",
                                "read_file(/opt)",
                                "write_file(/workspace)",
                                "mcp(ptxbench-eval/evaluate_kernel)",
                            ],
                            "deny": [
                                # In AGY 1.6, unsandboxed(*) also denies sandboxed commands.
                                *(["download_url(*)"] if sandbox_shell else ["command(*)", "unsandboxed(*)"]),
                                "read_url(*)",
                                "execute_url(*)",
                            ],
                        },
                    }
                )
            atomic_write_json(settings, settings_payload)
            if disable_web:
                customization_root = agent_home / ".gemini" / "config"
                atomic_write_json(
                    customization_root / "mcp_config.json",
                    {
                        "mcpServers": {
                            "ptxbench-eval": {
                                "command": "/usr/local/bin/ptxbench-eval-mcp",
                                "args": [],
                                "cwd": "/workspace",
                                # Exceed the adapter's 930-second timeout so AGY
                                # receives its result instead of abandoning a
                                # gateway action that is still running.
                                "timeoutSeconds": _AGY_PTXBENCH_MCP_TIMEOUT_SECONDS,
                            }
                        }
                    },
                )
                agent_definition = (
                    customization_root
                    / "agents"
                    / _AGY_NO_WEB_AGENT
                    / "agent.md"
                )
                agent_definition.parent.mkdir(parents=True, exist_ok=True)
                definition = _agy_no_web_agent_definition(sandbox_shell=sandbox_shell)
                if _iterative_prompt(config):
                    definition = definition.replace("complete feedback", "a response")
                if config["language"] in {"cutedsl", "triton"}:
                    definition = definition.replace("kernel.cu", "kernel.py")
                agent_definition.write_text(definition)
        token = registry.create_run(
            run_id=run_id,
            manifest=manifest.data,
            agent_prompt=prompt,
            token_budget=int(config["token_budget"]),
            token_budget_accounting=accounting,
            max_turns=config.get("max_turns"),
            harness=harness,
            model=config["model"],
            prompt_tag=prompt_tag,
            artifact_provenance=context_provenance,
            feedback_style=feedback_style,
            task_view=task_view,
        )
        token_path = registry.root / "secrets" / f"{run_id}.token"
        token_path.write_text(token + "\n")
        token_path.chmod(0o600)
        env_path = registry.root / "secrets" / f"{run_id}.env"
        env_path.write_text(f"PTXBENCH_RUN_TOKEN={token}\n")
        env_path.chmod(0o600)
    experiment_record = registry.root / "experiment.json"
    if not experiment_record.exists():
        atomic_write_json(
            experiment_record,
            {key: value for key, value in config.items() if key != "_config_dir"},
        )
    return registry


def _validate_agent_task(
    registry: Registry, run_id: str, manifest: WorkloadManifest, task_view: str
) -> None:
    if task_view != "multiturn":
        return
    path = registry.task_path(run_id)
    if not path.is_file():
        raise ValueError(f"prepared experiment is missing agent task for {run_id}")
    if json_digest(read_json(path)) != json_digest(agent_task_payload(manifest, task_view)):
        raise ValueError(f"prepared experiment agent task changed for {run_id}")


def _registry_for_launch(config: dict[str, Any]) -> Registry:
    """Reuse a prepared, config-identical experiment without re-querying it."""
    config = resolve_run_options(config)
    accounting = config.get("token_budget_accounting", "default")

    validate_language_contract(config)
    cutedsl_source = _cutedsl_source(config)
    example_key = _example_key(config["language"])
    example_sha256 = None
    if config["language"] in {"cutedsl", "triton"}:
        example_path = _resolve(config, _required_config_string(config, example_key))
        example_sha256 = _sha256_text(example_path.read_text())
    feedback_style = feedback_style_from_config(config)
    task_view = task_view_from_config(config)
    root = Path(config["experiment_root"]).expanduser().resolve()
    experiment_record = root / "experiment.json"
    if not experiment_record.exists():
        return prepare(config)

    recorded = read_json(experiment_record)
    expected = {key: value for key, value in config.items() if key != "_config_dir"}
    if config.get("agent") in PERSISTENT_AGENTS:
        from .codex_persistent_runner import config_identity
        recorded, expected = config_identity(recorded), config_identity(expected)
    if recorded != expected:
        raise ValueError(
            f"prepared experiment config differs from the launch config: {root}"
        )
    registry = Registry(root)
    agent = _agent_kind(config)
    codex_use_mcp = _codex_use_mcp(config)
    for run in config["runs"]:
        run_id = run["run_id"]
        if not registry.run_path(run_id).is_file():
            raise ValueError(f"prepared experiment is missing run {run_id}: {root}")
        if not registry.manifest_path(run_id).is_file():
            raise ValueError(
                f"prepared experiment is missing manifest for {run_id}: {root}"
            )
        if not registry.prompt_path(run_id).is_file():
            raise ValueError(
                f"prepared experiment is missing prompt for {run_id}: {root}"
            )
        snapshot = WorkloadManifest.parse(read_json(registry.manifest_path(run_id)))
        run_record = registry.get_run(run_id)
        saved_policy = (run_record.get("artifact_provenance") or {}).get("kernel_policy")
        if not _matches_kernel_policy(saved_policy, _kernel_policy(config)):
            raise ValueError(f"prepared run {run_id} has a different kernel_policy")
        if run_record.get("token_budget_accounting", "default") != accounting:
            raise ValueError(f"prepared run {run_id} has a different token_budget_accounting")
        if (run_record.get("artifact_provenance") or {}).get("cutedsl_source") != cutedsl_source:
            raise ValueError(f"prepared run {run_id} has different CuTeDSL source")
        if config["language"] in {"cutedsl", "triton"} and (
            (run_record.get("artifact_provenance") or {}).get(f"{example_key}_sha256") != example_sha256
        ):
            raise ValueError(f"prepared run {run_id} has a different {_language_label(config['language'])} example")
        if run_record.get("task_view", "full") != task_view:
            raise ValueError(f"prepared run {run_id} has a different task_view")
        if run_record.get("feedback_style", "default") != feedback_style:
            raise ValueError(f"prepared run {run_id} has a different feedback_style")
        if snapshot.digest != run_record.get("manifest_digest"):
            raise ValueError(
                f"prepared experiment manifest digest changed for {run_id}: {root}"
            )
        _validate_agent_task(registry, run_id, snapshot, task_view)
        prompt = registry.prompt_path(run_id).read_text()
        if _sha256_text(prompt) != run_record.get("agent_prompt_sha256"):
            raise ValueError(
                f"prepared experiment agent prompt changed for {run_id}: {root}"
            )
        if agent in _CLI_AGENTS:
            expected_instruction = (
                "`ptxbench-eval` MCP server's `evaluate_kernel` tool"
                if codex_use_mcp
                else f"`ptxbench-eval /workspace/{'kernel.py' if snapshot.data['language'] in {'cutedsl', 'triton'} else 'kernel.cu'} /opt/ptxbench/workload.json`"
            )
            if expected_instruction not in prompt:
                mode = "MCP" if codex_use_mcp else "native command-line"
                raise ValueError(
                    f"prepared experiment prompt for {run_id} does not use the "
                    f"configured {_agent_harness(agent)} {mode} evaluator; use a new experiment_root"
                )
    return registry


def _reported_usage(event: dict[str, Any], usage: dict[str, Any]) -> dict[str, int]:
    result = normalized_usage(usage)
    # Codex and the Claude runner already report cached input inside input.
    if event.get("source") not in {"codex_app_server", "claude_code"}:
        # AGY reports uncached input and cache reads as disjoint counts. Expose
        # the conventional provider semantics instead: cached input is a
        # subset of input, and total is all processed input plus output.
        result["input_tokens"] += result["cache_read_tokens"]
        result["total_tokens"] = result["input_tokens"] + result["output_tokens"]
    return result


def _usage_from_event(
    event: dict[str, Any], step_usage: dict[int, dict[str, int]]
) -> dict[str, int] | None:
    if event.get("event") == "step_update":
        step = event.get("step_update") or {}
        usage = step.get("usage")
        index = step.get("step_index")
        if isinstance(usage, dict) and isinstance(index, int):
            step_usage[index] = _reported_usage(event, usage)
            totals = {key: 0 for key in normalized_usage({})}
            for item in step_usage.values():
                for key in totals:
                    totals[key] += item[key]
            return totals
    if event.get("event") == "result":
        usage = (event.get("result") or {}).get("usage")
        if isinstance(usage, dict):
            return _reported_usage(event, usage)
    return None


def _agy_denied_actions(event: dict[str, Any] | None) -> list[Any]:
    if not isinstance(event, dict) or event.get("event") != "result":
        return []
    result = event.get("result")
    if not isinstance(result, dict):
        return []
    denied_actions = result.get("denied_actions")
    return list(denied_actions) if isinstance(denied_actions, list) else []


def _agy_permission_denial_notice(event: dict[str, Any]) -> str | None:
    if event.get("event") != "non_json_output":
        return None
    value = event.get("text")
    if not isinstance(value, str):
        return None
    lowered = value.lower()
    if "jetski: no output produced" in lowered and "permission" in lowered:
        return value
    return None


def _codex_goal_warning_notice(event: dict[str, Any]) -> str | None:
    if event.get("event") != "codex_goal_warning":
        return None
    message = event.get("message")
    if not isinstance(message, str) or not message.strip():
        message = "Codex goal setup failed; aborting the experiment"
    details: list[str] = []
    objective_characters = event.get("objective_characters")
    if isinstance(objective_characters, int) and not isinstance(
        objective_characters, bool
    ):
        details.append(f"objective_characters={objective_characters}")
    upstream_error = event.get("upstream_error")
    if isinstance(upstream_error, str) and upstream_error.strip():
        details.append(f"upstream_error={upstream_error.strip()}")
    return f"{message}: {'; '.join(details)}" if details else message


def _codex_capacity_error(event: dict[str, Any]) -> dict[str, Any] | None:
    if event.get("event") != "codex_app_server":
        return None
    payload = event.get("payload")
    if not isinstance(payload, dict) or payload.get("method") != "error":
        return None
    params = payload.get("params")
    if not isinstance(params, dict) or params.get("willRetry") is not False:
        return None
    error = params.get("error")
    if isinstance(error, dict) and error.get("codexErrorInfo") == "serverOverloaded":
        return error
    return None


class _ModelCapacityError(RuntimeError):
    def __init__(self, run_id: str, error: dict[str, Any], source_event: int):
        super().__init__(
            f"Model at capacity for {run_id}; aborting the experiment: "
            f"{error.get('message', 'serverOverloaded')}"
        )
        self.run_id = run_id
        self.failure = {
            "kind": "model_capacity",
            "source_run_id": run_id,
            "observed_at": utc_now(),
            "source_event": source_event,
            "error": error,
        }


class _LaunchCancellation:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.error: BaseException | None = None
        self.canary_run_id: str | None = None
        self.resume_ready = threading.Event()
        self.resume_ready.set()

    def cancel(self, error: BaseException) -> None:
        with self.lock:
            if self.error is None:
                self.error = error

    def raise_if_cancelled(self) -> None:
        with self.lock:
            if self.error is not None:
                raise self.error


def _agy_completion_validation(
    registry: Registry,
    run_id: str,
    *,
    result_event: dict[str, Any] | None,
    permission_denial_notice: str | None,
) -> dict[str, Any]:
    canonical_turns = registry.canonical_turn_count(run_id)
    result = result_event.get("result") if isinstance(result_event, dict) else None
    result = result if isinstance(result, dict) else {}
    denied_actions = _agy_denied_actions(result_event)
    base = {
        "canonical_turns": canonical_turns,
        "result_status": result.get("status"),
    }
    if permission_denial_notice is not None:
        return {
            **base,
            "valid": False,
            "reason": "headless_permission_denied",
            "notice": permission_denial_notice,
        }
    if denied_actions:
        return {
            **base,
            "valid": False,
            "reason": "headless_permission_denied",
            "denied_actions": denied_actions,
        }
    if not result:
        return {**base, "valid": False, "reason": "missing_agent_result"}
    if result.get("status") != "SUCCESS":
        return {**base, "valid": False, "reason": "non_success_agent_result"}

    trajectory = read_json(registry.trajectory_path(run_id), {})
    latest_evaluation: dict[str, Any] | None = None
    for message in reversed(trajectory.get("messages", [])):
        extra = message.get("extra") or {}
        if message.get("role") == "user" and extra.get("raw_output") is not None:
            latest_evaluation = extra
            break
    if latest_evaluation is None:
        response = result.get("response")
        reason = (
            "empty_agent_response"
            if not isinstance(response, str) or not response.strip()
            else "missing_evaluator_result"
        )
        return {**base, "valid": False, "reason": reason}

    all_passed = latest_evaluation.get("all_passed") is True
    min_speedup = latest_evaluation.get("min_speedup")
    record = registry.get_run(run_id)
    prior = record.get("agy_continuations", [])
    if prior and canonical_turns <= prior[-1]["after_turn"]:
        return {**base, "valid": False, "reason": "no_new_submission"}
    if record.get("feedback_style") == "blind":
        # A blind agent cannot infer correctness or speedup from the receipt.
        return {**base, "valid": True, "reason": "blind_submission"}
    target_speedup = (record.get("manifest") or {}).get("target_speedup")
    evaluation = {
        **base,
        "all_passed": all_passed,
        "min_speedup": min_speedup,
        "target_speedup": target_speedup,
    }
    if not all_passed:
        return {
            **evaluation,
            "valid": False,
            "reason": "latest_evaluator_result_incorrect",
        }
    if target_speedup is not None:
        try:
            target = float(target_speedup)
        except (TypeError, ValueError):
            return {
                **evaluation,
                "valid": False,
                "reason": "invalid_target_speedup",
            }
        if (
            isinstance(min_speedup, bool)
            or not isinstance(min_speedup, (int, float))
            or min_speedup < target
        ):
            return {
                **evaluation,
                "valid": False,
                "reason": "target_speedup_not_met",
            }
    return {**evaluation, "valid": True, "reason": "goal_met"}


def _container_name(run_id: str) -> str:
    return f"ptxbench-{run_id}".replace("_", "-")


def _agent_container_security_args(
    agent: str, *, disable_web: bool = False, agy_sandbox_shell: bool = False
) -> list[str]:
    nested_agy = agent == "agy" and disable_web and agy_sandbox_shell
    if agent not in _CLI_AGENTS and not nested_agy:
        return []
    args = [
        "--security-opt",
        "seccomp=unconfined",
        "--security-opt",
        "apparmor=unconfined",
    ]
    if agent == "claude-persistent" or nested_agy:
        # Both sandboxes mount a fresh /proc, which Docker's
        # masked system paths would otherwise forbid.
        args += ["--security-opt", "systempaths=unconfined"]
    return args


def _agent_container_tmpfs_args(agent: str) -> list[str]:
    if agent not in _CODEX_AGENTS:
        return []
    return [
        "--tmpfs",
        "/var/ptxbench-codex-home:rw,exec,nosuid,size=64m",
    ]


_FORBIDDEN_WEB_TOOLS = {
    "open_browser_url",
    "read_url_content",
    "search_web",
}


def _forbidden_web_tool(event: dict[str, Any]) -> str | None:
    if event.get("event") == "step_update":
        step = event.get("step_update")
        if isinstance(step, dict) and step.get("state") == "ACTIVE":
            tool_name = step.get("tool_name")
            if isinstance(tool_name, str) and (
                tool_name in _FORBIDDEN_WEB_TOOLS
                or "browser" in tool_name
            ):
                return tool_name
    if event.get("event") == "codex_app_server":
        payload = event.get("payload")
        if isinstance(payload, dict) and payload.get("method") == "item/started":
            params = payload.get("params")
            item = params.get("item") if isinstance(params, dict) else None
            if isinstance(item, dict) and item.get("type") == "webSearch":
                return "webSearch"
    if event.get("event") == "claude_stream":
        payload = event.get("payload")
        message = payload.get("message") if isinstance(payload, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if payload.get("type") == "assistant" and isinstance(content, list):
            for block in content:
                if (isinstance(block, dict) and block.get("type") == "tool_use"
                        and block.get("name") in {"WebFetch", "WebSearch"}):
                    return block["name"]
    return None


def _start_eval_exchange(
    config: dict[str, Any], registry: Registry, run_id: str, workspace: Path
) -> tuple[threading.Event, threading.Thread]:
    exchange_dir = workspace / ".ptxbench-eval-exchange"
    token_path = registry.root / "secrets" / f"{run_id}.token"
    token = token_path.read_text().strip()
    if not token:
        raise ValueError(f"empty evaluator token for {run_id}")
    broker = EvalExchangeBroker(
        exchange_dir,
        gateway_url=config["gateway_url"],
        run_id=run_id,
        run_token=token,
    )
    stop = threading.Event()
    thread = threading.Thread(
        target=broker.serve,
        args=(stop,),
        name=f"ptxbench-eval-exchange-{run_id}",
        daemon=True,
    )
    thread.start()
    return stop, thread


def _uses_eval_exchange(config: dict[str, Any]) -> bool:
    return _disable_web(config) or (
        _agent_kind(config) in {"codex", "codex-persistent"} and _codex_use_mcp(config)
    )


def _evaluator_container_args(
    config: dict[str, Any], run_id: str, secret_env: Path
) -> list[str]:
    if _uses_eval_exchange(config):
        return [
            *(["-e", f"PTXBENCH_KERNEL_LANGUAGE={config['language']}"]
              if config.get("language") in {"cutedsl", "triton"} else []),
            "-e",
            f"PTXBENCH_RUN_ID={run_id}",
            "-e",
            "PTXBENCH_EVAL_EXCHANGE_DIR=/workspace/.ptxbench-eval-exchange",
        ]
    return [
        "-e",
        f"PTXBENCH_GATEWAY_URL={config['gateway_url']}",
        "-e",
        f"PTXBENCH_RUN_ID={run_id}",
        "--env-file",
        str(secret_env),
    ]


def _stop_agent_containers(runs: list[dict[str, Any]]) -> None:
    names = [_container_name(run["run_id"]) for run in runs]
    if not names:
        return
    subprocess.run(
        ["docker", "stop", "-t", "10", *names],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _finish_token_watcher(
    watcher: subprocess.Popen, *, launch_error: BaseException | None, timeout: float
) -> None:
    if launch_error is None:
        # All agent workers have exited. Give the gateway time to finish
        # admitted evaluations, but never hold the GPU lease indefinitely.
        try:
            watcher.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            pass
    watcher.terminate()
    try:
        watcher.wait(timeout=10)
    except subprocess.TimeoutExpired:
        watcher.kill()
        watcher.wait(timeout=10)
    if launch_error is None:
        raise TimeoutError(f"token watcher did not finish within {timeout}s of agent exit")


def _agy_refinement(record, validation, result_event, *, delivered):
    """Continue only a clean voluntary exit that advanced this conversation."""
    if (not record.get("max_turns") or not delivered or record.get("stop_request")
            or validation["reason"] not in ("blind_submission", "goal_met", "latest_evaluator_result_incorrect")):
        return None
    prior = record.get("agy_continuations", [])
    turns = validation["canonical_turns"]
    conversation = result_event["result"].get("conversation_id")
    if not isinstance(conversation, str) or not conversation:
        return None
    if prior and prior[-1]["conversation_id"] != conversation:
        return None
    if not (prior[-1]["after_turn"] if prior else 0) < turns < record["max_turns"]:
        return None
    return {"after_turn": turns, "conversation_id": conversation}


def _launch_one(
    config: dict[str, Any], registry: Registry, run: dict[str, Any],
    cancellation: _LaunchCancellation | None = None,
) -> int:
    while True:
        code = _launch_session(config, registry, run, cancellation)
        if code is not None:
            return code


def _launch_session(
    config: dict[str, Any], registry: Registry, run: dict[str, Any],
    cancellation: _LaunchCancellation | None = None,
) -> int | None:
    cancellation = cancellation or _LaunchCancellation()
    cancellation.raise_if_cancelled()
    run_id = run["run_id"]
    if cancellation.canary_run_id and run_id != cancellation.canary_run_id:
        while not cancellation.resume_ready.wait(0.2):
            cancellation.raise_if_cancelled()
        cancellation.raise_if_cancelled()
    initial_record = registry.get_run(run_id)
    if config.get("agent") in PERSISTENT_AGENTS:
        usage = normalized_usage(registry.usage_snapshot(run_id).get("usage"))
        turns = registry.canonical_turn_count(run_id)
        crossing = budget_crossing(initial_record, usage, turns)
        max_turns = initial_record.get("max_turns")
        if crossing:
            registry.update_run(run_id, status="budget_exhausted", budget_crossing=crossing)
            return 0
        if max_turns is not None and turns >= max_turns:
            registry.update_run(run_id, status="turn_limit_exhausted")
            return 0
    stop_request = initial_record.get("stop_request")
    if isinstance(stop_request, dict):
        reason = str(stop_request.get("reason") or "stop_requested")
        registry.update_run(
            run_id,
            status=(
                "infra_failed" if reason == "profile_recovery_failed" else "failed"
            ),
            failure={
                "kind": reason,
                "scope": "prelaunch",
                "observed_at": utc_now(),
                "request": stop_request,
            },
        )
        return 1
    if config.get("agent") == "codex-persistent":
        stale = _unsnapshotted_codex_session(registry, run_id, initial_record)
        if stale is not None:
            registry.update_run(run_id, status="infra_failed", failure=stale)
            return 1
    agent = _agent_kind(config)
    disable_web = _disable_web(config)
    agent_auth = _agent_auth(config, agent)
    workspace = registry.root / "workspaces" / run_id
    task_view = validate_task_view(initial_record.get("task_view", "full"))
    workload = (
        registry.task_path(run_id) if task_view == "multiturn"
        else registry.manifest_path(run_id)
    )
    _validate_agent_task(
        registry, run_id, WorkloadManifest.parse(initial_record["manifest"]), task_view
    )
    agent_home = _agent_home(registry, run_id, agent)
    persistent_mount = []
    if agent in PERSISTENT_AGENTS:
        state_home = agent_home / "persistent"
        state_home.mkdir(parents=True, exist_ok=True, mode=0o700)
        kind = "claude" if agent == "claude-persistent" else "codex"
        persistent_mount = ["-v", f"{state_home}:/var/ptxbench-{kind}-state",
                            "-e", f"PTXBENCH_{kind.upper()}_STATE_DIR=/var/ptxbench-{kind}-state"]
    secret_env = registry.root / "secrets" / f"{run_id}.env"
    prompt = registry.prompt_path(run_id).read_text()
    container_name = _container_name(run_id)
    credential_env = _agent_credential_env(agent)
    agent_runtime_args = ["-e", credential_env] if credential_env else ["-i"]
    evaluator_args = _evaluator_container_args(config, run_id, secret_env)
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--network",
        "host",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,size=512m",
        *_agent_container_tmpfs_args(agent),
        *persistent_mount,
        *_agent_container_security_args(
            agent, disable_web=disable_web, agy_sandbox_shell=config.get("agy_sandbox_shell", False)
        ),
        *agent_runtime_args,
        *evaluator_args,
        "-v",
        f"{workspace}:/workspace",
        *_cutedsl_mount_args(config),
        "-v",
        f"{workload}:/opt/ptxbench/workload.json:ro",
        "-v",
        f"{agent_home}:/home/agent",
        "-w",
        "/workspace",
        config["agent_image"],
    ]
    continuations = initial_record.get("agy_continuations", [])
    if continuations:
        command.extend(_agent_argv(config, BLIND_REFINEMENT_PROMPT))
        command.extend(["--conversation", continuations[-1]["conversation_id"]])
    else:
        command.extend(_agent_argv(config, prompt))
    # Preparation can overlap another worker's failure. Serialize the final
    # cancellation check, process start, and registration with batch abort.
    with cancellation.lock:
        cancellation.raise_if_cancelled()
        if agent in PERSISTENT_AGENTS and (initial_record.get("failure") or {}).get("kind") == "model_capacity":
            registry.update_run(run_id, failure=None)
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE if agent_auth is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        registry.set_process(run_id, pid=process.pid, container_name=container_name)
    exchange_stop: threading.Event | None = None
    exchange_thread: threading.Thread | None = None
    if _uses_eval_exchange(config):
        exchange_stop, exchange_thread = _start_eval_exchange(
            config, registry, run_id, workspace
        )
    if agent_auth is not None:
        assert process.stdin is not None
        process.stdin.write(agent_auth)
        process.stdin.close()
    step_usage: dict[int, dict[str, int]] = {}
    policy_violation: dict[str, Any] | None = None
    agy_result_event: dict[str, Any] | None = None
    agy_permission_denial: str | None = None
    agy_delivered = False
    sandbox_required = config.get("agy_sandbox_shell", False)
    codex_goal_warning: dict[str, Any] | None = None
    codex_goal_warning_notice: str | None = None
    capacity_error: _ModelCapacityError | None = None
    assert process.stdout is not None
    event_path = registry.harness_events_path(run_id)
    with event_path.open() if event_path.exists() else open(os.devnull) as saved_events:
        previous_lines = 0
        for previous_lines, saved in enumerate(saved_events, 1):
            if continuations:
                # AGY continues step indices across calls in the same conversation.
                _usage_from_event(json.loads(saved)["payload"], step_usage)
    for line_number, line in enumerate(process.stdout, start=previous_lines + 1):
        line = line.rstrip("\n")
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            event = {"event": "non_json_output", "text": line}
        append_jsonl(
            registry.harness_events_path(run_id),
            {
                "schema_version": 1,
                "timestamp": utc_now(),
                "run_id": run_id,
                "line_number": line_number,
                "payload": event,
            },
        )
        if isinstance(event, dict):
            if (event.get("event") in {"codex_model_available", "claude_model_available"}
                    and run_id == cancellation.canary_run_id):
                cancellation.resume_ready.set()
            if agent == "claude-persistent" and event.get("event") == "claude_capacity_checkpoint":
                error = event.get("error")
                if isinstance(error, dict):
                    capacity_error = _ModelCapacityError(run_id, error, line_number)
                    cancellation.cancel(capacity_error)
                    registry.update_run(
                        run_id, status="infra_failed", failure=capacity_error.failure,
                    )
                    print(str(capacity_error), file=sys.stderr, flush=True)
                    _stop_agent_containers([run])
                    break
            if agent in {"codex", "codex-persistent"}:
                if agent == "codex-persistent":
                    error = event.get("error") if event.get("event") == "codex_capacity_checkpoint" else None
                    if not isinstance(error, dict) or error.get("codexErrorInfo") != "serverOverloaded":
                        error = None
                else:
                    error = _codex_capacity_error(event)
                if error is not None:
                    capacity_error = _ModelCapacityError(run_id, error, line_number)
                    cancellation.cancel(capacity_error)
                    registry.update_run(
                        run_id, status="infra_failed", failure=capacity_error.failure,
                    )
                    print(str(capacity_error), file=sys.stderr, flush=True)
                    _stop_agent_containers([run])
                    break
                goal_notice = _codex_goal_warning_notice(event)
                if goal_notice is not None:
                    codex_goal_warning = event
                    codex_goal_warning_notice = goal_notice
                    print(
                        f"WARNING [{run_id}]: {goal_notice}",
                        file=sys.stderr,
                        flush=True,
                    )
            if agent == "agy":
                if sandbox_required and event.get("event") == "init":
                    mode = (event.get("init") or {}).get("permission_mode")
                    if mode != "proceed-in-sandbox":
                        registry.update_run(run_id, status="infra_failed", failure={
                            "kind": "agy_sandbox_unavailable", "permission_mode": mode,
                        })
                        _stop_agent_containers([run])
                        break
                if event.get("event") == "result":
                    agy_result_event = event
                step = event.get("step_update") or {}
                if step.get("tool_name") == "call_mcp_tool":
                    agy_delivered = step.get("state") == "DONE"
                permission_notice = _agy_permission_denial_notice(event)
                if permission_notice is not None:
                    agy_permission_denial = permission_notice
            forbidden_tool = (
                _forbidden_web_tool(event) if disable_web else None
            )
            if forbidden_tool is not None and policy_violation is None:
                policy_violation = {
                    "observed_at": utc_now(),
                    "tool": forbidden_tool,
                    "source_event": line_number,
                }
                append_jsonl(
                    registry.harness_events_path(run_id),
                    {
                        "schema_version": 1,
                        "timestamp": policy_violation["observed_at"],
                        "run_id": run_id,
                        "line_number": line_number,
                        "payload": {
                            "event": "disable_web_policy_violation",
                            "tool": forbidden_tool,
                        },
                    },
                )
                subprocess.run(
                    ["docker", "stop", "-t", "1", container_name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            usage = _usage_from_event(event, step_usage)
            if usage is not None:
                registry.update_usage(run_id, usage, source_event=line_number)
    returncode = process.wait()
    if exchange_stop is not None:
        exchange_stop.set()
    if exchange_thread is not None:
        exchange_thread.join(timeout=1)
    if agent in submission_usage.AGENTS:
        # The request checkpoint omits the submitting response (see submission_usage); record it now that the
        # rollout holds every response's usage. Never fail the run over this bookkeeping.
        try:
            recorded = submission_usage.record(registry, run_id, _agent_home(registry, run_id, agent), agent)
        except Exception as exc:  # noqa: BLE001
            recorded = {"run_id": run_id, "error": f"{type(exc).__name__}: {exc}"}
        registry.update_run(run_id, submission_usage=recorded)
        if recorded.get("unresolved") or recorded.get("error") or recorded.get("skipped"):
            print(f"WARNING [{run_id}]: submission usage incomplete: {recorded}", file=sys.stderr, flush=True)
    current = registry.get_run(run_id)
    if codex_goal_warning is not None:
        registry.update_run(
            run_id,
            status="failed",
            codex_goal_warning=codex_goal_warning,
            process={
                **current.get("process", {}),
                "returncode": returncode,
                "ended_at": utc_now(),
            },
        )
        raise RuntimeError(
            codex_goal_warning_notice
            or f"Codex goal setup failed for {run_id}; aborting the experiment"
        )
    if policy_violation is not None:
        registry.update_run(
            run_id,
            status="failed",
            disable_web_policy_violation=policy_violation,
            process={
                **current.get("process", {}),
                "returncode": returncode,
                "ended_at": utc_now(),
            },
        )
        return returncode or 1
    if current["status"] not in TERMINAL_STATES:
        usage = normalized_usage(registry.usage_snapshot(run_id).get("usage"))
        crossing = budget_crossing(
            current, usage, registry.canonical_turn_count(run_id),
            process_ended_before_watcher_stop=True,
        )
        exhausted = crossing is not None
        if agent == "agy" and not exhausted and returncode == 0:
            completion_validation = _agy_completion_validation(
                registry,
                run_id,
                result_event=agy_result_event,
                permission_denial_notice=agy_permission_denial,
            )
            followup = _agy_refinement(
                current, completion_validation, agy_result_event,
                delivered=agy_delivered and _iterative_prompt(config),
            )
            if followup:
                # Remain non-terminal while the same worker continues the session.
                registry.update_run(run_id, status="prepared", agy_continuations=[*continuations, followup])
                return None
            registry.update_run(
                run_id,
                status=(
                    "completed" if completion_validation["valid"] else "failed"
                ),
                completion_validation=completion_validation,
                budget_crossing=crossing,
                process={
                    **current.get("process", {}),
                    "returncode": returncode,
                    "ended_at": utc_now(),
                },
            )
        else:
            # Preserve the existing completion behavior for Codex and for
            # non-zero or budget-exhausted AGY processes.
            registry.update_run(
                run_id,
                status=(
                    "budget_exhausted"
                    if exhausted
                    else "completed" if returncode == 0 else "failed"
                ),
                budget_crossing=crossing,
                process={
                    **current.get("process", {}),
                    "returncode": returncode,
                    "ended_at": utc_now(),
                },
            )
    else:
        registry.update_run(
            run_id,
            process={
                **current.get("process", {}),
                "returncode": returncode,
                "ended_at": utc_now(),
            },
        )
    if capacity_error is not None:
        raise capacity_error
    return returncode


def launch(config: dict[str, Any]) -> int:
    registry = _registry_for_launch(config)
    runnable = [
        run
        for run in config["runs"]
        if registry.get_run(run["run_id"])["status"] not in TERMINAL_STATES
    ]
    if not runnable:
        return 0
    drain_timeout = CapacitySettings.from_config(config).drain_timeout_seconds
    watcher = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "ptxbench_eval.token_watcher",
            "--root",
            str(registry.root),
            "--interval",
            str(config.get("watch_interval", 0.2)),
            "--tool-start-grace",
            str(config.get("tool_start_grace", 30.0)),
            "--stream-stall-timeout",
            str(config.get("stream_stall_timeout", 600.0)),
        ]
    )
    launch_error: BaseException | None = None
    cancellation = _LaunchCancellation()
    if (config.get("agent") in PERSISTENT_AGENTS and len(runnable) > 1
            and read_json(registry.root / "capacity.json", {}).get("status") == "available"):
        cancellation.canary_run_id = runnable[0]["run_id"]
        cancellation.resume_ready.clear()
    def launch_worker(run):
        status = _launch_one(config, registry, run, cancellation)
        if run["run_id"] == cancellation.canary_run_id and not cancellation.resume_ready.is_set():
            if status == 0 or registry.get_run(run["run_id"])["status"] in {"budget_exhausted", "turn_limit_exhausted"}:
                cancellation.resume_ready.set()
            else:
                name = "Claude" if config.get("agent") == "claude-persistent" else "Codex"
                cancellation.cancel(RuntimeError(f"first resumed {name} run failed; stopping recovery"))
        return status
    capacity_cancelled: list[str] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=int(config.get("max_parallel", len(runnable)))
        ) as pool:
            futures = [
                pool.submit(launch_worker, run)
                for run in runnable
            ]
            try:
                pending = set(futures)
                while pending:
                    done, pending = concurrent.futures.wait(
                        pending,
                        timeout=0.5,
                        return_when=concurrent.futures.FIRST_EXCEPTION,
                    )
                    cancellation.raise_if_cancelled()
                    for future in done:
                        future.result()
                    if pending and watcher.poll() is not None:
                        raise RuntimeError(
                            "token watcher exited while agent containers were active: "
                            f"returncode={watcher.returncode}"
                        )
            except BaseException as exc:
                cancellation.cancel(exc)
                for future in futures:
                    future.cancel()
                if isinstance(cancellation.error, _ModelCapacityError):
                    for run in runnable:
                        run_id = run["run_id"]
                        if (
                            run_id != cancellation.error.run_id
                            and registry.get_run(run_id)["status"] not in TERMINAL_STATES
                        ):
                            capacity_cancelled.append(run_id)
                            registry.update_run(
                                run_id, status="cancelled",
                                failure=cancellation.error.failure,
                            )
                # A docker client started before cancellation may still be
                # creating its container. Keep stopping until workers exit.
                while True:
                    _stop_agent_containers(runnable)
                    unfinished = [future for future in futures if not future.done()]
                    if not unfinished:
                        break
                    concurrent.futures.wait(unfinished, timeout=0.5)
                raise
    except BaseException as exc:
        launch_error = exc
        _stop_agent_containers(runnable)
    finally:
        _finish_token_watcher(watcher, launch_error=launch_error, timeout=drain_timeout)
    if (isinstance(cancellation.error, _ModelCapacityError)
            and config.get("agent") in PERSISTENT_AGENTS):
        from .codex_persistent_runner import CAPACITY_EXIT, save_json
        resumable = [cancellation.error.run_id, *capacity_cancelled]
        paused = []
        for run_id in resumable:
            record = registry.get_run(run_id)
            if record["status"] in {"completed", "budget_exhausted", "turn_limit_exhausted"}:
                continue
            registry.update_run(run_id, status="waiting_for_capacity", failure=cancellation.error.failure)
            paused.append(run_id)
        error = cancellation.error.failure["error"]
        retry_after = error.get("retryAfterSeconds", error.get("retry_after_seconds", 0))
        if not isinstance(retry_after, (int, float)) or isinstance(retry_after, bool):
            retry_after = 0
        save_json(registry.root / "capacity.json", {
            "status": "waiting_for_capacity", "runs": paused,
            "error": error, "retry_after_seconds": max(0, retry_after),
        })
        return CAPACITY_EXIT if paused else 0
    if isinstance(cancellation.error, _ModelCapacityError):
        # Reconcile after workers and watcher exit so budget/turn accounting
        # cannot replace the capacity failure or cancellation classification.
        registry.update_run(
            cancellation.error.run_id, status="infra_failed",
            failure=cancellation.error.failure,
        )
        for run_id in capacity_cancelled:
            registry.update_run(
                run_id, status="cancelled", failure=cancellation.error.failure,
            )
    if launch_error is not None:
        raise launch_error
    if watcher.returncode != 0:
        raise RuntimeError(f"token watcher failed: returncode={watcher.returncode}")
    final_states = [registry.get_run(run["run_id"])["status"] for run in runnable]
    return 1 if any(
        state in {"failed", "infra_failed", "cancelled"} for state in final_states
    ) else 0


def print_status(root: Path) -> None:
    registry = Registry(root)
    for path in sorted((registry.root / "runs").glob("*.json")):
        record = read_json(path)
        usage = normalized_usage(registry.usage_snapshot(record["run_id"]).get("usage"))
        print(
            f"{record['run_id']}\t{record['status']}\t"
            f"{budget_tokens(record, usage)}/{record['token_budget']}\t"
            f"turns={registry.canonical_turn_count(record['run_id'])}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ptxbench-run")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "launch"):
        item = subparsers.add_parser(command)
        item.add_argument("config", type=Path)
    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    if args.command == "status":
        print_status(args.root)
        return 0
    config = _load_config(args.config)
    if args.command == "prepare":
        registry = prepare(config)
        print(registry.root)
        return 0
    return launch(config)


if __name__ == "__main__":
    raise SystemExit(main())
