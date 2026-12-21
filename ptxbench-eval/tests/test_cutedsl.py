import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from ptxbench_eval.candidate_policy import AUTOTUNE_BANNED, VERIFIER_SHA256
from ptxbench_eval.python_kernel import validation_error
from ptxbench_eval.evaluator import EvaluationInfrastructureError, Evaluator
from ptxbench_eval.eval_mcp_server import _evaluate_kernel, _handle_request
from ptxbench_eval.launcher import (
    _cutedsl_mount_args, _evaluator_container_args, _registry_for_launch, prepare,
)
from ptxbench_eval.models import ContractError, WorkloadManifest, validate_language_contract
from ptxbench_eval.registry import Registry


MANIFEST = {
    "schema_version": 1,
    "task_id": "task-a",
    "definition": "gemm",
    "workload_uuid": "uuid-a",
    "language": "cuda",
    "binding": "tvm-ffi",
    "target_hardware": ["H100"],
    "nvcc_gencode": "arch=compute_90a,code=sm_90a",
    "definition_payload": {
        "name": "gemm",
        "reference": "import torch\n\ndef run(A, B):\n    return A @ B.T",
    },
}

class FakeClient:
    def __init__(self):
        self.calls = []

    def submit_and_poll(self, endpoint, payload, timeout, emit):
        self.calls.append(endpoint)
        emit("fake_call", endpoint=endpoint, request=payload)
        if endpoint == "sanitize":
            return {"status": "completed", "logs": []}
        return {
            "status": "completed",
            "traces": [
                {
                    "definition": "gemm",
                    "workload": {"uuid": "uuid-a", "axes": {"M": 8192}},
                    "evaluation": {
                        "status": "PASSED",
                        "performance": {
                            "speedup_factor": 1.25,
                            "latency_ms": 1.0,
                            "reference_latency_ms": 1.25,
                        },
                    },
                }
            ],
        }

DEFINITION_PAYLOAD = {
    "name": "gemm",
    "inputs": {"A": {"shape": ["M", 5120]}},
    "outputs": {"C": {"shape": ["M", 7168]}},
    "reference": "import torch\n\ndef run(A, B):\n    return A @ B.T",
}

WORKLOAD_PAYLOAD = {
    "uuid": "uuid-a",
    "axes": {"M": 8192},
    "inputs": {"A": "sha256:input-a"},
}

@pytest.fixture(autouse=True)
def fake_profile_service(monkeypatch):
    responses = {
        "http://profile.test/health": {
            "status": "ok",
            "backends": [{"healthy": True}],
            "queue_size": 0,
        },
        "http://profile.test/definitions/gemm": DEFINITION_PAYLOAD,
        "http://profile.test/definitions/gemm/workloads": [WORKLOAD_PAYLOAD],
    }

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    monkeypatch.setattr(
        "ptxbench_eval.launcher.requests.get",
        lambda url, timeout: FakeResponse(responses[url]),
    )

def write_inputs(tmp_path):
    manifest = {
        "schema_version": 1,
        "task_id": "task-a",
        "definition": "gemm",
        "workload_uuid": "uuid-a",
        "language": "cuda",
        "binding": "tvm-ffi",
        "target_hardware": ["H100"],
        "nvcc_gencode": "arch=compute_90a,code=sm_90a",
        "definition_payload": DEFINITION_PAYLOAD,
    }
    (tmp_path / "workload.json").write_text(json.dumps(manifest))
    (tmp_path / "example.cu").write_text("// exact ffi example\n")
    (tmp_path / "context" / "docs").mkdir(parents=True)
    (tmp_path / "context" / "headers").mkdir()
    (tmp_path / "context" / "patterns").mkdir()
    (tmp_path / "context" / "docs" / "base.md").write_text("base knowledge\n")
    (tmp_path / "context" / "headers" / "helper.h").write_text(
        "// exact helper header\n"
    )
    (tmp_path / "context" / "patterns" / "hint.md").write_text(
        "optimization hint\n"
    )
    (tmp_path / "context" / "patterns" / "extra.md").write_text(
        "extra user markdown\n"
    )
    (tmp_path / "context" / "headers" / "extra.h").write_text(
        "// extra user header\n"
    )
    (tmp_path / "hub.json").write_text(
        json.dumps(
            {
                "hopper-no-hint": ["docs/base.md", "headers/helper.h"],
                "hopper-05": ["hopper-no-hint", "patterns/hint.md"],
                "user-extra": ["patterns/extra.md", "headers/extra.h"],
            }
        )
    )
    return manifest

def config(tmp_path):
    return {
        "_config_dir": str(tmp_path),
        "experiment_root": str(tmp_path / "experiment"),
        "profile_base_url": "http://profile.test",
        "task_id": "task-a",
        "definition": "gemm",
        "workload_uuid": "uuid-a",
        "language": "cuda",
        "binding": "tvm-ffi",
        "target_hardware": ["H100"],
        "nvcc_gencode": "arch=compute_90a,code=sm_90a",
        "prompt_hub": "hub.json",
        "prompt_files_root": "context",
        "tvm_ffi_example": "example.cu",
        "gateway_url": "http://127.0.0.1:18082",
        "agent_image": "ptxbench-antigravity:dev",
        "model": "gemini-3.7-flash-medium",
        "token_budget": 200000,
        "runs": [
            {
                "run_id": "exp_000",
                "prompt_tag": "hopper-no-hint",
            },
            {
                "run_id": "exp_001",
                "prompt_tag": "hopper-05",
            },
        ],
    }

def python_manifest(language="cutedsl"):
    manifest = {k: v for k, v in MANIFEST.items() if k not in {"binding", "nvcc_gencode"}}
    manifest["language"] = language
    return manifest


def snapshot(tmp_path):
    root = tmp_path / "source"
    (root / "cutlass/cute").mkdir(parents=True)
    (root / "cutlass/cute/__init__.py").write_text("# source\n")
    return root


@pytest.mark.parametrize("language", ["cutedsl", "triton"])
def test_python_service_contract(language):
    manifest = WorkloadManifest.parse(python_manifest(language))
    solution = manifest.solution("def run(A, B, C): pass")
    assert solution["spec"] == {
        "language": "python" if language == "cutedsl" else "triton",
        "target_hardware": ["H100"], "entry_point": "kernel.py::run",
        "dependencies": ["nvidia-cutlass-dsl", "cuda-python"] if language == "cutedsl" else ["triton"],
        "destination_passing_style": True,
    }
    assert solution["sources"][0]["path"] == "kernel.py"
    with pytest.raises(ContractError, match="omit binding"):
        WorkloadManifest.parse({**python_manifest(language), "binding": "tvm-ffi"})


@pytest.mark.parametrize("language", [None, "python", [], {}])
def test_unsupported_language_rejected(language):
    with pytest.raises(ContractError, match="language must be cuda, cutedsl, or triton"):
        validate_language_contract({"language": language})


@pytest.mark.parametrize("version", [None, "4.6.2"])
def test_prepare_cutedsl_context_prompt_and_readonly_mount(tmp_path, version):
    write_inputs(tmp_path)
    root = snapshot(tmp_path)
    if version:
        (root / "cutlass/__init__.py").write_text(
            f'__version__ = "{version}"\nraise RuntimeError("must not import")\n'
        )
    settings = config(tmp_path)
    settings.update(language="cutedsl", cutedsl_source=str(root), agent="codex", disable_web=True,
                    task_view="multiturn", feedback_style="multiturn", cutedsl_example="example.py")
    example = "def run(x, scale, shift, y):\n    pass\n"
    (tmp_path / "example.py").write_text(example)
    for key in ["binding", "nvcc_gencode", "tvm_ffi_example"]:
        settings.pop(key)
    settings["runs"] = [{"run_id": "exp_000", "prompt_tag": "hopper-no-header"}]
    (tmp_path / "hub.json").write_text(json.dumps({"hopper-no-header": ["docs/base.md"]}))
    registry = prepare(settings)
    workspace = registry.root / "workspaces/exp_000"
    knowledge = (workspace / "knowledge_pack.md").read_text()
    assert knowledge.startswith("base knowledge\n")
    assert "## CuTeDSL integration example" in knowledge
    assert f"```python\n{example}```" in knowledge
    assert "TVM-FFI" not in knowledge and "```cpp" not in knowledge
    provenance = registry.get_run("exp_000")["artifact_provenance"]
    assert provenance["cutedsl_example_sha256"] == hashlib.sha256(example.encode()).hexdigest()
    assert provenance["cutedsl_example_source"] == str(tmp_path / "example.py")
    assert "tvm_ffi_example_sha256" not in provenance
    assert {p.name for p in workspace.iterdir()} == {"knowledge_pack.md", "cutedsl"}
    prompt = registry.prompt_path("exp_000").read_text()
    assert "CuTeDSL" in prompt and "read-only" in prompt
    assert provenance["cutedsl_source"]["version"] == version
    if version:
        assert version in prompt
    assert not (root / "source_manifest.json").exists()
    assert "ptxbench-eval /workspace/kernel.py /opt/ptxbench/workload.json" in prompt
    assert "kernel.cu" not in prompt and "TVM-FFI" not in prompt
    assert _cutedsl_mount_args(settings) == ["-v", f"{root}:/workspace/cutedsl:ro"]
    assert "PTXBENCH_KERNEL_LANGUAGE=cutedsl" in _evaluator_container_args(settings, "exp_000")
    prepare(settings)
    _registry_for_launch(settings)
    (tmp_path / "example.py").write_text(example + "# changed\n")
    for check in [prepare, _registry_for_launch]:
        with pytest.raises(ValueError, match="different CuTeDSL example"):
            check(settings)
    (tmp_path / "example.py").write_text(example)
    (root / "cutlass/cute/__init__.py").write_text("drift")
    (root / "source_manifest.json").write_text("ignored")
    prepare(settings)
    _registry_for_launch(settings)


@pytest.mark.parametrize("example", [None, "", "missing.py"])
@pytest.mark.parametrize("language", ["cutedsl", "triton"])
def test_prepare_requires_python_example(tmp_path, example, language):
    write_inputs(tmp_path)
    settings = config(tmp_path)
    settings.update(language=language)
    if language == "cutedsl":
        settings["cutedsl_source"] = str(snapshot(tmp_path))
    settings.pop("binding")
    if example is not None:
        settings[f"{language}_example"] = example
    if example == "missing.py":
        with pytest.raises(FileNotFoundError):
            prepare(settings)
    else:
        with pytest.raises(ValueError, match=f"{language}_example is required"):
            prepare(settings)


def test_python_preflight_never_executes_source_and_rejects_shortcuts():
    assert validation_error("raise RuntimeError('must not execute')\ndef run(A, B, C): pass") is None
    assert "Invalid Python" in validation_error("def run(:")
    assert "Invalid Python" in validation_error("return\ndef run(): pass")
    assert "run function" in validation_error("x = 1")
    assert "matrix multiplication" in validation_error("def run(A, B, C): C = A @ B")
    assert "torch.mm" in validation_error("from torch import mm as mat\ndef run(A, B, C): mat(A, B, out=C)")


@pytest.mark.parametrize("source,passes", [("def run(A, B, C): pass", True), ("def run(:", False)])
@pytest.mark.parametrize("language", ["cutedsl", "triton"])
def test_python_gateway_bypasses_nvcc_and_preserves_feedback(tmp_path, monkeypatch, source, passes, language):
    monkeypatch.setattr("ptxbench_eval.evaluator.compile_source", lambda *a, **k: pytest.fail("NVCC called for Python"))
    registry = Registry(tmp_path)
    manifest = python_manifest(language)
    token = registry.create_run(run_id="exp_000", manifest=manifest, agent_prompt="task", token_budget=100,
                                harness="codex", model="test", prompt_tag="hopper-no-header", feedback_style="multiturn")
    registry.update_usage("exp_000", {"total_tokens": 1}, source_event=1)
    client = FakeClient()
    evaluator = Evaluator(registry=registry, profile_base_url="http://unused", client=client,
                          feedback_style="multiturn", usage_wait_timeout=1)
    result = evaluator.evaluate({"run_id": "exp_000", "action_id": "test", "workload": manifest, "source": source}, token)
    assert result["all_passed"] is passes and result["traces"] is None
    assert client.calls == (["sanitize", "sanitize", "evaluate"] if passes else [])
    assert registry.canonical_turn_count("exp_000") == 1
    events = [json.loads(line) for line in registry.raw_events_path("exp_000").read_text().splitlines()]
    submissions = [e for e in events if e["event"] == "fake_call"]
    if passes:
        expected_language = "python" if language == "cutedsl" else "triton"
        assert all(e["request"]["solution"]["spec"]["language"] == expected_language for e in submissions)


@pytest.mark.parametrize("language", ["cutedsl", "triton"])
def test_agy_python_mcp_selects_kernel_py(monkeypatch, language):
    monkeypatch.setenv("PTXBENCH_KERNEL_LANGUAGE", language)
    monkeypatch.setenv("PTXBENCH_RUN_ID", "exp_000")
    monkeypatch.setenv("PTXBENCH_EVAL_EXCHANGE_DIR", "/workspace/exchange")
    observed = []
    def run(command, **kwargs):
        observed.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="passed")
    monkeypatch.setattr("ptxbench_eval.eval_mcp_server.subprocess.run", run)
    assert _evaluate_kernel()["isError"] is False
    assert observed[0][1] == "/workspace/kernel.py"
    response = _handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert "kernel.py" in response["result"]["tools"][0]["description"]


@pytest.mark.parametrize("agent", ["codex", "codex-persistent", "claude-persistent", "agy"])
def test_prepare_triton_agent_and_example_drift(tmp_path, agent):
    write_inputs(tmp_path)
    settings = config(tmp_path)
    settings.update(language="triton", agent=agent, disable_web=True,
                    task_view="multiturn", feedback_style="multiturn",
                    triton_example="example.py")
    for key in ["binding", "nvcc_gencode", "tvm_ffi_example"]:
        settings.pop(key)
    example_path = Path(__file__).resolve().parents[2] / "multiturn/prompts/examples/triton.py"
    example = example_path.read_text()
    (tmp_path / "example.py").write_text(example)
    settings["runs"] = [{"run_id": "exp_000", "prompt_tag": "triton-hopper"}]
    (tmp_path / "hub.json").write_text(json.dumps({"triton-hopper": ["docs/base.md"]}))
    registry = prepare(settings)
    workspace = registry.root / "workspaces/exp_000"
    assert {p.name for p in workspace.iterdir()} == {"knowledge_pack.md"}
    knowledge = (workspace / "knowledge_pack.md").read_text()
    assert "## Triton integration example" in knowledge
    assert f"```python\n{example.rstrip()}\n```" in knowledge
    assert "TVM-FFI" not in knowledge and "CuTeDSL" not in knowledge
    prompt = registry.prompt_path("exp_000").read_text()
    assert "Triton" in prompt and "preallocated" in prompt
    assert "kernel.cu" not in prompt and "CuTeDSL" not in prompt
    if agent == "agy":
        assert "`evaluate_kernel` tool" in prompt
    else:
        assert "evaluate_kernel" not in prompt
        assert "ptxbench-eval /workspace/kernel.py /opt/ptxbench/workload.json" in prompt
    assert _cutedsl_mount_args(settings) == []
    assert "PTXBENCH_KERNEL_LANGUAGE=triton" in _evaluator_container_args(settings, "exp_000")
    provenance = registry.get_run("exp_000")["artifact_provenance"]
    assert provenance["triton_example_sha256"] == hashlib.sha256(example.encode()).hexdigest()
    assert "cutedsl_source" not in provenance and "tvm_ffi_example_sha256" not in provenance
    if agent == "agy":
        definitions = list((registry.root / "antigravity_home").rglob("agent.md"))
        # The no-web AGY agent must use the same fixed Python evaluator path.
        assert len(definitions) == 1
        assert "/workspace/kernel.py" in definitions[0].read_text()
        assert "kernel.cu" not in definitions[0].read_text()
    prepare(settings)
    _registry_for_launch(settings)
    (tmp_path / "example.py").write_text(example + "# changed\n")
    for check in [prepare, _registry_for_launch]:
        with pytest.raises(ValueError, match="different Triton example"):
            check(settings)


def test_triton_preflight_accepts_example_and_labels_shortcuts():
    example = Path(__file__).resolve().parents[2] / "multiturn/prompts/examples/triton.py"
    assert validation_error(example.read_text(), language="Triton") is None
    feedback = validation_error("import torch\ndef run(A, B, C): torch.mm(A, B, out=C)", language="Triton")
    assert "Triton" in feedback and "torch.mm" in feedback


@pytest.mark.parametrize("agent", ["agy", "codex-persistent", "claude-persistent"])
def test_triton_kernel_policy_is_bound_to_run_independently_of_prompt(tmp_path, agent):
    write_inputs(tmp_path)
    settings = config(tmp_path)
    for key in ("binding", "nvcc_gencode", "tvm_ffi_example"):
        settings.pop(key)
    settings.update(language="triton", agent=agent, triton_example="example.py",
                    kernel_policy=AUTOTUNE_BANNED, prompt_tag="custom", disable_web=True)
    (tmp_path / "hub.json").write_text(json.dumps({"custom": ["docs/base.md"]}))
    (tmp_path / "example.py").write_text("def run(): pass")
    registry = prepare(settings)
    _registry_for_launch(settings)
    run = "exp_000"
    record = registry.get_run(run)
    policy = record["artifact_provenance"]["kernel_policy"]
    assert policy == {"id": AUTOTUNE_BANNED, "verifier_sha256": VERIFIER_SHA256}
    policy["verifier_sha256"] = "stale"
    registry.update_run(run, artifact_provenance=record["artifact_provenance"])
    prepare(settings)
    _registry_for_launch(settings)
    assert registry.get_run(run)["artifact_provenance"]["kernel_policy"] == policy
    assert "Do not use Triton autotuning" in registry.prompt_path(run).read_text()
    token = (registry.root / "secrets" / f"{run}.token").read_text().strip()
    client = FakeClient()
    evaluator = Evaluator(registry=registry, profile_base_url="http://unused", client=client)
    payload = dict(run_id=run, workload=record["manifest"], action_id="one",
                   source="import triton\n@triton.autotune(configs=[], key=[])\ndef run(): pass")
    with pytest.raises(ContractError, match="kernel_policy"):
        evaluator.evaluate(dict(payload, kernel_policy="default"), token)
    result = evaluator.evaluate(payload, token)
    assert "AUTOTUNER_API" in result["feedback"] and result["returncode"] == 1
    assert evaluator.evaluate(payload, token)["idempotent_replay"]
    assert registry.canonical_turn_count(run) == 1
    assert not client.calls
    evaluator.evaluate(dict(payload, action_id="two", source="def run(): getattr(x, 'y')"), token)
    assert not client.calls
    result = evaluator.evaluate(dict(payload, action_id="three", source="def run(): pass"), token)
    assert result["all_passed"] and client.calls == ["sanitize", "sanitize", "evaluate"]
    turns = json.loads(registry.trajectory_path(run).read_text())["messages"][3::2]
    assert [m["extra"]["verification"]["status"] for m in turns] == ["rejected", "unverifiable", "passed"]
    assert turns[0]["extra"]["event"] == "kernel_policy_rejected"
    assert turns[0]["extra"]["traces"] is None
    assert all(m["extra"]["verification"]["verifier_sha256"] == VERIFIER_SHA256 for m in turns)
    policy["id"] = "autotune-banned-v2"
    registry.update_run(run, artifact_provenance=record["artifact_provenance"])
    for check in (prepare, _registry_for_launch):
        with pytest.raises(ValueError, match="kernel_policy"):
            check(settings)
    with pytest.raises(EvaluationInfrastructureError, match="kernel_policy"):
        evaluator.evaluate(dict(payload, action_id="four"), token)
    assert registry.canonical_turn_count(run) == 3


def test_kernel_policy_is_explicit_and_triton_only(tmp_path):
    settings = config(tmp_path)
    with pytest.raises(ValueError, match="requires --language triton"):
        prepare(dict(settings, kernel_policy=AUTOTUNE_BANNED))
    with pytest.raises(ValueError, match="Unsupported kernel policy"):
        prepare(dict(settings, kernel_policy="unknown"))
    settings["runs"][0]["kernel_policy"] = AUTOTUNE_BANNED
    with pytest.raises(ValueError, match="top level"):
        prepare(settings)
    registry = Registry(tmp_path)
    manifest = python_manifest("triton")
    token = registry.create_run(run_id="run", manifest=manifest, agent_prompt="task", token_budget=100,
                                harness="codex", model="test", prompt_tag="triton-hopper-autotune-banned-v1")
    client = FakeClient()
    evaluator = Evaluator(registry=registry, profile_base_url="http://unused", client=client)
    result = evaluator.evaluate(dict(run_id="run", workload=manifest, action_id="one",
                                     source="import triton\n@triton.autotune(configs=[], key=[])\ndef run(): pass"), token)
    assert result["all_passed"] and client.calls


@pytest.mark.parametrize("default,override", [(4.0, 1.5), (4.0, 0), (0, 1.5), (None, 1.5)])
def test_per_run_target_speedup(tmp_path, default, override):
    write_inputs(tmp_path)
    settings = dict(config(tmp_path), agent="codex-persistent", add_goal_command=False,
                    task_view="multiturn", feedback_style="multiturn")
    if default is not None:
        settings["target_speedup"] = default
    settings["runs"][0]["target_speedup"] = override
    registry = prepare(settings)
    for run_id, target in (("exp_000", override), ("exp_001", default)):
        manifest = json.loads(registry.manifest_path(run_id).read_text())
        assert manifest == registry.get_run(run_id)["manifest"]
        assert manifest.get("target_speedup") == target
        prompt = registry.prompt_path(run_id).read_text()
        if target:
            assert f"min_speedup >= {target}`" in prompt
        else:
            assert "Continue iteratively improving" in prompt
            assert "min_speedup >=" not in prompt
    prepare(settings)
    _registry_for_launch(settings)


@pytest.mark.parametrize("invalid", [None, True, -1, "1.5", float("inf"), float("nan")])
def test_invalid_per_run_target_speedup(tmp_path, invalid):
    settings = config(tmp_path)
    settings["runs"][0]["target_speedup"] = invalid
    with pytest.raises(ValueError, match="exp_000 target_speedup"):
        prepare(settings)


def test_prepare_token_budget_accounting(tmp_path):
    write_inputs(tmp_path)
    settings = config(tmp_path)
    settings.update(token_budget_accounting="weighted", max_turns=9)
    registry = prepare(settings)
    for run in settings["runs"]:
        record = registry.get_run(run["run_id"])
        assert record["token_budget_accounting"] == "weighted"
        assert record["token_budget"] == settings["token_budget"]
        assert record["max_turns"] == 9
    _registry_for_launch(settings)
    registry.update_run("exp_000", token_budget_accounting="default")
    for check in (prepare, _registry_for_launch):
        with pytest.raises(ValueError, match="different token_budget_accounting"):
            check(settings)


@pytest.mark.parametrize("invalid", [None, "unknown", 1, []])
def test_prepare_rejects_invalid_budget_mode(tmp_path, invalid):
    settings = config(tmp_path)
    with pytest.raises(ValueError, match="token_budget_accounting"):
        prepare(dict(settings, token_budget_accounting=invalid))


@pytest.mark.parametrize("key,value", [
    ("token_budget", 100), ("token_budget_accounting", "weighted"), ("max_turns", 3),
])
def test_reject_per_run_budget_overrides(tmp_path, key, value):
    settings = config(tmp_path)
    settings["runs"][1][key] = value
    with pytest.raises(ValueError, match=f"{key} is experiment-wide"):
        prepare(settings)


@pytest.mark.parametrize("disable_web", [True, False])
def test_agy_cli_tools_and_prompt(tmp_path, disable_web):
    from ptxbench_eval import launcher

    write_inputs(tmp_path)
    settings = dict(config(tmp_path), agent="agy", disable_web=disable_web,
                    agy_sandbox_shell=disable_web, add_goal_command=False,
                    language="cutedsl", cutedsl_source=str(snapshot(tmp_path)),
                    cutedsl_example="example.py", task_view="multiturn",
                    feedback_style="multiturn", target_speedup=4.0)
    for key in ("binding", "nvcc_gencode", "tvm_ffi_example"):
        settings.pop(key)
    (tmp_path / "example.py").write_text("def run(): pass")
    registry = prepare(settings)
    _registry_for_launch(settings)
    prompt = registry.prompt_path("exp_000").read_text()
    assert "ptxbench-eval /workspace/kernel.py /opt/ptxbench/workload.json" in prompt
    assert "MCP" not in prompt
    for agent in ("codex-persistent", "claude-persistent"):
        other = prepare(dict(settings, agent=agent, agy_sandbox_shell=False,
                             experiment_root=str(tmp_path / agent)))
        assert other.prompt_path("exp_000").read_text() == prompt

    command = launcher._agent_argv(settings, prompt)
    name = command[command.index("--agent") + 1]
    home = registry.root / "antigravity_home/exp_000/.gemini"
    definition = home / "config/agents" / name / "agent.md"
    text = definition.read_text()
    tools = {line[4:] for line in text.splitlines() if line.startswith("  - ")}
    expected = {"read_file", "write_file", "edit_file", "run_command"}
    if not disable_web:
        expected.update(["search_web", "read_url_content"])
    assert tools == expected
    assert "inheritMcp: false" in text and "subagent: false" in text
    assert not (home / "config/mcp_config.json").exists()
    assert "--dangerously-skip-permissions" not in command
    assert ("--sandbox" in command) == disable_web
    options = json.loads((home / "antigravity-cli/settings.json").read_text())
    allow = options["permissions"]["allow"]
    assert not any(rule.startswith("mcp(") for rule in allow)
    if disable_web:
        assert command[:2] == ["ptxbench-agy-sandbox", "agy"]
        assert "commandExecutionPolicy: sandbox" in text
        assert options["enableTerminalSandbox"] is True
        assert options["toolPermission"] == "proceed-in-sandbox"
        assert options["agentMode"] == "accept-edits"
        assert options["internetPolicy"] == "deny"
        assert set(options["permissions"]["deny"]) == {"read_url(*)", "execute_url(*)", "download_url(*)"}
        assert not any(rule.startswith("command(") for rule in allow)
    definition.write_text("old agent")
    with pytest.raises(ValueError, match="AGY tool list"):
        _registry_for_launch(settings)


@pytest.mark.parametrize("changes", [{"agy_sandbox_shell": "true"}, {"agent": "codex"}, {"disable_web": False}])
def test_invalid_agy_shell_config(tmp_path, changes):
    settings = dict(config(tmp_path), agent="agy", disable_web=True, agy_sandbox_shell=True)
    settings.update(changes)
    with pytest.raises(ValueError, match="agy_sandbox_shell"):
        prepare(settings)
