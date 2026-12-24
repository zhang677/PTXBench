"""Offline checks of the benchmark sweeps, Modal replay and paper qualification rules."""
from contextlib import nullcontext
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def sass(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "ptxbench-eval/src"))
    monkeypatch.syspath_prepend(str(ROOT / "multiturn/modal"))
    import run_modal_sass
    return run_modal_sass


def report(*opcodes):
    return ('==PROF== Profiling "kernel" - 0: Application replay pass 1\n'
            '==PROF== Disconnected from process 10\nKernel Name  kernel\n'
            'Address  Source  inst_executed thread_inst_executed_true\n'
            '0x10   MOV R0, R1   1  32\n' +
            "".join(f"0x20  @!P0  {op} R1, R2  100  {n}\n" for op, n in opcodes))


@pytest.mark.parametrize("gpu,ops,c,d", [
    ("H100", [("QGMMA.64x8x32", "3,200")], True, False),
    ("H100", [("HGMMA", 0), ("UTMAPF", 8), ("STAS.128", 8)], False, False),
    ("H100", [("UBLKCP.S.G", 1)], False, True),
    ("B200", [("UCGABAR_ARV", 1)], False, True),
    ("H100", [("UCGABAR_WAIT", 1)], False, True),
    ("B200", [("UTCQMMA", 32), ("LDTM", 0)], False, False),
    ("B200", [("UTCOMMA.4X", 1), ("LDT", 1)], True, False),
    ("B200", [("UTCHMMA", 1), ("LDTM", 1), ("UTMALDG", 1)], True, True),
    ("B200", [("UTCCP", 32)], False, True),
    ("H100", [("STTM", 32)], False, False),
])
def test_paper_rule(sass, gpu, ops, c, d):
    result = sass.classify(report(*ops), gpu)
    assert (result["C"], result["D"], result["Inst"]) == (c, d, c or d)


@pytest.mark.parametrize("gpu", ["H100", "B200"])
def test_tma_bulk_counts_only_executed_threads(sass, gpu):
    for threads in (0, 32):
        result = sass.classify(report(("UBLKCP.G.S", threads), ("UBLKRED", 32)), gpu)
        assert not result["D_tma_tensor"]
        for field in ("D_tma_bulk", "D_tma", "D", "Inst"):
            assert result[field] is (threads > 0)


@pytest.mark.parametrize("text", ["", "==ERROR==\n" + report(), report() + "[Output truncated: 10]",
                                  report(("UTMALDG", "n/a"))])
def test_invalid_evidence(sass, text):
    with pytest.raises(ValueError):
        sass.classify(text, "H100")


def experiment(sass, root, language, gpu):
    path = ROOT / f"experiments/configs/claude_opus55_{language}_{gpu.lower()}_modal.json"
    cfg = sass.load(path)
    cfg["experiment_root"] = str(root)
    run = cfg["runs"][0]
    cfg["runs"] = [run]
    cfg["modal"]["ready_timeout_seconds"] = 60
    write = sass.atomic_write_json
    write(root / "source_config.json", cfg)
    write(root / "dataset_source.json", dict(repo_id=cfg["dataset"]["repo_id"],
          requested_revision="main", resolved_revision="b" * 40,
          workloads=[[run["definition"], run["workload_uuid"]]]))
    manifest = dict(schema_version=1, definition_payload=dict(name=run["definition"], reference="ref"),
                    **{k: run[k] for k in ("task_id", "definition", "workload_uuid")},
                    **{k: cfg[k] for k in ("language", "binding", "nvcc_gencode", "target_hardware") if k in cfg})
    meta = dict(run_id=run["run_id"], manifest_digest=sass.json_digest(manifest))
    write(root / "runs" / (run["run_id"] + ".json"),
          dict(meta, manifest=manifest, status="turn_limit_exhausted"))
    messages = []
    for i, passed in enumerate([False, True, True]):
        source = "def run(): pass\n" if language == "triton" else "void run() {}\n"
        action = {"action_id": f"a{i}", "source_sha256": hashlib.sha256(source.encode()).hexdigest()}
        messages.append(dict(role="assistant", content=f"```cpp\n{source}\n```", extra=dict(ptxbench=action)))
        messages.append(dict(role="user", extra=dict(
            all_passed=passed, min_speedup=i / 2, ptxbench=action,
            traces=[dict(evaluation=dict(status="PASSED" if passed else "FAILED"))])))
    write(root / "trajectories" / (run["run_id"] + ".json"), dict(meta, messages=messages))
    return root / "source_config.json"


@pytest.mark.parametrize("language,gpu", [("cuda", "H100"), ("triton", "B200")])
def test_replay_resume_and_release(sass, tmp_path, monkeypatch, language, gpu):
    import modal_profile_runtime as runtime
    import run_modal_coding_agent as launcher

    path = experiment(sass, tmp_path, language, gpu)
    out = tmp_path / "runtime_sass"
    sass.run(path, dry_run=True)
    assert not out.exists()
    original = sass.load(tmp_path / "dataset_source.json")
    modal = Mock()
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setattr(runtime, "ptxbench_revision", lambda: "a" * 40)
    monkeypatch.setattr(runtime, "modal_dockerfile", lambda: "FROM test")
    monkeypatch.setattr(runtime, "modal_base_image", lambda *args: Mock())
    monkeypatch.setattr(launcher, "wait_ready", lambda *args: None)
    modal.enable_output.return_value = nullcontext()
    sandbox = modal.Sandbox.create.return_value
    sandbox.stdout = sandbox.stderr = ()
    sandbox.tunnels.return_value = {10000: SimpleNamespace(url="https://example.test")}
    sandbox.object_id = "sb-test"

    def remote_cat(command, filename, *args, timeout):
        result = Mock(returncode=0)
        if command == "bash":
            assert "--clock-control none" in args[0] and sass.PROFILER_PATH in args[0]
            result.stdout.read.return_value = report()
            result.stderr.read.return_value = ""
            return result
        info = (dict(gpu=gpu, ptxbench_revision="a" * 40) if "runtime" in filename else
                dict(source=dict(original, requested_revision="b" * 40)))
        result.stdout.read.return_value = json.dumps(info)
        return result

    sandbox.exec.side_effect = remote_cat
    sandbox.poll.side_effect = [None] * sass.ATTEMPTS + [0, None, 0]
    reports = iter(["==ERROR=="] * sass.ATTEMPTS + [report(("UBLKCP.S.G", 32))])

    def submit(self, endpoint, request, **kwargs):
        assert endpoint == "profile" and request["page"] == "source"
        assert request["ncu_path"] == sass.PROFILER_PATH
        assert request["metrics"] == ["inst_executed", "thread_inst_executed_true"]
        assert request["solution"]["spec"]["language"] == language
        assert request["solution"]["sources"][0]["content"].endswith("\n")
        assert request["workload_uuids"] == [original["workloads"][0][1]]
        return dict(task_id="task", status="completed", kind="profile",
                    definition=original["workloads"][0][0],
                    logs=[dict(workload=dict(uuid=original["workloads"][0][1]), log=next(reports))])

    monkeypatch.setattr(sass.FibServeClient, "submit_and_poll", submit)
    sass.run(path)  # Every attempt fails: the turns stay unknown and the sweep finishes.
    sandbox.terminate.assert_called_once_with(wait=True)
    assert sass.load(out / "summary.json")["unknown"] == 2
    sass.run(path)  # The saved task is judged again offline, without a GPU.
    assert modal.Sandbox.create.call_count == 1 and sass.load(out / "summary.json")["unknown"] == 2
    task = next(out.glob("profiles/*/task.json"))
    task.rename(task.with_name("task.retired.json"))  # Moving the saved task aside retries it.
    sass.run(path)
    # Existing raw NCU reports can be exported again without acquiring a GPU.
    profile = next(out.glob("profiles/*/profile.json"))
    profile.unlink()
    sass.run(path)
    assert sass.load(profile)["instruction-qualification"]["matched_lines"] == [
        "0x20 @!P0 UBLKCP.S.G R1, R2 100 32"
    ]
    assert sandbox.terminate.call_count == modal.Sandbox.create.call_count == 2
    args, kwargs = modal.Sandbox.create.call_args
    assert kwargs["gpu"] == ("H100!" if gpu == "H100" else "B200")
    assert "a" * 40 in args[2] and "b" * 40 in args[2]
    assert sass.load(tmp_path / "dataset_source.json") == original
    summary = sass.load(out / "summary.json")
    assert summary["unique_profiles"] == 1 and summary["qualified"] == 2
    assert list(summary["best_qualified_speedup"].values()) == [1]
    with (out / "turn_runtime_sass.csv").open() as f:
        assert [row["Inst"] for row in csv.DictReader(f)] == ["", "1", "1"]
    next(out.glob("profiles/*/profile.txt")).write_text("changed")
    with pytest.raises(ValueError, match="cached evidence mismatch"):
        sass.run(path)


def test_unhealthy_service_is_not_saved_as_the_outcome(sass, tmp_path):
    client = Mock()
    client.submit_and_poll.return_value = dict(status="failed", kind="profile", task_id="t",
                                               error="GPU cleanup incomplete on GPU-0; refusing replacement worker")
    folder = tmp_path / "profiles" / "job"
    request = dict(solution=dict(definition="gemm"), workload_uuids=["w"])
    with pytest.raises(RuntimeError, match="unhealthy"):
        sass.profile_one(client, folder, request, "B200", "attempt", "nvbit")
    assert not (folder / "task.json").exists() and (folder / "failed_task.json").exists()


def test_legacy_ncu_cache_reexports_without_gpu(sass, tmp_path, monkeypatch):
    path = experiment(sass, tmp_path, "cuda", "H100")
    _, config, runs = sass.inputs(path, None, None, None)
    context, _, jobs = sass.prepare(config, runs)
    request = dict(next(iter(jobs.values())))
    request.pop("ncu_path")
    request["timeout"] = 600  # Legacy NCU pages were requested with the old limit.
    key = sass.json_digest([context, request])
    folder = tmp_path / "runtime_sass" / "profiles" / key
    raw = report(("UBLKCP.S.G", 32)).encode()
    sass.atomic_write_json(folder / "request.json", request)
    sass.atomic_write_json(folder / "result.json", {
        "job_key": key, "profile_sha256": hashlib.sha256(raw).hexdigest(),
    })
    (folder / "profile.txt").write_bytes(raw)
    monkeypatch.setattr(sass, "collect", Mock(side_effect=AssertionError("unexpected rental")))
    sass.run(path)
    profile = sass.load(folder / "profile.json")
    assert profile["collector"] == "ncu"
    assert profile["instruction-qualification"]["matched_lines"] == [
        "0x20 @!P0 UBLKCP.S.G R1, R2 100 32"
    ]


def test_failed_ncu_startup(sass, tmp_path):
    sass.atomic_write_json(tmp_path / "modal.json", {"gpu": "H100"})
    sandbox = Mock()
    result = sandbox.exec.return_value
    result.stdout.read.return_value = "==ERROR== Failed to initialize the profiler: UnknownError"
    result.stderr.read.return_value = ""
    result.returncode = 9
    with pytest.raises(RuntimeError, match="UnknownError"):
        sass.check_ncu(sandbox, tmp_path)
    sandbox.exec.assert_called_once()
    assert "UnknownError" in (tmp_path / "ncu_check.log").read_text()


NVBIT = """BEGIN NVBIT RANGE
NVBIT KERNEL 0 test()
0x10 @!P0 EXIT ; 1 0
0x20 UBLKCP.S.G [UR4], [UR6], UR8 ; 0 0
0x30 EXIT ; 1 32
NVBIT END 0 3
NVBIT KERNEL 1 test()
0x10 @!P0 EXIT ; 1 0
0x20 UBLKCP.S.G [UR4], [UR6], UR8 ; 1 1
0x30 EXIT ; 1 32
NVBIT END 1 3
END NVBIT RANGE
"""


def test_library_load_failure_uses_labelled_nvbit_evidence(sass, tmp_path):
    attempt = tmp_path / "attempts" / "attempt"
    sass.atomic_write_json(attempt / "modal.json", {"gpu": "H100"})
    sandbox = Mock()
    check, build = Mock(returncode=9), Mock(returncode=0)
    check.stdout.read.return_value = "==ERROR== Failed to initialize the profiler: LibraryNotLoaded"
    check.stderr.read.return_value = build.stdout.read.return_value = build.stderr.read.return_value = ""
    sandbox.exec.side_effect = [check, build]
    sass.check_ncu(sandbox, attempt)
    setup = sandbox.exec.call_args.args[2]
    subprocess.run(["bash", "-n"], input=setup, text=True, check=True)
    assert sass.nvbit_sass.SHA256 in setup and "sha256sum --check" in setup
    assert "90a" in setup and "UBLKCP" in setup and "PTXBENCH_MEASURE" in setup
    metadata = sass.load(attempt / "profiler.json")
    collector = metadata["collector"]
    assert collector == "nvbit"
    request = dict(solution=dict(definition="gemm"), workload_uuids=["w"])
    client = Mock()
    client.submit_and_poll.return_value = dict(
        status="completed", kind="profile", definition="gemm", task_id="t",
        logs=[dict(workload=dict(uuid="w"), log=NVBIT)])
    folder = tmp_path / "profiles" / "job"
    decision = sass.profile_one(client, folder, request, "H100", "attempt", collector)
    assert decision["collector"] == "nvbit" and decision["Inst"] and decision["D_tma_bulk"]
    assert decision["predicate_true_threads"] == {"EXIT": 64, "UBLKCP": 1}
    assert decision == sass.cached_result(folder, "H100")
    block = sass.load(folder / "profile.json")["instruction-qualification"]
    assert block == dict(compute=False, data=True, profiled=True, status="completed",
                         matched_lines=["0x20 UBLKCP.S.G [UR4], [UR6], UR8 0 0",
                                        "0x20 UBLKCP.S.G [UR4], [UR6], UR8 1 1"])
    metadata.pop("format")  # previous opcode histograms do not contain instruction sites
    sass.atomic_write_json(attempt / "profiler.json", metadata)
    assert sass.cached_result(folder, "H100") is None
    with pytest.raises(ValueError):
        sass.judge(NVBIT, "H100", "ncu")


@pytest.mark.parametrize("malformed", [
    "ERROR: exit 1\n" + NVBIT,
    NVBIT.replace("0x20", "0x10"),
    NVBIT.replace("1 32", "1 33"),
    NVBIT.replace("1 32", "1 0"),
    NVBIT.replace("NVBIT END 0 3", "NVBIT END 0 2"),
    NVBIT.replace("KERNEL 1", "KERNEL 2"),
    NVBIT.replace("END NVBIT RANGE", ""),
])
def test_invalid_nvbit_evidence(sass, malformed):
    with pytest.raises(ValueError):
        sass.judge(malformed, "H100", "nvbit")


def test_site_evidence_matches_ncu_and_preserves_audit_rows(sass):
    rows = [
        "0x10 UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN UP0, UR4, UR4 0 0",
        "0x20 @P0 STAS [R2.64], R6 4096 4096",
        "0x30 @!P1 UTCHMMA.2CTA gdesc[UR10], gdesc[UR8], tmem[UR4], UPT 1 0",
        "0x40 LDTM.x16 R4, tmem[UR5+0x10] 262144 8388608",
        "0x50 UTCBAR.2CTA.MULTICAST [UR6], URZ, UR5 147456 147456",
    ]
    ncu = report() + "\n".join(rows).replace("262144", "262,144") + "\n"
    nvbit = ("BEGIN NVBIT RANGE\nNVBIT KERNEL 0 test\n" + "\n".join(rows)
             + "\n0x60 EXIT ; 1 32\nNVBIT END 0 6\nEND NVBIT RANGE\n")
    for raw, collector in [(ncu, "ncu"), (nvbit, "nvbit")]:
        decision = sass.judge(raw, "B200", collector)
        assert decision["matched_lines"] == rows
        assert not decision["C"] and not decision["D"]


@pytest.mark.parametrize("script_name,prefix", [
    ("claude_opus_55_xhigh.sh", "claude_opus55"),
    ("gpt_astra_63_xhigh.sh", "codex_gpt63_astra"),
])
def test_benchmark_sweep(tmp_path, script_name, prefix):
    fake = tmp_path / "python"
    fake.write_text('#!/bin/bash\necho "$@"\n')
    fake.chmod(0o755)
    script = ROOT / "experiments/benchmark" / script_name
    configs = [f"experiments/configs/{prefix}_{lang}_{gpu}_modal.json"
               for gpu in ("h100", "b200") for lang in ("cuda", "triton")]
    assert all((ROOT / cfg).is_file() for cfg in configs)
    for args, stages in [([], ["coding_agent", "sass"]), (["--sass-only"], ["sass"]),
                         (["--agent-only"], ["coding_agent"])]:
        lines = subprocess.check_output([script, *args], cwd=tmp_path, text=True,
                                        env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"))
        assert lines.splitlines() == [f"multiturn/modal/run_modal_{stage}.py {cfg}"
                                      for cfg in configs for stage in stages]


@pytest.mark.parametrize("filename", ["modal_config.json", "experiment.json"])
def test_nonpersistent_registry_with_bundled_data(sass, tmp_path, filename):
    path = experiment(sass, tmp_path, "cuda", "H100")
    config = sass.load(path)
    config.pop("dataset")
    config["agent"] = "codex"
    if filename == "experiment.json":
        config.pop("modal")
    spec = config["runs"][0]
    for field in ("definition", "workload_uuid", "task_id"):
        config[field] = spec.pop(field)
    path.rename(tmp_path / filename)
    sass.atomic_write_json(tmp_path / filename, config)
    (tmp_path / "dataset_source.json").unlink()
    for location in [tmp_path, tmp_path / filename]:
        root, replay, runs = sass.inputs(location)
        assert root == tmp_path and "dataset" not in replay
        assert replay["modal"]["gpu"] == "H100"
        _, rows, jobs = sass.prepare(replay, runs)
        assert len(rows) == 3 and len(jobs) == 1
        assert next(iter(jobs.values()))["workload_uuids"] == [config["workload_uuid"]]


def multiturn_output(sass, root, language="cuda", gpu="H100", *, saved=True):
    config = sass.load(ROOT / f"experiments/configs/claude_opus55_{language}_h100_modal.json")
    spec = config["runs"][0]
    task = dict(definition=spec["definition"], workload_uuid=spec["workload_uuid"], output_root=str(root))
    trace = dict(definition=task["definition"], workload={"uuid": task["workload_uuid"]},
                 evaluation=dict(status="PASSED", performance={"speedup_factor": 1.25},
                                 environment={"hardware": f"NVIDIA {gpu}"}))
    feedback = dict(all_passed=True, traces=[trace])
    label = "cpp" if language == "cuda" else "python"
    response = f"```{label}\nsource from trajectory\n```"
    messages = [dict(role="user", content="prompt"),
                dict(role="assistant", content="no source"),
                dict(role="user", extra={"event": "no_code"}),
                dict(role="assistant", content=response),
                dict(role="user", content="blind feedback", extra=feedback),
                dict(role="assistant", content="unevaluated")]
    write = sass.atomic_write_json
    write(root / "plan.json", dict(plan=[dict(exp_index=0, prompt_tag="tag", definition=task["definition"],
                                             test_path=f"tests/{language}/gemm.py")]))
    write(root / "trajectories/exp_000.json", dict(messages=messages))
    if saved:
        success = root / "success/exp_000"
        write(success / "record.json", [dict(turn=1, version=0, traces=[trace])])
        suffix = ".py" if language == "triton" else ".cu"
        (success / f"kernel_v0{suffix}").write_text("exact submitted source\n")
    return task


@pytest.mark.parametrize("language,gpu", [("cuda", "H100"), ("triton", "B200")])
def test_multiturn_config_and_state(sass, tmp_path, language, gpu, monkeypatch):
    tasks = [multiturn_output(sass, tmp_path / name, language, gpu) for name in ("a", "b")]
    state = tmp_path / "state"
    config = dict(run_name="example", language=language, tasks=tasks, modal=dict(gpu=gpu, state_dir="state"))
    sass.atomic_write_json(tmp_path / "launch.json", config)
    sass.atomic_write_json(state / "effective_config.json", config)
    for path in (state, tmp_path / "launch.json"):
        root, replay, runs = sass.inputs(path)
        assert root == state and "dataset" not in replay
        assert replay["modal"]["gpu"] == gpu
        _, rows, jobs = sass.prepare(replay, runs)
        assert len(jobs) == 1 and len(rows) == 4
        assert [r["run_id"] for r in rows if r["correct"]] == ["a/exp_000", "b/exp_000"]
        assert [r["turn"] for r in rows] == [0, 1, 0, 1]
        solution = next(iter(jobs.values()))["solution"]
        assert solution["sources"][0]["content"] == "exact submitted source\n"
        assert solution["spec"]["language"] == language
        assert solution["spec"]["target_hardware"] == (["H100"] if gpu == "H100" else ["Blackwell"])

    def collect(config, missing, results):
        assert len(missing) == 1
        results.update({key: sass.classify(report(("UBLKCP", 2)), gpu) for key in missing})

    monkeypatch.setattr(sass, "collect", collect)
    sass.run(state)
    summary = sass.load(state / "runtime_sass/summary.json")
    assert summary["best_qualified_speedup"] == {"a/exp_000": 1.25, "b/exp_000": 1.25}


def test_standalone_multiturn_and_metadata_conflict(sass, tmp_path):
    multiturn_output(sass, tmp_path, "triton", "H200", saved=False)
    path = tmp_path / "trajectories/exp_000.json"
    for target in (tmp_path, path):
        _, replay, runs = sass.inputs(target)
        assert replay["modal"]["gpu"] == "H200"
        assert runs[0].turns[1].source == "source from trajectory"
        assert runs[0].language == "triton"
    with pytest.raises(ValueError, match="matching GPU"):
        sass.inputs(tmp_path, gpu="B200")
    data = sass.load(path)
    data["messages"][4]["extra"]["traces"][0]["definition"] = "different"
    sass.atomic_write_json(path, data)
    with pytest.raises(ValueError, match="conflicting workload"):
        sass.inputs(tmp_path)


def test_multiturn_dataset_without_agent_metadata(sass, tmp_path):
    task = multiturn_output(sass, tmp_path)
    source = dict(repo_id="test/data", requested_revision="main", resolved_revision="c" * 40,
                  workloads=[[task["definition"], task["workload_uuid"]]])
    sass.atomic_write_json(tmp_path / "dataset_source.json", source)
    _, replay, _ = sass.inputs(tmp_path)
    assert replay["dataset"]["revision"] == "c" * 40
    assert replay["original_source"] == source
    with pytest.raises(ValueError, match="conflicts"):
        sass.inputs(tmp_path, dataset_repo="different/repo")


def test_direct_cli_without_pythonpath_or_credentials(sass, tmp_path):
    multiturn_output(sass, tmp_path)
    cli = ROOT / "multiturn/modal/run_modal_sass.py"
    result = subprocess.check_output(
        [sys.executable, cli, tmp_path, "--dry-run"], cwd=tmp_path,
        env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]}, text=True,
    )
    assert "H100, bundled" in result and "1 unique SASS jobs" in result
    assert not (tmp_path / "runtime_sass").exists()


@pytest.mark.parametrize("agent", ["agy", "claude-persistent", "codex", "codex-persistent"])
def test_same_agent_config_after_launcher_preparation(sass, tmp_path, monkeypatch, agent):
    """Use the original JSON, while source_config contains the launcher's resolved options."""
    import run_modal_coding_agent
    from ptxbench_eval import launcher

    root = tmp_path / "experiment"
    original = sass.load(ROOT / "experiments/configs/claude_opus55_cuda_h100_modal.json")
    original.update(agent=agent, experiment_root=str(root), runs=original["runs"][:1])
    original["prompt_tag"] = original["runs"][0].pop("prompt_tag")
    for key in ("prompt_hub", "prompt_files_root", "tvm_ffi_example"):
        original[key] = str((ROOT / "experiments/configs" / original[key]).resolve())
    path = tmp_path / "launch.json"
    sass.atomic_write_json(path, original)
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(launcher, "_agent_auth", lambda *args: None)
    saved = run_modal_coding_agent.load_config(path)
    assert saved["runs"][0]["prompt_tag"] == original["prompt_tag"]
    experiment(sass, root, "cuda", "H100")
    sass.atomic_write_json(root / "source_config.json", saved)
    monkeypatch.delenv("GEMINI_API_KEY")
    replay_root, replay, runs = sass.inputs(path)
    assert replay_root == root
    assert runs[0].prompt == original["prompt_tag"]
    assert len(sass.prepare(replay, runs)[2]) == 1
    assert sass.load(path) == original
