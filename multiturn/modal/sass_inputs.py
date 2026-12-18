"""Read coding-agent registries and multiturn output trees without starting an agent."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

from ptxbench_eval.export_success import collect_success
from ptxbench_eval.launcher import resolve_run_options
from ptxbench_eval.models import WorkloadManifest

import profile_dataset
from modal_profile_runtime import GPU_ARCH

# Match the runner's exact extraction logic when success files are unavailable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from source_utils import extract_code_block


def load(path):
    return json.loads(path.read_text())


@dataclass
class Turn:
    index: int
    speedup: float
    source: str | None
    digest: str = ""


@dataclass
class Run:
    name: str
    prompt: str
    definition: str
    workload: str
    language: str
    turns: list[Turn]
    manifest: WorkloadManifest | None = None

    def solution(self, source, gpu):
        if self.manifest:
            return self.manifest.solution(source)
        # Match multiturn/tests/{cuda,triton} without executing saved test scripts.
        hardware = "Blackwell" if gpu == "B200" else ("Hopper" if self.language == "triton" else "H100")
        solution = WorkloadManifest(dict(definition=self.definition, language=self.language,
                                         target_hardware=[hardware])).solution(source)
        solution["spec"]["dependencies"] = []
        return solution


def evaluated_turns(trajectory):
    messages = trajectory["messages"]
    for turn, i in enumerate(i for i, m in enumerate(messages) if m["role"] == "assistant"):
        if i + 1 < len(messages) and messages[i + 1]["role"] == "user":
            yield turn, messages[i], messages[i + 1].get("extra") or {}


def speedup(feedback):
    if feedback.get("min_speedup") is not None:
        return float(feedback["min_speedup"])
    return min((t["evaluation"]["performance"]["speedup_factor"]
                for t in feedback.get("traces") or []
                if (t.get("evaluation", {}).get("performance") or {}).get("speedup_factor") is not None),
               default=0.0)


def agent_runs(root, config, gpus):
    specs = config.get("runs") or [{"run_id": p.stem} for p in sorted((root / "runs").glob("*.json"))]
    for spec in specs:
        name = spec["run_id"]
        if Path(name).name != name or not name or ".." in name:
            raise ValueError("invalid run ID")
        record = load(root / "runs" / f"{name}.json")
        trajectory = load(root / "trajectories" / f"{name}.json")
        manifest = WorkloadManifest.parse(record["manifest"])
        data = manifest.data
        selectors = {**config, **spec}
        if (any(data[k] != selectors[k] for k in ("task_id", "definition", "workload_uuid",
                                                  "language", "target_hardware") if k in selectors)
                or any(item["run_id"] != name or item["manifest_digest"] != manifest.digest
                       for item in (record, trajectory))):
            raise ValueError(f"{name}: saved workload or trajectory mismatch")
        gpus.update(data["target_hardware"])
        language = data["language"]
        passing, files = collect_success(root, name, trajectory, language)
        suffix = ".cu" if language == "cuda" else ".py"
        sources = {item["turn"]: files[f"kernel_v{item['version']}{suffix}"].decode() for item in passing}
        turns = []
        for turn, msg, feedback in evaluated_turns(trajectory):
            digest = msg["extra"]["ptxbench"].get("source_sha256", "")
            turns.append(Turn(turn, speedup(feedback), sources.get(turn), digest))
        yield Run(name, record.get("prompt_tag", spec.get("prompt_tag", "")), data["definition"],
                  data["workload_uuid"], language, turns, manifest)


def multiturn_runs(root, task, language, prefix, gpus, single=None):
    plan = root / "plan.json"
    entries = {f"exp_{p['exp_index']:03d}": p for p in load(plan)["plan"]} if plan.exists() else {}
    paths = [single] if single else sorted((root / "trajectories").glob("*.json"))
    if not paths:
        raise ValueError(f"no trajectories in {root}")
    for path in paths:
        name = path.stem
        entry = entries.get(name, {})
        trajectory = load(path)
        env = trajectory.get("info", {}).get("config", {}).get("environment", {}).get("env") or {}
        success = root / "success" / name
        records = success / "record.json"
        saved = {r["turn"]: r for r in load(records)} if records.exists() else {}
        lang = language or entry.get("language")
        if not lang:
            lang = "triton" if ("TRITON_GPU_ARCH" in env or any(success.glob("kernel_v*.py"))
                                or "triton" in str(entry.get("test_path", "")).lower()
                                or any("```python" in (msg.get("content") or "") for _, msg, feedback
                                       in evaluated_turns(trajectory) if feedback.get("all_passed"))) else "cuda"
        if lang not in {"cuda", "triton"}:
            raise ValueError(f"unsupported multiturn language: {lang}")
        definitions = {x["definition"] for x in (task, entry) if x.get("definition")}
        workloads = {x["workload_uuid"] for x in (task, entry) if x.get("workload_uuid")}
        turns = []
        for turn, msg, feedback in evaluated_turns(trajectory):
            traces = feedback.get("traces") or []
            passed = bool(traces) and all(t.get("evaluation", {}).get("status") == "PASSED" for t in traces)
            if feedback.get("all_passed") and not passed:
                raise ValueError(f"{path} turn {turn}: missing passing traces")
            source = None
            if passed and feedback.get("all_passed", True):
                for trace in traces:
                    if trace.get("definition"):
                        definitions.add(trace["definition"])
                    uuid = (trace.get("workload") or {}).get("uuid")
                    if uuid:
                        workloads.add(uuid)
                    hardware = (trace["evaluation"].get("environment") or {}).get("hardware", "")
                    gpus.update(g for g in GPU_ARCH if g in str(hardware))
                record = saved.get(turn)
                if record and record["traces"] == traces:
                    suffix = ".py" if lang == "triton" else ".cu"
                    kernel = success / f"kernel_v{int(record['version'])}{suffix}"
                    if kernel.is_file():
                        source = kernel.read_bytes().decode()
                if source is None:
                    source = extract_code_block(msg["content"], languages=["python" if lang == "triton" else "cpp"],
                                                keep_separators=False)
                if not source:
                    raise ValueError(f"{path} turn {turn}: missing passing source")
            turns.append(Turn(turn, speedup(feedback), source))
        if len(definitions) > 1 or len(workloads) > 1:
            raise ValueError(f"{path}: conflicting workload selectors")
        if any(t.source for t in turns) and (not definitions or not workloads):
            raise ValueError(f"{path}: missing definition or workload UUID")
        yield Run(prefix + name, entry.get("prompt_tag", ""), next(iter(definitions), ""),
                  next(iter(workloads), ""), lang, turns)


def resolve(base, value):
    return (base / Path(value).expanduser()).resolve()


def locate(path):
    """Resolve launcher-relative paths without requiring model credentials or prompt files."""
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        for filename in ("effective_config.json", "source_config.json", "modal_config.json", "experiment.json"):
            if (path / filename).is_file():
                path = path / filename
                break
    cfg = load(path) if path.is_file() else {}
    base = path.parent if path.is_file() else path
    if "messages" in cfg:
        root = base.parent if base.name == "trajectories" else base
        if (root / "runs" / path.name).exists():
            _, _, experiment, _ = locate(root)
            return root, base, dict(experiment, runs=[{"run_id": path.stem}]), path
        return root, base, {}, path
    if "tasks" in cfg:
        state = cfg.get("state_dir") or cfg.get("modal", {}).get("state_dir")
        if not state and "output_root_base" in cfg:
            state = Path(cfg["output_root_base"]) / (cfg["run_name"] + "-lease")
        root = resolve(base, state) if state else base
        if path.name == "effective_config.json":
            root = base
        effective = root / "effective_config.json"
        if effective.exists():
            saved = load(effective)
            if cfg.get("run_name") != saved.get("run_name"):
                raise ValueError(f"state directory belongs to a different experiment: {root}")
            cfg = saved
            base = root
    elif "experiment_root" in cfg:
        # The coding-agent launcher expands a shared prompt_tag into each run
        # before writing source_config.json. Compare the same representation.
        if "prompt_tag" in cfg:
            cfg = resolve_run_options(cfg)
        root = Path(cfg["experiment_root"]).expanduser().resolve()
        if path.name in {"source_config.json", "modal_config.json", "experiment.json"} and (base / "runs").is_dir():
            root = base
        for filename in ("source_config.json", "modal_config.json", "experiment.json"):
            if (root / filename).exists():
                saved = load(root / filename)
                if "prompt_tag" in saved:
                    saved = resolve_run_options(saved)
                if any(cfg.get(k) != saved.get(k) for k in ("runs", "language", "model") if k in cfg):
                    raise ValueError(f"config does not match the saved experiment in {root}")
                cfg = saved
                break
    else:
        root = base
    return root, base, cfg, None


def inputs(path, gpu=None, language=None, dataset_repo=None):
    """Accept a launcher config, a state directory or a standalone output root."""
    root, base, cfg, single = locate(path)
    settings = cfg.get("modal") or {}
    gpus = {g for g in (gpu, settings.get("gpu"), cfg.get("gpu")) if g}
    gpus.update(cfg.get("target_hardware", []))
    if (root / "runs").is_dir() or "experiment_root" in cfg:
        runs = list(agent_runs(root, cfg, gpus))
    else:
        runs = []
        tasks = cfg.get("tasks", [{"output_root": root}])
        if language and cfg.get("language", language) != language:
            raise ValueError("--language conflicts with the saved experiment")
        for task in tasks:
            output = resolve(base, task["output_root"])
            prefix = output.name + "/" if len(tasks) > 1 else ""
            runs.extend(multiturn_runs(output, task, language or cfg.get("language"), prefix, gpus, single))
    if not runs or len({r.name for r in runs}) != len(runs):
        raise ValueError(f"missing or duplicate run IDs under {root}")
    if len(gpus) > 1 or not gpus.issubset(GPU_ARCH):
        raise ValueError(f"expected one matching GPU, found {sorted(gpus)}")
    if not gpus and any(t.source for r in runs for t in r.turns):
        raise ValueError("missing GPU metadata, supply --gpu")
    timeout = settings.get("timeout_seconds", 86400)
    modal = dict(gpu=next(iter(gpus), "unknown"), timeout_seconds=timeout,
                 ready_timeout_seconds=settings.get("ready_timeout_seconds", min(timeout, 3600)),
                 patch_fla_fp32_state_dot=settings.get("patch_fla_fp32_state_dot", False))
    selectors = [dict(definition=r.definition, workload_uuid=r.workload) for r in runs if r.workload]
    out = root / "runtime_sass"
    if single:
        out = out / "individual" / single.name
    replay = dict(experiment_root=str(out), modal=modal, runs=selectors)
    dataset = cfg.get("dataset") or settings.get("dataset") or (cfg.get("profile_service") or {}).get("dataset")
    configure_dataset(replay, root, dataset, dataset_repo)
    return root, replay, runs


def configure_dataset(replay, root, dataset, dataset_repo):
    """Prefer recorded provenance, including the complete original workload selection."""
    provenance = root / "dataset_source.json"
    defaults = dict(mode="huggingface", cache_dir="/workspace/datasets", timeout_seconds=3600)
    selected = {(r["definition"], r["workload_uuid"]) for r in replay["runs"]}
    if provenance.exists():
        source = load(provenance)
        if not re.fullmatch("[0-9a-f]{40}", source["resolved_revision"]):
            raise ValueError("expected a full dataset commit hash")
        if dataset and dataset["repo_id"] != source["repo_id"]:
            raise ValueError("original dataset repository mismatch")
        if not selected.issubset({tuple(pair) for pair in source["workloads"]}):
            raise ValueError("original dataset does not contain the saved workloads")
        replay["runs"] = [dict(definition=d, workload_uuid=w) for d, w in source["workloads"]]
        dataset = defaults | (dataset or {}) | dict(repo_id=source["repo_id"], revision=source["resolved_revision"])
        replay["original_source"] = source
    if dataset_repo and dataset and dataset["repo_id"] != dataset_repo:
        raise ValueError("--dataset-repo conflicts with the recorded dataset")
    if not dataset and selected:
        bundled_dir = Path(__file__).resolve().parents[2] / "fib-profile/dataset/workloads"
        bundled = set()
        for file in bundled_dir.rglob("*.jsonl"):
            for line in file.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    bundled.add((row["definition"], row["workload"]["uuid"]))
        if dataset_repo or not selected.issubset(bundled):
            dataset = dict(defaults, repo_id=dataset_repo or "AccRL/accrl-training", revision="main")
    if dataset and replay["runs"]:
        replay["dataset"] = profile_dataset.dataset_settings({
            "profile_service": {"dataset": dataset, "restart_script": "/workspace/scripts/restart_profiling.sh"},
            "runs": replay["runs"],
        })
