#!/usr/bin/env python3
"""Replay passing multiturn or coding-agent submissions on Modal and judge runtime SASS."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import signal
import sys
import tempfile

# Use the evaluator from this checkout when running the script directly.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ptxbench-eval/src"))

from ptxbench_eval.fibserve import FibServeClient
from ptxbench_eval.util import atomic_write_json, file_lock, json_digest

import nvbit_sass
from run_modal_coding_agent import ModalBackend
from runtime_sass import classify, qualify
from sass_inputs import inputs, load


PROFILER_PATH = "/workspace/ptxbench-sass"
METRICS = ["inst_executed", "thread_inst_executed_true"]
ATTEMPTS = 1  # Profiling attempts per submission before its turns stay unknown.
# Seconds the service may spend profiling one submission. Healthy Modal profiles took at most 110 s.
PROFILE_TIMEOUT = 180
# Service-health errors say nothing about the submission, so they are never saved as its outcome.
TRANSIENT = ("GPU cleanup incomplete", "No healthy persistent workers", "refusing", "out of memory",
             "CUDA_ERROR_OUT_OF_MEMORY", "GPU restart unavailable")


class SubmissionFailure(ValueError):
    """The submission itself could not be profiled, e.g. it timed out under the collector."""


def check_ncu(sandbox, folder):
    """Verify source counters during service startup, before compiling submissions."""
    # Modal workers can disallow clock locking. Instruction counts don't need it.
    script = rf"""exec 2>&1
set -eu
nvidia-smi --query-gpu=name,driver_version --format=csv
ncu --version
printf '#!/bin/sh\nexec "%s" --clock-control none "$@"\n' "$(command -v ncu)" > {PROFILER_PATH}
chmod +x {PROFILER_PATH}
cd "$(mktemp -d)"
cat > smoke.cu <<'CU'
__global__ void smoke(int *out) {{ out[threadIdx.x] = threadIdx.x; }}
int main() {{
    int *out;
    if (cudaMalloc(&out, 32 * sizeof(int)) != cudaSuccess) return 1;
    smoke<<<1, 32>>>(out);
    return cudaDeviceSynchronize();
}}
CU
nvcc -arch=native smoke.cu -o smoke
{PROFILER_PATH} --replay-mode application --page source --metrics {",".join(METRICS)} ./smoke
"""
    process = sandbox.exec("bash", "-c", script, timeout=120)
    report = process.stdout.read() + process.stderr.read()
    process.wait()
    path = folder / "ncu_check.log"
    path.write_text(report)
    gpu = load(folder / "modal.json")["gpu"]
    if process.returncode and "Failed to initialize the profiler: LibraryNotLoaded" in report:
        print(f"NCU LibraryNotLoaded on {gpu}. Using NVIDIA NVBit {nvbit_sass.VERSION} for this attempt.",
              flush=True)
        nvbit_sass.install(sandbox, folder, PROFILER_PATH, gpu)
        atomic_write_json(folder / "profiler.json", {
            "collector": "nvbit", "version": nvbit_sass.VERSION,
            "sha256": nvbit_sass.SHA256, "format": nvbit_sass.FORMAT,
            "opcode_pattern": nvbit_sass.MATCHED_OPCODE,
        })
        return
    try:
        if process.returncode:
            raise ValueError(f"exit status {process.returncode}")
        classify(report, gpu)
    except ValueError as exc:
        raise RuntimeError(f"NCU source counter check failed ({exc}), see {path}\n{report[-1000:]}") from exc
    atomic_write_json(folder / "profiler.json", dict(collector="ncu"))


def judge(report, gpu, collector):
    if collector == "ncu":
        return dict(collector=collector, **classify(report, gpu))
    if collector == "nvbit":
        counts, kernels, lines = nvbit_sass.nvbit_counts(report)
        return dict(collector=collector, kernels=kernels, matched_lines=lines,
                    predicate_true_threads=dict(counts), **qualify(counts, gpu))
    raise ValueError(f"unknown SASS collector: {collector}")


def prepare(config, runs):
    gpu = config["modal"]["gpu"]
    dataset = config.get("dataset", {})
    context = dict(gpu=gpu, repo_id=dataset.get("repo_id"), dataset_revision=dataset.get("revision"),
                   patch_fla_fp32_state_dot=config["modal"].get("patch_fla_fp32_state_dot", False))
    rows, jobs = [], {}
    for run in runs:
        for turn in run.turns:
            row = dict(run_id=run.name, turn=turn.index, prompt_tag=run.prompt, gpu=gpu,
                       language=run.language, definition=run.definition, workload_uuid=run.workload,
                       correct=turn.source is not None, speedup=turn.speedup, job_key="",
                       source_sha256=turn.digest)
            rows.append(row)
            if turn.source is None:
                continue
            row["source_sha256"] = hashlib.sha256(turn.source.encode()).hexdigest()
            request = dict(solution=run.solution(turn.source, gpu), workload_uuids=[run.workload],
                           set=None, sections=None, page="source",
                           metrics=METRICS,
                           timeout=600, max_lines=None)
            # The sandbox executable and the time limit are transport details.
            # Preserve the cache key used by existing NCU source pages.
            key = json_digest([context, request])
            row["job_key"] = key
            jobs[key] = dict(request, ncu_path=PROFILER_PATH, timeout=PROFILE_TIMEOUT)
    return context, rows, jobs


def save_profile(folder, gpu, result):
    """Export the PTXBench-kernels qualification block for one passing solution."""
    profile = {
        "hardware": gpu, "collector": result["collector"],
        "instruction-qualification": {
            "profiled": True, "status": "completed", "compute": result["C"], "data": result["D"],
            "matched_lines": result["matched_lines"],
        },
    }
    path = folder / "profile.json"
    if not path.exists() or load(path) != profile:
        atomic_write_json(path, profile)


def cached_result(folder, gpu):
    saved = folder / "result.json"
    profile = folder / "profile.txt"
    if not saved.exists() or not profile.exists():
        return None
    result = load(saved)
    raw = profile.read_bytes()
    if (result["job_key"] != folder.name or
            hashlib.sha256(raw).hexdigest() != result["profile_sha256"]):
        raise ValueError(f"cached evidence mismatch in {folder}")
    collector = result.get("collector", "ncu")
    if collector == "nvbit":
        # Old histograms lost addresses and cannot reconstruct zero-hit rows.
        metadata = load(folder.parents[1] / "attempts" / result["attempt"] / "profiler.json")
        if (metadata.get("format") != nvbit_sass.FORMAT
                or metadata.get("opcode_pattern") != nvbit_sass.MATCHED_OPCODE):
            return None
    updated = {**result, **judge(raw.decode(), gpu, collector)}
    if updated != result:
        atomic_write_json(saved, updated)
    save_profile(folder, gpu, updated)
    return updated


def profile_one(client, folder, request, gpu, attempt, collector):
    atomic_write_json(folder / "request.json", request)
    task = client.submit_and_poll("profile", request, timeout=1200, emit=lambda *a, **kw: None)
    if any(text in str(task.get("error")) for text in TRANSIENT):
        atomic_write_json(folder / "failed_task.json", task)
        raise RuntimeError(f"profiling service unhealthy in {folder}: {task.get('error')}")
    # Saved so a failed submission is judged again offline on reruns instead of profiled again.
    atomic_write_json(folder / "task.json", dict(attempt=attempt, collector=collector, task=task))
    return judge_task(folder, request, task, gpu, attempt, collector)


def replay_task(folder, request, gpu):
    """Judge a saved service task offline. Move task.json aside to profile the submission again."""
    saved = load(folder / "task.json")
    try:
        return judge_task(folder, request, saved["task"], gpu, saved["attempt"], saved["collector"])
    except SubmissionFailure as exc:
        print(f"unknown {folder.name[:12]}, saved task failed: {exc}", flush=True)
        return None


def judge_task(folder, request, task, gpu, attempt, collector):
    logs = task.get("logs") or []
    if (task["status"] != "completed" or task["kind"] != "profile" or len(logs) != 1 or
            task["definition"] != request["solution"]["definition"] or
            logs[0]["workload"]["uuid"] != request["workload_uuids"][0]):
        raise SubmissionFailure(f"failed or mismatched {collector} task in {folder}: {task.get('error')}")
    report = logs[0]["log"] or ""
    raw = report.encode()
    (folder / "profile.txt").write_bytes(raw)
    try:
        decision = judge(report, gpu, collector)
    except ValueError as exc:
        raise SubmissionFailure(f"{exc}, see {folder / 'profile.txt'}") from exc
    result = dict(job_key=folder.name, task_id=task["task_id"], attempt=attempt,
                  profile_sha256=hashlib.sha256(raw).hexdigest(), **decision)
    atomic_write_json(folder / "result.json", result)
    save_profile(folder, gpu, result)
    return result


def collect(config, missing, results):
    import modal

    out = Path(config["experiment_root"])
    attempts = out / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(dir=attempts))
    gpu = config["modal"]["gpu"]
    backend = ModalBackend(config, modal)
    try:
        effective = backend.acquire(attempt, preflight=check_ncu)
        collector = load(attempt / "profiler.json")["collector"]
        if "original_source" in config:
            source = load(attempt / "dataset.json")["source"]
            if source != dict(config["original_source"], requested_revision=config["dataset"]["revision"]):
                raise RuntimeError("Modal replay differs from the original dataset")
        client = FibServeClient(effective["profile_base_url"], poll_interval=1)
        for index, (key, request) in enumerate(missing.items(), 1):
            for tries in range(1, ATTEMPTS + 1):
                backend.check()
                print(f"{collector} {gpu} {index}/{len(missing)} {request['solution']['definition']} {key[:12]}",
                      flush=True)
                try:
                    results[key] = profile_one(client, out / "profiles" / key, request, gpu, attempt.name,
                                               collector)
                    break
                except SubmissionFailure as exc:
                    print(f"attempt {tries}/{ATTEMPTS} failed: {exc}", flush=True)
            else:
                print(f"unknown {key[:12]} after {ATTEMPTS} failed attempts", flush=True)
    finally:
        backend.release()


def summarize(out, context, runs, rows, results):
    best = {run.name: 0.0 for run in runs}
    unknown = qualified = 0
    flags = ("C", "D", "Inst", "D_tma", "D_tma_tensor", "D_tma_bulk", "D_tmem", "D_cluster")
    with (out / "turn_runtime_sass.csv").open("w", newline="") as stream:
        writer = None
        for row in rows:
            key = row["job_key"]
            result = results.get(key)
            name = row["run_id"]
            if result:
                status = "completed"
                if result["Inst"]:
                    qualified += 1
                    if best[name] is not None:
                        best[name] = max(best[name], row["speedup"])
            elif row["correct"]:
                status = "unknown"
                unknown += 1
                best[name] = None
            else:
                status = "skipped"
            item = dict(row, profile_status=status, collector=result.get("collector", "") if result else "",
                        profile_path=f"profiles/{key}/profile.txt" if result else "",
                        **{k: int(result[k]) if result else "" for k in flags})
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(item))
                writer.writeheader()
            writer.writerow(item)
    summary = dict(context, turns=len(rows), correct=sum(r["correct"] for r in rows),
                   unique_profiles=len(results), qualified=qualified, unknown=unknown,
                   collectors=sorted({r["collector"] for r in results.values() if "collector" in r}),
                   best_qualified_speedup=best)
    atomic_write_json(out / "summary.json", summary)
    print(f"{qualified} qualified, {unknown} unknown. Results in {out}", flush=True)


def run(path, *, dry_run=False, gpu=None, language=None, dataset_repo=None):
    root, config, runs = inputs(path, gpu, language, dataset_repo)
    context, rows, jobs = prepare(config, runs)
    out = Path(config["experiment_root"])
    dataset = f"{context['repo_id']}@{context['dataset_revision']}" if context["repo_id"] else "bundled"
    print(f"{root} ({context['gpu']}, {dataset}): {len(rows)} turns, {sum(r['correct'] for r in rows)} passing, "
          f"{len(jobs)} unique SASS jobs", flush=True)
    if dry_run:
        return
    with file_lock(out / ".lock", blocking=False):
        results = {}
        missing = {}
        for key, request in jobs.items():
            folder = out / "profiles" / key
            result = cached_result(folder, context["gpu"])
            if result is None and (folder / "task.json").exists():
                result = replay_task(folder, request, context["gpu"])
                if result is None:
                    continue  # A failed submission stays unknown without another profile.
            if result:
                results[key] = result
            else:
                missing[key] = request
        try:
            if missing:
                collect(config, missing, results)
        finally:
            summarize(out, context, runs, rows, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="launcher JSON, state directory, output root or trajectory JSON")
    parser.add_argument("--gpu", choices=["H100", "H200", "B200"], help="GPU for runs missing hardware metadata")
    parser.add_argument("--language", choices=["cuda", "triton"], help="language of standalone multiturn runs")
    parser.add_argument("--dataset-repo", help="Hugging Face dataset for runs without saved dataset metadata")
    parser.add_argument("--dry-run", action="store_true", help="validate saved turns without renting a GPU")
    args = parser.parse_args()

    def interrupted(signum, _frame):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    run(args.path, dry_run=args.dry_run, gpu=args.gpu, language=args.language, dataset_repo=args.dataset_repo)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"ERROR: {exc}")
