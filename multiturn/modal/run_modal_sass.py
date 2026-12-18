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

from sass_inputs import inputs, load
from run_modal_coding_agent import ModalBackend
from runtime_sass import classify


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
                           metrics=["inst_executed", "thread_inst_executed_true"],
                           timeout=600, max_lines=None)
            key = json_digest([context, request])
            row["job_key"] = key
            jobs[key] = request
    return context, rows, jobs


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
    # Rejudge from the raw counters, even if the qualification rule changes.
    updated = {**result, **classify(raw.decode(), gpu)}
    if updated != result:
        atomic_write_json(saved, updated)
    return updated


def profile_one(client, folder, request, gpu, attempt):
    atomic_write_json(folder / "request.json", request)
    task = client.submit_and_poll("profile", request, timeout=1200, emit=lambda *a, **kw: None)
    logs = task.get("logs") or []
    if (task["status"] != "completed" or task["kind"] != "profile" or len(logs) != 1 or
            task["definition"] != request["solution"]["definition"] or
            logs[0]["workload"]["uuid"] != request["workload_uuids"][0]):
        atomic_write_json(folder / "failed_task.json", task)
        raise RuntimeError(f"failed or mismatched NCU task in {folder}: {task.get('error')}")
    report = logs[0]["log"] or ""
    raw = report.encode()
    (folder / "profile.txt").write_bytes(raw)
    try:
        decision = classify(report, gpu)
    except ValueError as exc:
        raise ValueError(f"{exc}, see {folder / 'profile.txt'}") from exc
    result = dict(job_key=folder.name, task_id=task["task_id"], attempt=attempt,
                  profile_sha256=hashlib.sha256(raw).hexdigest(), **decision)
    atomic_write_json(folder / "result.json", result)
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
        effective = backend.acquire(attempt)
        if "original_source" in config:
            source = load(attempt / "dataset.json")["source"]
            if source != dict(config["original_source"], requested_revision=config["dataset"]["revision"]):
                raise RuntimeError("Modal replay differs from the original dataset")
        client = FibServeClient(effective["profile_base_url"], poll_interval=1)
        for index, (key, request) in enumerate(missing.items(), 1):
            backend.check()
            print(f"NCU {gpu} {index}/{len(missing)} {request['solution']['definition']} {key[:12]}", flush=True)
            results[key] = profile_one(client, out / "profiles" / key, request, gpu, attempt.name)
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
            item = dict(row, profile_status=status, profile_path=f"profiles/{key}/profile.txt" if result else "",
                        **{k: int(result[k]) if result else "" for k in flags})
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(item))
                writer.writeheader()
            writer.writerow(item)
    summary = dict(context, turns=len(rows), correct=sum(r["correct"] for r in rows),
                   unique_profiles=len(results), qualified=qualified, unknown=unknown,
                   best_qualified_speedup=best)
    atomic_write_json(out / "summary.json", summary)
    print(f"{qualified} qualified, {unknown} unknown. Results in {out}", flush=True)


def run(path, *, dry_run=False, gpu=None, language=None, dataset_repo=None):
    root, config, runs = inputs(path, gpu, language, dataset_repo)
    context, rows, jobs = prepare(config, runs)
    out = Path(config["experiment_root"])
    dataset = f"{context['repo_id']}@{context['dataset_revision']}" if context["repo_id"] else "bundled"
    print(f"{root} ({context['gpu']}, {dataset}): {len(rows)} turns, {sum(r['correct'] for r in rows)} passing, "
          f"{len(jobs)} unique NCU jobs", flush=True)
    if dry_run:
        return
    with file_lock(out / ".lock", blocking=False):
        results = {}
        missing = {}
        for key, request in jobs.items():
            result = cached_result(out / "profiles" / key, context["gpu"])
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
