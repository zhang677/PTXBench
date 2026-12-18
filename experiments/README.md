# Experiments

The [Modal coding-agent launcher](../multiturn/modal/README.md) runs Claude Code and Codex
on the same profiling service used by the multiturn experiments.

## Modal benchmarks

Each config runs Claude Opus 5.5 or GPT-6.3 Astra at `xhigh` effort on one H100 or B200. It covers the ten
paper workloads plus GDN and KDA prefill and backward. BF16 GEMM and all six
MHA workloads each use three prompt variants. The other seven workloads each
use one, for 28 runs per config with up to nine evaluations per run.

Follow the [Modal setup instructions](../multiturn/modal/README.md), including
Docker and the PTXBench evaluator. For Claude Code, save the token from
`claude setup-token` in `~/.claude/ptxbench-oauth-token`. For Codex, sign in
with a ChatGPT plan and use `~/.codex/auth.json`. From the repository root,
choose the command for your model to run the benchmark with runtime
instruction qualification.

```bash
bash experiments/benchmark/claude_opus_55_xhigh.sh
bash experiments/benchmark/gpt_astra_63_xhigh.sh
```

Each script runs CUDA and Triton on H100, then CUDA and Triton on B200.
After each config finishes, it releases the agent's profiler and rents one
matching Modal GPU for any missing Nsight Compute (NCU) profiles. This adds
GPU cost. Use `--agent-only` to skip collection. To collect or resume evidence
for all four completed experiments without calling the model, choose the
matching command.

```bash
bash experiments/benchmark/claude_opus_55_xhigh.sh --sass-only
bash experiments/benchmark/gpt_astra_63_xhigh.sh --sass-only
```

To run just the coding agent for one config, choose the corresponding command.

```bash
python multiturn/modal/run_modal_coding_agent.py experiments/configs/claude_opus55_cuda_h100_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/claude_opus55_triton_h100_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/claude_opus55_cuda_b200_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/claude_opus55_triton_b200_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/codex_gpt63_astra_cuda_h100_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/codex_gpt63_astra_triton_h100_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/codex_gpt63_astra_cuda_b200_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/codex_gpt63_astra_triton_b200_modal.json
```

The launcher fetches the selected workloads from `AccRL/accrl-training`.
FP8 GEMM uses generated inputs with FP32 scales on H100 and packed UE8M0
scales on B200. Each config has its own output directory under
`~/ptxbench-runs/`. Rerun the same command to resume an interrupted experiment.

### Runtime SASS and instruction qualification

Use the same SASS launcher for multiturn and coding-agent runs. Follow the
[Modal setup instructions](../multiturn/modal/README.md) and choose one of
these examples from the repository root. Append `--dry-run`
to check the GPU, dataset, passing turns and job count without renting a GPU.

```bash
python multiturn/modal/run_modal_sass.py experiments/configs/claude_opus55_cuda_h100_modal.json
python multiturn/modal/run_modal_sass.py multiturn/modal/examples/multiturn_gemini31_triton_unified_b200.json
python multiturn/modal/run_modal_sass.py ~/ptxbench-runs/claude-opus55-xhigh-cuda-h100-modal
```

| Input | Where to find `runtime_sass/` |
| --- | --- |
| Coding-agent config or experiment directory, persistent or nonpersistent | Experiment root |
| Multiturn launcher config or state directory containing `effective_config.json` | State directory, with one shared GPU for all tasks |
| Standalone multiturn output directory containing `trajectories/` | Output directory |
| Individual trajectory JSON | Under `runtime_sass/individual/<filename>/` in the run root or alongside a standalone log |

The launcher reads saved evaluations only. It skips unanswered turns and
uses the available results even if a run was interrupted. Coding agents
use the registry manifest and source hashes when available. Multiturn
uses the saved passing source when its traces match, otherwise the runner's
code extraction logic. Multi-task results include the output directory
name in each run ID to distinguish repeated names such as `exp_000`.

Each distinct passing solution is replayed on its original workload using
PTXBench `main` at launch. For the closest dataset match, pass the launcher
config or state directory. A saved `dataset_source.json` pins the original
dataset commit. Without dataset metadata, the launcher uses the bundled
workloads when available and falls back to `AccRL/accrl-training@main`.
Use `--dataset-repo OWNER/NAME` for a different unrecorded dataset.
For standalone multiturn results missing metadata, specify `--gpu H100`,
`--gpu H200` or `--gpu B200` and, if needed, `--language cuda` or
`--language triton`.

The launcher sums NCU's `thread_inst_executed_true` across kernels
in the measured range. The paper's rule is `Inst = C or D` for correct turns.

| GPU | Tensor compute (C) | Data movement (D) |
| --- | --- | --- |
| H100 or H200 | HGMMA, QGMMA, IGMMA or BGMMA | Tensor or bulk TMA, or a cluster barrier |
| B200 | UTCHMMA, UTCQMMA, UTCIMMA or UTCOMMA **and** a readback (LDTM or LDT) | Same as H100, plus TMEM writes (UTCCP, STTM or STT) |

On both architectures, `D_tma` is true for either `D_tma_tensor` (`UTMALDG` or
`UTMASTG`) or `D_tma_bulk` (`UBLKCP`). Cluster barriers count
through `UCGABAR` (arrival or wait). Only positive predicate-enabled thread
counts contribute.

Each experiment's `runtime_sass/` contains the following outputs.

- `turn_runtime_sass.csv` links each zero-based turn to its speedup, C, D,
  Inst and raw profile. Incorrect turns are skipped.
- `summary.json` gives counts and each run's best instruction-qualified
  speedup. A complete run with no qualifying kernel scores zero.
- `profiles/<hash>/` holds the exact request, `profile.txt` and `result.json`
  with per-opcode counts. `attempts/` records Modal logs and provenance.

A failed or incomplete profile stops the sweep. Unverified correct turns
remain unknown and their run's best qualified speedup is null. Rerun the
same command to reuse verified profiles. A fully cached config rents no GPU.

## Multiturn experiments

`prepared/configs/example.json` is a small model-loop example. The five multiturn
configs in `configs/` provide H100 MHA and GEMM source and SFT-evaluation prompt arms.

Fixit and KernelGen read their `source-runs.csv` and `eval-runs.csv` manifests
through `shared/run_manifest.py`. Each row names a model, GPU architecture,
workload definition, output root, evaluator test, and trajectory config. Paths
may use `PTXBENCH_ROOT` and `PTXBENCH_DATA_ROOT`. A fresh root records a plan;
a later invocation resumes that root. Never point a manifest at an unrelated
existing directory.

- [Fixit stages](fixit/README.md)
- [KernelGen stages](kernelgen/README.md)
- [Shared profiling service](../fib-profile/scripts/README.md)

The example manifests exercise the bundled profiler subset. They are process
examples, not a claim to reproduce the full paper populations or results.
