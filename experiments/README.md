# Experiments

The [Modal coding-agent launcher](../multiturn/modal/README.md) runs Claude Code
on the same profiling service used by the multiturn experiments.

## Claude Opus 5.5 on Modal

Each config runs Claude Code at `xhigh` effort on one H100 or B200. It covers the ten
paper workloads plus GDN and KDA prefill and backward. BF16 GEMM and all six
MHA workloads each use three prompt variants. The other seven workloads each
use one, for 28 runs per config with up to nine evaluations per run.

Follow the [Modal setup instructions](../multiturn/modal/README.md), including
Docker and the PTXBench evaluator. Save the token from `claude setup-token` in
`~/.claude/ptxbench-oauth-token`. From the repository root, run the command
for your GPU and language.

```bash
python multiturn/modal/run_modal_coding_agent.py experiments/configs/claude_opus55_cuda_h100_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/claude_opus55_triton_h100_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/claude_opus55_cuda_b200_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/claude_opus55_triton_b200_modal.json
```

The launcher fetches the selected workloads from `AccRL/accrl-training`.
FP8 GEMM uses generated inputs with FP32 scales on H100 and packed UE8M0
scales on B200. Each config has its own output directory under
`~/ptxbench-runs/`. Rerun the same command to resume an interrupted experiment.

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
