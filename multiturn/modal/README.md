# Modal launchers

These scripts run PTXBench experiments with one Modal profiling GPU. At launch
they resolve PTXBench `main` on GitHub to a commit, build the sandbox image from
that commit's `fib-profile/scripts/Dockerfile`, and the sandbox checks out the
same commit on startup. The commit is recorded in `modal-runtime.json` and the
launcher metadata. The host does not need a second PTXBench checkout or a
local profiling GPU.

Use a Linux host with Git and Python 3.11. From the repository root, install
the launcher dependencies in your preferred Python environment. For example,
to start with a fresh virtual environment, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install modal ./ptxbench-eval
python -m modal setup
```

Skip the first two commands if you already have an active environment.
Skip `modal setup` if you have already authenticated with Modal. Each user
needs access to a Modal account to rent GPUs. An offline SASS dry run
requires no credentials.

For SASS collection from saved runs, this completes setup. Launching new
agent runs also requires Docker and the relevant model credentials.
For new multiturn runs, install the model loop dependencies with
`python -m pip install -r multiturn/requirements.txt`.

The coding-agent launcher uses
the installed `ptxbench_eval` package on the host. When `build_images` is true,
it builds the agent and gateway images from the PTXBench Git URL as a Docker
build context. When false, those images must already exist locally. The
multiturn launcher uses `multiturn/run_parallel_v2.py` and its prompt files from
this repository; its GPU profiling service runs in the Modal sandbox.

For full H100 and B200 benchmarks, see the
[Claude Code and Codex benchmark scripts and configs](../../experiments/README.md#modal-benchmarks).
To collect [runtime SASS and instruction qualification](../../experiments/README.md#runtime-sass-and-instruction-qualification)
from saved multiturn or coding-agent runs, use
`python multiturn/modal/run_modal_sass.py CONFIG_OR_OUTPUT_DIRECTORY`.
Append `--dry-run` to inspect the replay plan offline.
For Codex, use a ChatGPT plan login and set `codex_auth_file` to the resulting
auth file, typically `~/.codex/auth.json`.

For Claude Code, set `agent` to `claude-persistent`, choose a Claude `model` and
`agent_image`, and point `claude_auth_file` to a file containing the token from
`claude setup-token`. Keep this file outside the repository. Set `claude_version`
to pin the CLI build and verify the image version. Both `claude-persistent` and
`codex-persistent` can resume an interrupted run with the same config and
experiment root.

Coding-agent configs accept `"token_budget_accounting": "weighted"` alongside
`token_budget` to charge one eighth of each input token and one full output
token. Omitting the field or setting it to `"default"` counts both in full.
Set both fields and `max_turns` at the top level. Each run tracks its own
[usage](../../ptxbench-eval/WORKFLOW.md#evaluation-accounting-and-shutdown).

From a PTXBench checkout, run:

```bash
python multiturn/modal/run_modal_coding_agent.py CONFIG.json
python multiturn/modal/modal_profile_runtime.py CONFIG.json --validate-only
python multiturn/modal/modal_profile_runtime.py CONFIG.json
```

Coding-agent configs use the `ptxbench_eval.launcher` JSON format plus a `modal` object. Multiturn
configs use the `modal_profile_runtime.py` JSON format without a
`modal.ptxbench_root` field. `run_modal_profile.py` is the lower level supervisor
used by that runtime. Config paths resolve
relative to the JSON file. Set `modal.gpu` to `B200`, `H100`, or `H200`; for
coding agents, it must match `target_hardware`. `H100` is requested from Modal
as `H100!`, so it is never silently upgraded to an H200. The optional
`modal.patch_fla_fp32_state_dot` setting makes FLA's GDN/KDA backward reference
accumulate its chunk-end state dot in FP32 on any GPU. Both launchers optionally accept a
top-level `dataset` object in Hugging Face mode. The sandbox then downloads and
serves only the selected workloads instead of the bundled data; `modal.dataset`
is rejected. Multiturn tasks select theirs with `workload_uuid`, which must
match the `DEFINITION_NAME` and `WORKLOAD_UUID` in their test script. Every
attempt of a multiturn run must resolve the same dataset revision as its first
attempt; pin `dataset.revision` to resume across dataset updates. Multiturn
configs may also set `language` to `cuda` (the default) or `triton`.

`examples/` holds B200 CUDA and Triton configs for GDN and KDA prefill/backward
with the `*-blackwell-*-unified` prompt tags: GPT-6 coding agents and Gemini 3.1
Pro multiturn runs. The multiturn configs use the tests under
`multiturn/tests/{cuda,triton}/` and the prompt configs in
`examples/prompt_configs/`, and write under `~/ptxbench-runs`, which must exist:

```bash
python multiturn/modal/run_modal_coding_agent.py multiturn/modal/examples/codex_gpt6_cuda_unified_b200.json
python multiturn/modal/modal_profile_runtime.py multiturn/modal/examples/multiturn_gemini31_triton_unified_b200.json
```

Both launchers own and release their Modal sandbox. The multiturn watcher can
resume a completed root after interruption; the coding-agent launcher follows
the evaluator's normal run and persistent-agent rules. Outputs and credentials
belong in local experiment directories, not this source directory.
