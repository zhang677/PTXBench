#!/usr/bin/env bash
set -euo pipefail

if (( $# )); then
    echo "Usage: $0" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/ptxbench-eval/src${PYTHONPATH:+:$PYTHONPATH}"

python multiturn/modal/run_modal_coding_agent.py experiments/configs/claude_opus55_cuda_h100_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/claude_opus55_triton_h100_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/claude_opus55_cuda_b200_modal.json
python multiturn/modal/run_modal_coding_agent.py experiments/configs/claude_opus55_triton_b200_modal.json
