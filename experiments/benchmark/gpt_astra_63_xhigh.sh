#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )) || [[ $# == 1 && $1 != --sass-only && $1 != --agent-only ]]; then
    echo "Usage: $0 [--sass-only | --agent-only]" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/ptxbench-eval/src${PYTHONPATH:+:$PYTHONPATH}"

for gpu in h100 b200; do
    for language in cuda triton cutedsl; do
        config="experiments/configs/codex_gpt63_astra_${language}_${gpu}_modal.json"
        if [[ ${1:-} != --sass-only ]]; then
            python multiturn/modal/run_modal_coding_agent.py "$config"
        fi
        if [[ ${1:-} != --agent-only ]]; then
            python multiturn/modal/run_modal_sass.py "$config"
        fi
    done
done
