#!/usr/bin/env bash
# Install the mounted bench into a local venv, then start the service.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${WORKDIR:-/workspace}"
FIB_DIR="${FIB_DIR:-flashinfer-bench-private}"
BENCH_ROOT="$WORKDIR/$FIB_DIR"
DATASET_ROOT="${FIB_DATASET_DIR:-$WORKDIR/dataset}"
VENV_DIR="${VENV_DIR:-$WORKDIR/acc}"
FIB_DATASET_MODE="${FIB_DATASET_MODE:-existing}"
FLASH_KDA_REPO_URL="https://github.com/MoonshotAI/FlashKDA.git"
FLASH_KDA_DIR="${FLASH_KDA_DIR:-$WORKDIR/flash-kda}"
DEEPGEMM_REPO_URL="https://github.com/deepseek-ai/DeepGEMM.git"
DEEPGEMM_DIR="${DEEPGEMM_DIR:-$WORKDIR/DeepGEMM}"
# Pinned: DeepGEMM 09e7d8e (2.9.4, 2026-11-26) breaks every SM90 FP8 kernel on CUDA 13.0
# (common/math.cuh calls the SM100-only __fmul2_rn), so the H100 fp8_gemm_nt references
# fail to JIT. 5081f85 (2.8.2) is the commit the fp8 GEMM blobs and baselines were made with.
DEEPGEMM_REVISION="5081f8513af57e61696de4f4f04b0e707ffb503e"
# DeepGEMM's host extension needs C++20 <format> (GCC 13+); the default compiler stays.
DEEPGEMM_CC="${DEEPGEMM_CC:-gcc-13}"
DEEPGEMM_CXX="${DEEPGEMM_CXX:-g++-13}"

case "$FIB_DATASET_MODE" in
    existing) ;;
    bundled)
        if [ ! -f "$DATASET_ROOT/generate_blobs.py" ]; then
            echo "[entrypoint] ERROR: bundled mode requires $DATASET_ROOT/generate_blobs.py" >&2
            exit 1
        fi
        ;;
    *) echo "[entrypoint] ERROR: FIB_DATASET_MODE must be existing or bundled" >&2; exit 1 ;;
esac

for required in "$BENCH_ROOT/pyproject.toml" "$DATASET_ROOT/definitions" "$DATASET_ROOT/workloads"; do
    if [ ! -e "$required" ]; then
        echo "[entrypoint] ERROR: missing mounted input $required" >&2
        exit 1
    fi
done

mkdir -p "$WORKDIR" "${UV_CACHE_DIR:-$WORKDIR/.cache/uv}"
[ -d "$VENV_DIR" ] || uv venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# Keep the profiling runtime fixed across clean installs.
uv pip install --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    -e "$BENCH_ROOT[serve,profile-cu130]"

# Build source-only GPU packages from git. With an empty revision, a fresh clone uses
# the default branch and an existing checkout is reused as-is. With a revision, both a
# fresh clone and an existing checkout are moved to that commit before building.
build_from_git() {
    local url="$1" dir="$2" revision="$3"
    shift 3
    if [ ! -e "$dir" ]; then
        git clone "$url" "$dir"
    elif [ ! -e "$dir/.git" ]; then
        echo "[entrypoint] ERROR: $dir exists but is not a git checkout" >&2
        exit 1
    fi
    if [ -n "$revision" ]; then
        if ! git -C "$dir" cat-file -e "$revision^{commit}" 2>/dev/null; then
            git -C "$dir" fetch "$url" "$revision"
        fi
        git -C "$dir" checkout -q --detach "$revision"
        if [ "$(git -C "$dir" rev-parse HEAD)" != "$revision" ]; then
            echo "[entrypoint] ERROR: $dir is not at pinned revision $revision" >&2
            exit 1
        fi
    fi
    git -C "$dir" submodule update --init --recursive
    (
        cd "$dir"
        env "$@" uv pip install -v --no-build-isolation .
    )
}
build_from_git "$FLASH_KDA_REPO_URL" "$FLASH_KDA_DIR" ""
# DeepGEMM backs the fp8_gemm_nt_* reference implementations.
for compiler in "$DEEPGEMM_CC" "$DEEPGEMM_CXX"; do
    if ! command -v "$compiler" >/dev/null; then
        echo "[entrypoint] ERROR: DeepGEMM needs $compiler (GCC 13+); rebuild the image with fib-profile/scripts/build.sh" >&2
        exit 1
    fi
done
build_from_git "$DEEPGEMM_REPO_URL" "$DEEPGEMM_DIR" "$DEEPGEMM_REVISION" CC="$DEEPGEMM_CC" CXX="$DEEPGEMM_CXX"

python - <<'PY'
import torch
import triton
import flash_kda
import deep_gemm
import quack
from importlib.metadata import version

assert torch.__version__ == "2.12.1+cu130", torch.__version__
assert triton.__version__ == "3.7.1", triton.__version__
# deep_gemm.__version__ is the bare "2.8.2"; the +<commit> local tag is only in the dist metadata.
assert version("deep_gemm").endswith("+5081f85"), version("deep_gemm")
PY

if [ "$FIB_DATASET_MODE" = bundled ]; then
    # Use the same UUID-based thermal filter as service startup, before generation.
    # shellcheck disable=SC1091
    source "$HERE/gpu_preflight.sh"
    cool_devices="$(profile_service_filter_cool_gpu_devices "[entrypoint]" \
        "${FIB_DEVICES:-cuda:0,cuda:1,cuda:2,cuda:3}" nvidia-smi)"
    blob_device="${cool_devices%%,*}"
    echo "[entrypoint] Preparing bundled blobs on $blob_device" >&2
    env LD_LIBRARY_PATH= "$VENV_DIR/bin/python" \
        "$DATASET_ROOT/generate_blobs.py" --dataset-root "$DATASET_ROOT" --device "$blob_device"
fi

exec "$HERE/restart_profiling.sh"
