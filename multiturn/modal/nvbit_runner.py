#!/workspace/acc/bin/python
"""Sandbox-only profiler adapter for the FlashInfer Bench solution runner."""
from contextlib import contextmanager
import os
import runpy
import sys


def main():
    # The profiling service passes tool options, -f, then the solution command.
    command = sys.argv[sys.argv.index("-f") + 1:]
    if command[1:4] != ["-u", "-m", "flashinfer_bench.agents._solution_runner"]:
        raise RuntimeError("unexpected profiling command")
    os.environ["CUDA_INJECTION64_PATH"] = "/opt/ptxbench-hist.so"
    import torch

    original_range = torch.cuda.nvtx.range

    @contextmanager
    def measure(name, *args, **kwargs):
        with original_range(name, *args, **kwargs):
            if name != "flashinfer_bench_ncu_profile":
                yield
                return
            print("BEGIN NVBIT RANGE", flush=True)
            os.environ["PTXBENCH_MEASURE"] = "1"
            try:
                yield
            finally:
                del os.environ["PTXBENCH_MEASURE"]
            print("END NVBIT RANGE", flush=True)

    torch.cuda.nvtx.range = measure
    sys.argv = command[3:]
    runpy.run_module(command[3], run_name="__main__")


if __name__ == "__main__":
    main()
