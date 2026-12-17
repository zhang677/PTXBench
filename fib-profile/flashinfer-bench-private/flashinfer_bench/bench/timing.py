"""
Timing utilities for benchmarking FlashInfer-Bench kernel solutions.
"""

from __future__ import annotations

import bisect
import statistics
import warnings
from multiprocessing import Lock
from multiprocessing.synchronize import Lock as LockType
from typing import Any, Callable, List, Optional, Sequence

import torch

from flashinfer_bench.compile import Runnable

# Device-specific lock registry to ensure multiprocess-safe benchmarking
_device_locks: dict[str, LockType] = {}
_registry_lock = Lock()


def _device_lock(device: str) -> LockType:
    """Get or create a multiprocessing lock for the specified device.

    This function maintains a registry of locks per device to ensure that
    benchmarking operations on the same device are serialized, preventing
    interference between concurrent measurements.

    Parameters
    ----------
    device : str
        The device identifier (e.g., "cuda:0", "cuda:1").

    Returns
    -------
    LockType
        A lock object specific to the given device.
    """
    with _registry_lock:
        lock = _device_locks.get(device)
        if lock is None:
            lock = Lock()
            _device_locks[device] = lock
        return lock


def time_runnable(fn: Runnable, args: List[Any], warmup: int, iters: int, device: str) -> float:
    """Time the execution of a value-returning style Runnable kernel.

    Uses CUPTI activity tracing for precise hardware-level kernel timing,
    with automatic fallback to CUDA events if CUPTI is unavailable.

    Parameters
    ----------
    fn : Runnable
        The kernel function to benchmark (must be value-returning style).
    args : List[Any]
        List of arguments in definition order.
    warmup : int
        Number of warmup iterations before timing.
    iters : int
        Number of timing iterations to average over.
    device : str
        The CUDA device to run the benchmark on.

    Returns
    -------
    float
        The median execution time in milliseconds.
    """
    # FlashInfer import can initialize CUDA; only import inside the GPU worker.
    from flashinfer.testing import bench_gpu_time_with_cupti

    lock = _device_lock(device)
    with lock:
        with torch.cuda.device(device):
            times = bench_gpu_time_with_cupti(
                fn=fn,
                dry_run_iters=warmup,
                repeat_iters=iters,
                input_args=tuple(args),
                cold_l2_cache=True,
                use_cuda_graph=False,
            )
            return statistics.median(times)


def time_runnable_rotating(
    fn: Runnable,
    arg_sets: Sequence[List[Any]],
    warmup: int,
    iters: int,
    device: str,
    before_call: Optional[Callable[[int], None]] = None,
    after_call: Optional[Callable[[int, Any], None]] = None,
) -> List[float]:
    """Time ``fn`` round-robin over ``arg_sets`` and return each set's median latency.

    Consecutive calls use different argument sets (when there are two or more),
    so a candidate cannot serve a call from state it saved on the previous call
    with the same arguments.

    ``before_call(j)`` runs before, and ``after_call(j, result)`` after, each call
    with ``arg_sets[j]``. Both run outside the timed window, so work they launch
    (e.g. poisoning and checking outputs) is not counted. ``after_call`` may raise
    to abort timing.

    Each set gets ``warmup`` untimed and ``iters`` timed calls. A call's time
    follows ``flashinfer.testing.bench_gpu_time_with_cupti``: L2 is flushed before
    the call, and the time is the span from the first to the last GPU activity
    (kernel, memcpy, memset) launched during the call. Without CUPTI >= 13 it
    falls back to CUDA events around the call.

    Returns
    -------
    List[float]
        Median execution time in milliseconds for each argument set, in order.
    """
    n_sets = len(arg_sets)
    if n_sets == 0:
        raise ValueError("arg_sets must not be empty")

    lock = _device_lock(device)
    with lock, torch.cuda.device(device):
        l2_bytes = torch.cuda.get_device_properties(device).L2_cache_size
        flush_buffer = torch.empty(2 * l2_bytes, dtype=torch.int8, device=device)

        def prepare(j: int) -> None:
            if before_call is not None:
                before_call(j)
            flush_buffer.zero_()
            torch.cuda.synchronize()

        def finish(j: int, result: Any) -> None:
            torch.cuda.synchronize()
            if after_call is not None:
                after_call(j, result)

        for i in range(warmup * n_sets):
            j = i % n_sets
            prepare(j)
            finish(j, fn(*arg_sets[j]))

        cupti = _load_cupti()
        if cupti is None:
            times = _time_calls_with_events(fn, arg_sets, iters, prepare, finish)
        else:
            times = _time_calls_with_cupti(cupti, fn, arg_sets, iters, prepare, finish)
        return [statistics.median(t) for t in times]


def _load_cupti():
    try:
        from importlib.metadata import version

        from cupti import cupti

        if int(version("cupti-python").split(".")[0]) < 13:
            raise RuntimeError("cupti-python must be >= 13")
        return cupti
    except Exception as e:  # noqa: BLE001 - any failure means "no usable CUPTI"
        warnings.warn(f"CUPTI unavailable ({e}); falling back to CUDA events", stacklevel=3)
        return None


def _time_calls_with_events(fn, arg_sets, iters, prepare, finish) -> List[List[float]]:
    n_sets = len(arg_sets)
    times: List[List[float]] = [[] for _ in range(n_sets)]
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(iters * n_sets):
        j = i % n_sets
        prepare(j)
        start.record()
        result = fn(*arg_sets[j])
        end.record()
        finish(j, result)
        times[j].append(start.elapsed_time(end))
    return times


def _time_calls_with_cupti(cupti, fn, arg_sets, iters, prepare, finish) -> List[List[float]]:
    n_sets = len(arg_sets)
    gpu_kinds = (
        cupti.ActivityKind.CONCURRENT_KERNEL,
        cupti.ActivityKind.MEMCPY,
        cupti.ActivityKind.MEMSET,
    )
    api_kinds = (cupti.ActivityKind.RUNTIME, cupti.ActivityKind.DRIVER)
    launches: List[tuple] = []  # (start, correlation_id)
    activities: dict[int, List[tuple]] = {}  # correlation_id -> [(name, start, end)]

    def describe(a) -> str:
        # Same identity as flashinfer: name plus copy kind, bytes and memset value.
        if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL:
            name, copy_kind, nbytes, value = a.name, 0, 0, 0
        elif a.kind == cupti.ActivityKind.MEMCPY:
            name, copy_kind, nbytes, value = "MEMCPY", a.copy_kind, a.bytes, 0
        else:
            name, copy_kind, nbytes, value = "MEMSET", 0, a.bytes, a.value
        return f"{name}_{copy_kind}_{nbytes}_{value}_{a.kind}"

    def buffer_requested():
        return 8 * 1024 * 1024, 0

    def buffer_completed(records):
        for a in records:
            if a.kind in gpu_kinds:
                activities.setdefault(a.correlation_id, []).append((describe(a), a.start, a.end))
            elif a.kind in api_kinds:
                launches.append((a.start, a.correlation_id))

    windows: List[tuple] = []  # (set index, cpu start, cpu end)
    for kind in api_kinds + gpu_kinds:
        cupti.activity_enable(kind)
    cupti.activity_register_callbacks(buffer_requested, buffer_completed)
    try:
        for i in range(iters * n_sets):
            j = i % n_sets
            prepare(j)
            begin = cupti.get_timestamp()
            result = fn(*arg_sets[j])
            stop = cupti.get_timestamp()
            finish(j, result)
            windows.append((j, begin, stop))
        cupti.activity_flush_all(0)
    finally:
        for kind in api_kinds + gpu_kinds:
            cupti.activity_disable(kind)
        cupti.finalize()

    launches.sort()
    starts = [s for s, _ in launches]
    times: List[List[float]] = [[] for _ in range(n_sets)]
    names: List[Optional[set]] = [None] * n_sets
    for idx, (j, begin, stop) in enumerate(windows):
        lo, hi = bisect.bisect_left(starts, begin), bisect.bisect_right(starts, stop)
        acts = [a for _, cid in launches[lo:hi] for a in activities.get(cid, ())]
        if not acts:
            raise ValueError(f"No kernel activities recorded for iteration {idx}")
        call_names = {a[0] for a in acts}
        if names[j] is None:
            names[j] = call_names
        elif names[j] != call_names:
            raise ValueError(f"Inconsistent kernel names: {names[j]} != {call_names}")
        times[j].append((max(a[2] for a in acts) - min(a[1] for a in acts)) / 1e6)
    return times
