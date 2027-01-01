"""Utility functions for benchmark execution."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import safetensors.torch as st
import torch

from flashinfer_bench.bench.config import ResolvedEvalConfig
from flashinfer_bench.bench.input_generators import generate_inputs
from flashinfer_bench.data import (
    Correctness,
    Definition,
    Evaluation,
    EvaluationStatus,
    Environment,
    Performance,
    Workload,
)
from flashinfer_bench.utils import dtype_str_to_torch_dtype, env_snapshot


def _rand_tensor(shape: List[int], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if dtype in (torch.float32, torch.float16, torch.bfloat16):
        return torch.randn(shape, dtype=dtype, device=device)

    # low-precision floats
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.float4_e2m1fn_x2):
        t = torch.randn(shape, dtype=torch.float32, device=device).clamp_(-2.0, 2.0)
        return t.to(dtype)

    # booleans
    if dtype is torch.bool:
        return torch.randint(0, 2, shape, dtype=torch.bool, device=device)

    # integers
    if dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
        ranges = {
            torch.int8: (-128, 128),
            torch.int16: (-1024, 1024),
            torch.int32: (-1024, 1024),
            torch.int64: (-1024, 1024),
        }
        low, high = ranges[dtype]
        return torch.randint(low, high, shape, device=device, dtype=dtype)

    raise ValueError(f"Unsupported random dtype: {dtype}")


def normalize_outputs(
    out: Any,
    *,
    device: torch.device,
    output_names: List[str],
    output_dtypes: Dict[str, torch.dtype],
) -> Dict[str, torch.Tensor]:
    def to_tensor(name: str, v: Any) -> torch.Tensor:
        if isinstance(v, torch.Tensor):
            return v.to(device) if v.device != device else v
        dtype = output_dtypes[name]
        # Python scalar -> 0-D tensor for comparison
        return torch.tensor(v, dtype=dtype, device=device)

    if isinstance(out, dict):
        return {k: to_tensor(k, v) for k, v in out.items() if k in output_dtypes}

    if isinstance(out, torch.Tensor):
        if len(output_names) != 1:
            raise RuntimeError("Single Tensor returned but multiple outputs are defined")
        name = output_names[0]
        return {name: to_tensor(name, out)}

    if isinstance(out, (int, float, bool)):
        if len(output_names) != 1:
            raise RuntimeError("Scalar returned but multiple outputs are defined")
        name = output_names[0]
        return {name: to_tensor(name, out)}

    if isinstance(out, (tuple, list)):
        if len(out) != len(output_names):
            raise RuntimeError(
                f"Tuple/list has {len(out)} elements but {len(output_names)} outputs expected"
            )
        return {name: to_tensor(name, val) for name, val in zip(output_names, out)}

    raise RuntimeError(
        "Unexpected return type; must be Tensor, scalar, or dict[name -> Tensor/scalar]"
    )


def find_non_finite_error(tensor: torch.Tensor) -> Optional[float]:
    """Return inf or nan if tensor contains non-finite values, else None.

    Falls back to float32 when torch.isinf or torch.isnan is not implemented
    for the native dtype (e.g. float8 dtypes on some PyTorch builds). Packed
    dtypes that also cannot cast to float32 (e.g. float4_e2m1fn_x2) have no
    inf/nan encodings and return None.
    """
    if not (tensor.is_floating_point() or tensor.is_complex()):
        return None

    f32: Optional[torch.Tensor] = None
    for check_fn, err_val in ((torch.isinf, float("inf")), (torch.isnan, float("nan"))):
        target = tensor if f32 is None else f32
        try:
            has_non_finite = bool(check_fn(target).any().item())
        except NotImplementedError:
            if f32 is not None:
                return None
            try:
                f32 = tensor.to(torch.float32)
            except NotImplementedError:
                return None
            has_non_finite = bool(check_fn(f32).any().item())
        if has_non_finite:
            return err_val
    return None


def max_error(current: float, value: float) -> float:
    """Return the larger error while propagating NaN."""
    if math.isnan(current) or math.isnan(value):
        return float("nan")
    return max(current, value)


def compute_error_stats(
    output: torch.Tensor,
    reference: torch.Tensor,
    cfg: ResolvedEvalConfig,
    output_name: Optional[str] = None,
) -> Tuple[float, float, bool, float]:
    x = output.to(torch.float32)
    y = reference.to(torch.float32)

    eps = 1e-8
    abs_error = torch.abs(x - y)
    rel_error = abs_error / (torch.abs(y) + eps)
    rel_error.masked_fill_(torch.isinf(abs_error), float("inf"))

    total_elements = abs_error.numel()
    if total_elements == 0:
        return 0.0, 0.0, False, 1.0

    required_matched_ratio = cfg.per_output_required_matched_ratio.get(
        output_name, cfg.required_matched_ratio
    )
    if required_matched_ratio is None:
        required_matched_ratio = 1.0
    # Negate the within-tolerance predicate so NaN errors count as mismatches
    # rather than passing because IEEE 754 ordered comparisons with NaN are False.
    exceeds_tol_mask = ~((abs_error <= cfg.atol) | (rel_error <= cfg.rtol))
    exceeds_count = float(exceeds_tol_mask.sum().item())
    matched_ratio = 1.0 - (exceeds_count / float(total_elements))
    matched_ratio = max(0.0, min(1.0, matched_ratio))

    exceeds_tol = matched_ratio < required_matched_ratio

    max_abs = float(abs_error.max().item())
    max_rel = float(rel_error.max().item())

    return max_abs, max_rel, exceeds_tol, matched_ratio


def is_sampling_operation(definition: Definition) -> bool:
    return getattr(definition, "op_type", None) == "sampling"


def compute_frequency_distribution(
    runnable: Any,
    inputs: List[Dict[str, Any]],
    device: str,
    definition: Definition,
    num_trials: int = 10000,
) -> torch.Tensor:
    inp = inputs[0]

    workload_batch_size = inp["probs"].shape[0] if inp["probs"].dim() > 1 else 1
    vocab_size = inp["probs"].shape[-1]
    counter = torch.zeros(vocab_size, dtype=torch.int64, device=torch.device(device))

    trials_needed = (num_trials + workload_batch_size - 1) // workload_batch_size
    total_samples_collected = 0

    for trial in range(trials_needed):
        with torch.no_grad():
            out = runnable(**inp)

        output_names = list(definition.outputs.keys())
        output_dtypes = {
            k: dtype_str_to_torch_dtype(v.dtype) for k, v in definition.outputs.items()
        }

        out_normalized = normalize_outputs(
            out, device=torch.device(device), output_names=output_names, output_dtypes=output_dtypes
        )

        samples = out_normalized["samples"]

        if samples.dim() == 0:
            sample_idx = samples.item()
            counter[sample_idx] += 1
            total_samples_collected += 1
        else:  # Batch of samples
            for i in range(samples.numel()):
                sample_idx = samples.flatten()[i].item()
                counter[sample_idx] += 1
                total_samples_collected += 1

    frequency = counter.float() / total_samples_collected
    return frequency


_LFS_MAGIC = b"version https://git-lfs.github.com/spec/v1"


def _ensure_lfs_downloaded(
    file_path: Path,
    repo_root: Optional[Path],
    tensor_name: Optional[str] = None,
    workload_id: Optional[str] = None,
) -> None:
    """If *file_path* is a Git LFS pointer, pull the real content via git lfs."""
    if repo_root is None:
        return
    try:
        with open(file_path, "rb") as fh:
            header = fh.read(len(_LFS_MAGIC))
    except OSError:
        return
    if header != _LFS_MAGIC:
        return
    try:
        rel = file_path.resolve().relative_to(repo_root.resolve())
    except ValueError as e:
        raise ValueError(
            f"Input safetensors path '{file_path}' is outside trace repo root '{repo_root}'"
        ) from e
    include_path = str(rel).replace("\\", "/")
    tensor_label = f" tensor '{tensor_name}'" if tensor_name else ""
    workload_label = f" for workload '{workload_id}'" if workload_id else ""
    print(f"[lfs] Downloading{tensor_label}{workload_label}: {include_path} …")
    git_exe = shutil.which("git")
    if git_exe is None:
        raise RuntimeError("`git` is required for on-demand Git LFS downloads")
    try:
        subprocess.run(
            [git_exe, "lfs", "pull", "--include", include_path],
            cwd=str(repo_root),
            check=True,
            timeout=500,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"Timed out downloading LFS object: {include_path}") from e
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"`git lfs pull` failed for: {include_path}") from e


def load_safetensors(
    definition: Definition, workload: Workload, trace_set_root: Optional[Path] = None
) -> Dict[str, torch.Tensor]:
    shapes_list = definition.get_input_shapes(workload.axes)
    input_names = list(definition.inputs.keys())
    expected = dict(zip(input_names, shapes_list))

    safe_tensors: Dict[str, torch.Tensor] = {}
    for name, input_spec in workload.inputs.items():
        if input_spec.type != "safetensors":
            continue

        path = input_spec.path
        if trace_set_root is not None and not Path(path).is_absolute():
            path = str(trace_set_root / path)

        _ensure_lfs_downloaded(
            Path(path), trace_set_root, tensor_name=name, workload_id=workload.uuid
        )
        tensors = st.load_file(path)
        if input_spec.tensor_key not in tensors:
            raise ValueError(f"Missing key '{input_spec.tensor_key}' in '{path}'")
        t = tensors[input_spec.tensor_key]
        # shape check
        if list(t.shape) != expected[name]:
            raise ValueError(f"'{name}' expected {expected[name]}, got {list(t.shape)}")
        # dtype check
        expect_dtype = dtype_str_to_torch_dtype(definition.inputs[name].dtype)
        if t.dtype != expect_dtype:
            raise ValueError(f"'{name}' expected {expect_dtype}, got {t.dtype}")

        try:
            t = t.contiguous().pin_memory()
        except Exception:
            t = t.contiguous()
        safe_tensors[name] = t
    return safe_tensors


def load_safetensors_outputs(
    definition: Definition, workload: Workload, trace_set_root: Optional[Path] = None
) -> Dict[str, torch.Tensor]:
    """Load reference outputs declared in ``workload.outputs``.

    Mirrors :func:`load_safetensors` but reads from ``workload.outputs`` and
    validates against ``definition.outputs`` shapes/dtypes. Tensors are
    returned on CPU; callers move them to the target device.
    """
    if not workload.outputs:
        raise ValueError(
            f"Workload '{workload.uuid}' has no `outputs` field; cannot load reference outputs"
        )

    shapes_list = definition.get_output_shapes(workload.axes)
    output_names = list(definition.outputs.keys())
    expected = dict(zip(output_names, shapes_list))

    safe_tensors: Dict[str, torch.Tensor] = {}
    for name, spec in workload.outputs.items():
        if name not in definition.outputs:
            raise ValueError(
                f"Workload '{workload.uuid}' declares output '{name}' which is not in "
                f"definition '{definition.name}'"
            )

        path = spec.path
        if trace_set_root is not None and not Path(path).is_absolute():
            path = str(trace_set_root / path)

        _ensure_lfs_downloaded(
            Path(path), trace_set_root, tensor_name=name, workload_id=workload.uuid
        )
        tensors = st.load_file(path)
        if spec.tensor_key not in tensors:
            raise ValueError(f"Missing key '{spec.tensor_key}' in '{path}'")
        t = tensors[spec.tensor_key]

        if list(t.shape) != expected[name]:
            raise ValueError(f"output '{name}' expected {expected[name]}, got {list(t.shape)}")
        expect_dtype = dtype_str_to_torch_dtype(definition.outputs[name].dtype)
        if t.dtype != expect_dtype:
            raise ValueError(f"output '{name}' expected {expect_dtype}, got {t.dtype}")

        safe_tensors[name] = t.contiguous()

    missing = [n for n in definition.outputs.keys() if n not in safe_tensors]
    if missing:
        raise ValueError(f"Workload '{workload.uuid}' is missing reference outputs for: {missing}")

    return safe_tensors


def _rand_tensor_from_spec(shape, dtype, device, input_spec=None):
    """Opt-in constrained random generation; default behavior is unchanged."""
    distribution = getattr(input_spec, "distribution", "default")
    if distribution == "default":
        return _rand_tensor(shape, dtype, device)
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("normal/uniform distributions require FP32, FP16, or BF16")
    if distribution == "normal":
        value = _rand_tensor(shape, dtype, device)
        if input_spec.std != 1.0 or input_spec.mean != 0.0:
            value = value * input_spec.std + input_spec.mean
        return value
    if distribution == "uniform":
        return torch.empty(shape, dtype=dtype, device=device).uniform_(
            input_spec.low, input_spec.high
        )
    raise ValueError(f"Unsupported random distribution: {distribution}")


def gen_inputs(
    definition: Definition,
    workload: Workload,
    device: str,
    safe_tensors: Optional[Dict[str, torch.Tensor]] = None,
) -> List[Any]:
    """Generate input tensors in definition order.

    Returns a list of input values (tensors or scalars) in the same order
    as definition.inputs.
    """
    shapes = definition.get_input_shapes(workload.axes)
    dev = torch.device(device)
    out: List[Any] = []
    generated = generate_inputs(definition, workload, dev)

    for idx, (name, spec) in enumerate(definition.inputs.items()):
        dtype = dtype_str_to_torch_dtype(spec.dtype)

        if name in generated:
            out.append(generated[name])
        elif name in workload.inputs and workload.inputs[name].type == "safetensors":
            if safe_tensors is None or name not in safe_tensors:
                raise RuntimeError(f"Missing required safetensors input '{name}'")
            t_cpu = safe_tensors[name]
            out.append(t_cpu.to(device=dev, non_blocking=True))
        elif name in workload.inputs and workload.inputs[name].type == "scalar":
            out.append(workload.inputs[name].value)
        else:  # random
            shape = shapes[idx]

            if shape is None:
                value = _rand_tensor_from_spec((), dtype, dev, workload.inputs.get(name)).item()
            else:
                value = _rand_tensor_from_spec(shape, dtype, dev, workload.inputs.get(name))

                if is_sampling_operation(definition) and name == "probs":
                    value = torch.softmax(value, dim=-1)  # convert logits to probs for sampling

            out.append(value)
    return out


_MAX_EMBEDDED_LOG_BYTES = 5 * 1024 * 1024


def _read_and_cleanup_log(
    log_path: Optional[str], *, limit: int = _MAX_EMBEDDED_LOG_BYTES
) -> Optional[str]:
    """Read log file content and delete it. Returns None if path is None or file missing."""
    if not log_path:
        return None

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass

    try:
        with open(log_path, "rb") as fh:
            data = fh.read(limit + 1)
    except (FileNotFoundError, OSError):
        return None
    finally:
        try:
            os.remove(log_path)
        except OSError:
            pass

    truncated = len(data) > limit
    if truncated:
        data = data[:limit]

    text = data.decode("utf-8", errors="replace")
    if truncated:
        text += "\n\n[log truncated]\n"
    return text


def make_eval(
    status: EvaluationStatus,
    device: str,
    log_path: Optional[str] = None,
    correctness: Optional[Correctness] = None,
    performance: Optional[Performance] = None,
    extra_msg: Optional[str] = None,
    environment: Optional[Environment] = None,
) -> Evaluation:
    log_text = _read_and_cleanup_log(log_path) or ""
    if extra_msg:
        log_text = log_text + "\n" + extra_msg if log_text else extra_msg
    return Evaluation(
        status=status,
        log=log_text,
        environment=environment if environment is not None else env_snapshot(device),
        timestamp=datetime.now().isoformat(),
        correctness=correctness,
        performance=performance,
    )
