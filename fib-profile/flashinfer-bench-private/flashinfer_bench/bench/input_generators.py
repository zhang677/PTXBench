"""Generators for ``GeneratedInput`` workload inputs.

A generator produces several related input tensors in one call (for example FP8 data and
the scale factors from the same quantization). Inputs naming the same generator with equal
params share one call per trial; see ``generate_inputs``.

Each generator takes ``(workload, device, params)`` and returns ``{tensor_key: tensor}``.
Unless a ``seed`` param is given, a generator draws from a freshly, randomly seeded
``torch.Generator``, so values differ across trials, calls, and processes.
"""

from __future__ import annotations

import json
import secrets
from typing import Any, Callable, Dict, List, Tuple

import torch

from flashinfer_bench.data import Definition, Workload
from flashinfer_bench.utils import dtype_str_to_torch_dtype

GeneratorFn = Callable[[Workload, torch.device, Dict[str, Any]], Dict[str, torch.Tensor]]

_GENERATORS: Dict[str, GeneratorFn] = {}


def register_input_generator(name: str) -> Callable[[GeneratorFn], GeneratorFn]:
    def deco(fn: GeneratorFn) -> GeneratorFn:
        if name in _GENERATORS:
            raise ValueError(f"Input generator '{name}' is already registered")
        _GENERATORS[name] = fn
        return fn

    return deco


def get_input_generator(name: str) -> GeneratorFn:
    try:
        return _GENERATORS[name]
    except KeyError:
        raise ValueError(
            f"Unknown input generator '{name}'; registered: {sorted(_GENERATORS)}"
        ) from None


def _make_generator(device: torch.device, params: Dict[str, Any]) -> torch.Generator:
    gen = torch.Generator(device=device)
    seed = params.get("seed")
    gen.manual_seed(int(seed) if seed is not None else secrets.randbits(63))
    return gen


def generate_inputs(
    definition: Definition, workload: Workload, device: torch.device
) -> Dict[str, torch.Tensor]:
    """Run every generator the workload uses once and return ``{input_name: tensor}``.

    Each tensor is checked against the definition's dtype and the shape implied by the
    workload axes.
    """
    groups: Dict[Tuple[str, str], List[str]] = {}
    for name, spec in workload.inputs.items():
        if spec.type == "generated":
            key = (spec.generator, json.dumps(spec.params, sort_keys=True))
            groups.setdefault(key, []).append(name)
    if not groups:
        return {}

    names = list(definition.inputs)
    shapes = definition.get_input_shapes(workload.axes)
    out: Dict[str, torch.Tensor] = {}
    for (gen_name, _), input_names in groups.items():
        spec0 = workload.inputs[input_names[0]]
        produced = get_input_generator(gen_name)(workload, device, dict(spec0.params))
        for name in input_names:
            if name not in definition.inputs:
                raise ValueError(f"Generated input '{name}' is not a definition input")
            tensor_key = workload.inputs[name].tensor_key or name
            if tensor_key not in produced:
                raise ValueError(
                    f"Generator '{gen_name}' produced {sorted(produced)}, "
                    f"not '{tensor_key}' (for input '{name}')"
                )
            t = produced[tensor_key]
            want_dtype = dtype_str_to_torch_dtype(definition.inputs[name].dtype)
            want_shape = shapes[names.index(name)]
            want_shape = tuple(want_shape) if want_shape is not None else ()
            if t.dtype != want_dtype or tuple(t.shape) != want_shape:
                raise ValueError(
                    f"Generator '{gen_name}' produced {tensor_key} with dtype {t.dtype} and "
                    f"shape {tuple(t.shape)}; input '{name}' needs {want_dtype} {want_shape}"
                )
            out[name] = t
    return out


# ---------------------------------------------------------------------------
# DeepGEMM FP8 GEMM, 1D2D recipe
# ---------------------------------------------------------------------------

_GRAN_K = 128
_GRAN_N = 128


def _pack_ue8m0(sf_rows: torch.Tensor, rows: int, k: int, gran_rows: int) -> torch.Tensor:
    """FP32 power-of-two SFs [rows / gran_rows, K/128] -> packed UE8M0 int32 [K/512, rows].

    [K/512, rows] row-major is DeepGEMM's MN-major, TMA-aligned SM100 SF layout. This uses
    DeepGEMM's ``pack_ue8m0_to_int``, which works on any GPU. On SM100 it gives the same
    bytes as ``deep_gemm.transform_sf_into_required_layout`` (asserted by ``pack_sf`` in
    AccRL's ``fp8-gemm-problems/b200/prepare_fp8_gemm_nt_1d2d_ue8m0.py``, which made the
    B200 blobs). On SM90 that function does not pack.
    """
    from deep_gemm.utils.math import pack_ue8m0_to_int

    expanded = sf_rows.repeat_interleave(gran_rows, dim=0) if gran_rows > 1 else sf_rows
    packed = pack_ue8m0_to_int(expanded.contiguous())
    if packed.dtype != torch.int32 or tuple(packed.shape) != (rows, k // (_GRAN_K * 4)):
        raise RuntimeError(f"unexpected packed SF dtype/shape {packed.dtype} {tuple(packed.shape)}")
    return packed.t().contiguous()


# Each SF block's source is multiplied by 2**u, u uniform in this inclusive range.
BLOCK_LOG2_RANGE = (-2, 2)
_PARAMS = {"format", "m_axis", "n_axis", "k_axis", "seed"}


@register_input_generator("deepgemm_fp8_gemm_1d2d")
def deepgemm_fp8_gemm_1d2d(
    workload: Workload, device: torch.device, params: Dict[str, Any]
) -> Dict[str, torch.Tensor]:
    """A, SF_A, B, SF_B for ``deep_gemm.fp8_gemm_nt`` under the 1D2D recipe.

    Follows the scripts that made the safetensors blobs: bf16 standard-normal sources for
    A [M, K] and B [N, K], quantized with DeepGEMM's own ``per_token_cast_to_fp8`` (A, one SF
    per 1x128) and ``per_block_cast_to_fp8`` (B, one SF per 128x128). One change: before the
    cast, each SF block of the source (1x128 of A, 128x128 of B) is multiplied by 2**u, u
    drawn uniformly from ``BLOCK_LOG2_RANGE``. Integer powers of two are exact, so the FP8
    values are bit-identical to the plain cast and each SF is multiplied by its block's 2**u.
    Without this, nearly every UE8M0 SF has the same value (all of SF_B is 2**-6 at
    N = 4096, K = 7168), so a kernel that misreads or ignores the SFs still matches.

    params:
      format: "fp32" -- SF_A [M, K/128] and SF_B [N/128, K/128] float32 (SM90 definitions).
              "ue8m0_packed" -- SFs rounded up to powers of two (``use_ue8m0=True``) and
              packed to int32 [K/512, M] and [K/512, N] (SM100 definitions).
      m_axis, n_axis, k_axis: axis names (default "m", "n", "k").
      seed: optional fixed seed; omit for fresh values every call.
    """
    unknown = set(params) - _PARAMS
    if unknown:
        raise ValueError(f"deepgemm_fp8_gemm_1d2d: unknown params {sorted(unknown)}")
    return cast_fp8_gemm_1d2d(workload, device, params, BLOCK_LOG2_RANGE)


def cast_fp8_gemm_1d2d(
    workload: Workload, device: torch.device, params: Dict[str, Any], block_log2_range
) -> Dict[str, torch.Tensor]:
    """The generator body. ``block_log2_range=None`` is the plain cast of the blob prep
    scripts (with their seed it reproduces the blobs); kept for checks, not for workloads."""
    from deep_gemm.utils.math import per_block_cast_to_fp8, per_token_cast_to_fp8

    fmt = params.get("format")
    if fmt not in ("fp32", "ue8m0_packed"):
        raise ValueError(f"deepgemm_fp8_gemm_1d2d: format must be fp32 or ue8m0_packed, got {fmt!r}")
    m = int(workload.axes[params.get("m_axis", "m")])
    n = int(workload.axes[params.get("n_axis", "n")])
    k = int(workload.axes[params.get("k_axis", "k")])
    if k % _GRAN_K or n % _GRAN_N:
        raise ValueError(f"deepgemm_fp8_gemm_1d2d: need K % 128 == 0 and N % 128 == 0, got N={n} K={k}")
    use_ue8m0 = fmt == "ue8m0_packed"

    gen = _make_generator(device, params)
    a_bf16 = torch.empty((m, k), dtype=torch.bfloat16, device=device).normal_(0.0, 1.0, generator=gen)
    b_bf16 = torch.empty((n, k), dtype=torch.bfloat16, device=device).normal_(0.0, 1.0, generator=gen)
    if block_log2_range is not None:
        lo, hi = block_log2_range
        kb = k // _GRAN_K
        u_a = torch.randint(lo, hi + 1, (m, kb), generator=gen, device=device)
        u_b = torch.randint(lo, hi + 1, (n // _GRAN_N, kb), generator=gen, device=device)
        s_a = torch.exp2(u_a.float()).to(torch.bfloat16)
        s_b = torch.exp2(u_b.float()).to(torch.bfloat16)
        a_bf16 = (a_bf16.view(m, kb, _GRAN_K) * s_a[:, :, None]).view(m, k)
        b_bf16 = (b_bf16.view(n // _GRAN_N, _GRAN_N, kb, _GRAN_K) * s_b[:, None, :, None]).view(n, k)
    a_fp8, sf_a = per_token_cast_to_fp8(a_bf16, use_ue8m0=use_ue8m0, gran_k=_GRAN_K)
    b_fp8, sf_b = per_block_cast_to_fp8(b_bf16, use_ue8m0=use_ue8m0, gran_k=_GRAN_K)
    sf_a, sf_b = sf_a.contiguous(), sf_b.contiguous()

    if use_ue8m0:
        sf_a = _pack_ue8m0(sf_a, m, k, 1)
        sf_b = _pack_ue8m0(sf_b, n, k, _GRAN_N)
    return {"A": a_fp8, "SF_A": sf_a, "B": b_fp8, "SF_B": sf_b}
