"""Non-finite values must not silently pass numerical correctness checks."""

import math
from types import SimpleNamespace

import pytest
import torch

from flashinfer_bench.bench.config import ResolvedEvalConfig
from flashinfer_bench.bench.evaluators.default import DefaultEvaluator, _timed_output_mismatch
from flashinfer_bench.bench.evaluators.dsa_sparse_attention import DsaSparseAttentionEvaluator
from flashinfer_bench.bench.evaluators.lowbit import LowBitEvaluator
from flashinfer_bench.bench.utils import compute_error_stats, find_non_finite_error
from flashinfer_bench.data import EvaluationStatus


class _ValueRunnable:
    def __init__(self, result):
        self.metadata = SimpleNamespace(destination_passing_style=False)
        self._result = result

    def __call__(self, *args):
        return self._result


def _defn(dtype: torch.dtype, outputs=("y",)):
    return SimpleNamespace(
        name="test_op",
        op_type="test",
        outputs=dict.fromkeys(outputs),
        torch_output_dtypes=[dtype] * len(outputs),
    )


@pytest.mark.parametrize(
    "out_val, ref_val, expect_inf_err",
    [
        (float("nan"), 1.0, False),
        (1.0, float("nan"), False),
        (float("nan"), float("nan"), False),
        (0.0, float("-inf"), True),
        (0.0, float("inf"), True),
        (float("inf"), float("-inf"), True),
        (float("-inf"), float("-inf"), False),
    ],
)
def test_compute_error_stats_rejects_non_finite_values(out_val, ref_val, expect_inf_err):
    cfg = ResolvedEvalConfig()
    max_abs, max_rel, exceeds_tol, matched_ratio = compute_error_stats(
        torch.tensor([out_val]), torch.tensor([ref_val]), cfg
    )
    check = math.isinf if expect_inf_err else math.isnan
    assert exceeds_tol is True
    assert matched_ratio == 0.0
    assert check(max_abs) and check(max_rel)


def test_compute_error_stats_counts_partial_non_finite_mismatches():
    cfg = ResolvedEvalConfig()
    out = torch.tensor([1.0, 2.0, 3.0, float("nan")])
    ref = torch.tensor([1.0, 2.0, 3.0, 4.0])
    max_abs, max_rel, exceeds_tol, matched_ratio = compute_error_stats(out, ref, cfg)
    assert exceeds_tol is True
    assert matched_ratio == pytest.approx(0.75)
    assert math.isnan(max_abs) and math.isnan(max_rel)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_compute_error_stats_rejects_fp8_nan(dtype):
    cfg = ResolvedEvalConfig()
    out = torch.tensor([float("nan")]).to(dtype)
    ref = torch.tensor([1.0]).to(dtype)
    _, _, exceeds_tol, matched_ratio = compute_error_stats(out, ref, cfg)
    assert exceeds_tol is True
    assert matched_ratio == 0.0


@pytest.mark.parametrize("ref_val, expect_inf", [(float("-inf"), True), (float("nan"), False)])
def test_evaluators_reject_finite_output_against_non_finite_reference(
    monkeypatch, ref_val, expect_inf
):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    cfg = ResolvedEvalConfig()
    sol = torch.zeros(4)
    ref = torch.full((4,), ref_val)
    check = math.isinf if expect_inf else math.isnan

    for evaluator in (DefaultEvaluator, LowBitEvaluator):
        corr, eval_res = evaluator.check_correctness(
            _defn(torch.float32), _ValueRunnable(sol), [[sol]], [[ref]], cfg, "", "cpu"
        )
        assert eval_res is not None and eval_res.status == EvaluationStatus.INCORRECT_NUMERICAL
        assert corr is not None
        assert check(corr.max_absolute_error) and check(corr.max_relative_error)

    dsa_corr, dsa_eval = DsaSparseAttentionEvaluator.check_correctness(
        _defn(torch.float32, outputs=("output", "lse")),
        _ValueRunnable((sol, sol)),
        [[sol]],
        [[sol, ref]],
        cfg,
        "",
        "cpu",
    )
    assert dsa_eval is not None and dsa_eval.status == EvaluationStatus.INCORRECT_NUMERICAL
    assert dsa_corr is not None and check(dsa_corr.max_relative_error)
    assert _timed_output_mismatch(_defn(torch.float32), [sol], [ref], cfg) is not None


@pytest.mark.parametrize(
    "dtype, bad_val, expect_inf",
    [(torch.float8_e4m3fn, float("nan"), False), (torch.float8_e5m2, float("inf"), True)],
)
def test_evaluators_fall_back_to_float32_when_native_non_finite_unimplemented(
    monkeypatch, dtype, bad_val, expect_inf
):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)

    def _unsupported_for_dtype(orig_fn):
        def _wrapped(t):
            if t.dtype == dtype:
                raise NotImplementedError(f"unsupported for {dtype}")
            return orig_fn(t)

        return _wrapped

    monkeypatch.setattr(torch, "isinf", _unsupported_for_dtype(torch.isinf))
    monkeypatch.setattr(torch, "isnan", _unsupported_for_dtype(torch.isnan))

    ref = torch.ones(100).to(dtype)
    sol = torch.ones(100)
    sol[0] = bad_val
    sol = sol.to(dtype)
    cfg = ResolvedEvalConfig()
    check = math.isinf if expect_inf else math.isnan

    for evaluator in (DefaultEvaluator, LowBitEvaluator):
        corr, eval_res = evaluator.check_correctness(
            _defn(dtype), _ValueRunnable(sol), [[ref]], [[ref]], cfg, "", "cpu"
        )
        assert eval_res is not None and eval_res.status == EvaluationStatus.INCORRECT_NUMERICAL
        assert corr is not None
        assert check(corr.max_absolute_error) and check(corr.max_relative_error)
    assert _timed_output_mismatch(_defn(dtype), [sol], [ref], cfg) is not None


def test_find_non_finite_error_handles_non_float_and_packed_fp4():
    assert find_non_finite_error(torch.tensor([1, 2], dtype=torch.int32)) is None
    packed_fp4 = torch.zeros(4, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    assert find_non_finite_error(packed_fp4) is None
