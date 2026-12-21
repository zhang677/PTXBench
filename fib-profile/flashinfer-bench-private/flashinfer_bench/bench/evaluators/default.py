"""Default evaluator for general kernel correctness and performance."""

import sys
import traceback
import uuid
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch

from flashinfer_bench.bench.config import ResolvedEvalConfig
from flashinfer_bench.bench.evaluators.evaluator import Evaluator
from flashinfer_bench.bench.runner.runner import BaselineHandle, DeviceBaseline
from flashinfer_bench.bench.timing import time_runnable, time_runnable_rotating
from flashinfer_bench.bench.utils import (
    compute_error_stats,
    gen_inputs,
    load_safetensors,
    load_safetensors_outputs,
    make_eval,
)
from flashinfer_bench.compile import BuilderRegistry, Runnable
from flashinfer_bench.data import (
    Correctness,
    Definition,
    Evaluation,
    EvaluationStatus,
    Performance,
    Workload,
)

from .utils import allocate_outputs, normalize_result


class DefaultEvaluator(Evaluator):
    @classmethod
    def can_evaluate(cls, definition: Definition) -> bool:
        return True

    @classmethod
    def build_baseline(
        cls,
        definition: Definition,
        workload: Workload,
        cfg: ResolvedEvalConfig,
        device: str,
        trace_set_root: Optional[Path] = None,
    ) -> DeviceBaseline:
        loaded_safe_tensors = (
            load_safetensors(definition, workload, trace_set_root)
            if any(d.type == "safetensors" for d in workload.inputs.values())
            else {}
        )

        inputs: List[List[Any]] = []
        outputs: List[List[torch.Tensor]] = []

        if not cfg.run_baseline:
            stored_outputs_cpu = load_safetensors_outputs(definition, workload, trace_set_root)
            dev = torch.device(device)
            stored_outputs = [
                stored_outputs_cpu[name].to(device=dev) for name in definition.outputs.keys()
            ]
            for _ in range(cfg.num_trials):
                inp = gen_inputs(
                    definition, workload, device=device, safe_tensors=loaded_safe_tensors
                )
                inputs.append(inp)
                outputs.append([t.clone() for t in stored_outputs])

            handle = BaselineHandle(uuid.uuid4().hex)
            return DeviceBaseline(
                handle=handle,
                definition=definition,
                workload_uuid=workload.uuid,
                device=device,
                inputs=inputs,
                outputs=outputs,
                mean_latency_ms=0.0,
            )

        # Reference is always value-returning style
        ref_runnable = BuilderRegistry.get_instance().build_reference(definition)

        for _ in range(cfg.num_trials):
            inp = gen_inputs(definition, workload, device=device, safe_tensors=loaded_safe_tensors)
            inputs.append(inp)

            with torch.no_grad():
                result = ref_runnable(*inp)
            torch.cuda.synchronize(device)
            outputs.append(normalize_result(definition, result, device))

        if cfg.profile_baseline:
            latencies: List[float] = []
            for inp in inputs:
                ms = time_runnable(ref_runnable, inp, cfg.warmup_runs, cfg.iterations, device)
                latencies.append(ms)

            mean_latency_ms = sum(latencies) / float(len(latencies))
        else:
            mean_latency_ms = 0.0

        handle = BaselineHandle(uuid.uuid4().hex)

        return DeviceBaseline(
            handle=handle,
            definition=definition,
            workload_uuid=workload.uuid,
            device=device,
            inputs=inputs,
            outputs=outputs,
            mean_latency_ms=mean_latency_ms,
        )

    @classmethod
    def check_correctness(
        cls,
        definition: Definition,
        sol_runnable: Runnable,
        inputs: List[List[Any]],
        ref_outputs: List[List[torch.Tensor]],
        cfg: ResolvedEvalConfig,
        log_path: str,
        device: str,
    ) -> Tuple[Optional[Correctness], Optional[Evaluation]]:
        max_abs = 0.0
        max_rel = 0.0
        numerical_incorrect = False
        output_names = list(definition.outputs)
        per_output: dict[str, dict[str, Any]] = {}
        is_dps = sol_runnable.metadata.destination_passing_style

        for trial, inp in enumerate(inputs):
            try:
                if is_dps:
                    # DPS style: allocate outputs and call with them
                    out = allocate_outputs(definition, inp, device)
                    with torch.no_grad():
                        sol_runnable(*inp, *out)
                    torch.cuda.synchronize(device)
                else:
                    # Value-returning style: call and normalize result
                    with torch.no_grad():
                        result = sol_runnable(*inp)
                    torch.cuda.synchronize(device)
                    out = normalize_result(definition, result, device)
            except Exception:
                traceback.print_exc()
                return None, make_eval(
                    status=EvaluationStatus.RUNTIME_ERROR, device=device, log_path=log_path
                )

            ref_out = ref_outputs[trial]

            for output_name, sol_tensor, ref_tensor in zip(output_names, out, ref_out):
                # Shape validation
                if tuple(sol_tensor.shape) != tuple(ref_tensor.shape):
                    return None, make_eval(
                        status=EvaluationStatus.INCORRECT_SHAPE, device=device, log_path=log_path
                    )

                # Dtype validation
                if sol_tensor.dtype != ref_tensor.dtype:
                    return None, make_eval(
                        status=EvaluationStatus.INCORRECT_DTYPE, device=device, log_path=log_path
                    )

                # Non-finite values check. torch.isinf / torch.isnan are not
                # implemented for some low-bit dtypes (e.g. float8_e4m3fn);
                # skip the individual check that raises NotImplementedError
                # rather than failing the whole evaluation.
                non_finite_err_val = None
                try:
                    has_inf = torch.isinf(sol_tensor).any().item()
                except NotImplementedError:
                    has_inf = False
                if has_inf:
                    non_finite_err_val = float("inf")
                else:
                    try:
                        has_nan = torch.isnan(sol_tensor).any().item()
                    except NotImplementedError:
                        has_nan = False
                    if has_nan:
                        non_finite_err_val = float("nan")

                if non_finite_err_val is not None:
                    per_output[output_name] = {
                        "max_absolute_error": non_finite_err_val,
                        "max_relative_error": non_finite_err_val,
                        "min_matched_ratio": 0.0,
                        "passed": False,
                    }
                    correctness = Correctness(
                        max_relative_error=non_finite_err_val,
                        max_absolute_error=non_finite_err_val,
                        extra={"per_output": per_output},
                    )
                    return correctness, make_eval(
                        status=EvaluationStatus.INCORRECT_NUMERICAL,
                        device=device,
                        log_path=log_path,
                        correctness=correctness,
                    )

                # Compute error statistics
                abs_err, rel_err, exceeds_tol, matched_ratio = compute_error_stats(
                    sol_tensor, ref_tensor, cfg, output_name=output_name
                )
                output_metrics = per_output.setdefault(
                    output_name,
                    {
                        "max_absolute_error": 0.0,
                        "max_relative_error": 0.0,
                        "min_matched_ratio": 1.0,
                        "passed": True,
                    },
                )
                output_metrics["max_absolute_error"] = max(
                    output_metrics["max_absolute_error"], abs_err
                )
                output_metrics["max_relative_error"] = max(
                    output_metrics["max_relative_error"], rel_err
                )
                output_metrics["min_matched_ratio"] = min(
                    output_metrics["min_matched_ratio"], matched_ratio
                )
                output_metrics["passed"] = output_metrics["passed"] and not exceeds_tol

                if exceeds_tol:
                    numerical_incorrect = True

                max_abs = max(max_abs, abs_err)
                max_rel = max(max_rel, rel_err)

        correctness = Correctness(
            max_relative_error=max_rel, max_absolute_error=max_abs, extra={"per_output": per_output}
        )

        if numerical_incorrect:
            return correctness, make_eval(
                status=EvaluationStatus.INCORRECT_NUMERICAL,
                device=device,
                log_path=log_path,
                correctness=correctness,
            )

        return correctness, None

    @classmethod
    def eval_performance(
        cls,
        definition: Definition,
        sol_runnable: Runnable,
        inputs: List[List[Any]],
        ref_mean_latency_ms: float,
        cfg: ResolvedEvalConfig,
        log_path: str,
        device: str,
        ref_outputs: Optional[List[List[torch.Tensor]]] = None,
    ) -> Tuple[Performance, Optional[Evaluation]]:
        """Time the solution round-robin over the trial inputs.

        Rotating the trial input sets means no call repeats the previous call's
        inputs, so results cached from the previous call cannot be replayed. When
        ``ref_outputs`` is given and this evaluator uses the default correctness
        check, every call's output is also checked against the reference for its
        inputs, with DPS outputs poisoned beforehand, so a call that skips the
        computation is reported as INCORRECT_NUMERICAL.
        """
        is_dps = sol_runnable.metadata.destination_passing_style
        check = ref_outputs is not None and cls._checks_timed_outputs()
        # One output set shared by all trials: a call that leaves it untouched
        # keeps the poison rather than a previous call's result.
        output_tensors = allocate_outputs(definition, inputs[0], device) if is_dps else []
        arg_sets = [list(inp) + output_tensors for inp in inputs]

        def before_call(j: int) -> None:
            if check:
                _poison(output_tensors)

        def after_call(j: int, result: Any) -> None:
            if not check:
                return
            out = output_tensors if is_dps else normalize_result(definition, result, device)
            mismatch = _timed_output_mismatch(definition, out, ref_outputs[j], cfg)
            if mismatch is not None:
                raise mismatch

        try:
            sol_latencies = time_runnable_rotating(
                sol_runnable,
                arg_sets,
                cfg.warmup_runs,
                cfg.iterations,
                device,
                before_call=before_call,
                after_call=after_call,
            )
        except _TimedOutputMismatch as e:
            print(
                f"Output check during timing failed: {e}. The kernel passed the correctness "
                "check but returned a wrong result when called repeatedly with rotating "
                "inputs (e.g. it reused a result from a previous call).",
                file=sys.stderr,
            )
            correctness = Correctness(
                max_relative_error=e.max_rel,
                max_absolute_error=e.max_abs,
                extra={"timed_output_check": str(e)},
            )
            return None, make_eval(
                status=EvaluationStatus.INCORRECT_NUMERICAL,
                device=device,
                log_path=log_path,
                correctness=correctness,
            )
        except Exception:
            traceback.print_exc()
            return None, make_eval(
                status=EvaluationStatus.RUNTIME_ERROR, device=device, log_path=log_path
            )

        if not sol_latencies:
            print("Failed to collect solution latencies", file=sys.stderr)
            return None, make_eval(
                status=EvaluationStatus.RUNTIME_ERROR, device=device, log_path=log_path
            )

        sol_mean_latency_ms = sum(sol_latencies) / float(len(sol_latencies))
        performance = Performance(
            latency_ms=sol_mean_latency_ms,
            reference_latency_ms=ref_mean_latency_ms,
            speedup_factor=(ref_mean_latency_ms / sol_mean_latency_ms),
        )

        return performance, None

    @classmethod
    def _checks_timed_outputs(cls) -> bool:
        """Check timed outputs only where the default correctness criterion applies.

        Subclasses that override ``check_correctness`` (sampling, low-bit, DSA)
        judge outputs differently, so they get rotation without the output check.
        """
        return cls.check_correctness.__func__ is DefaultEvaluator.check_correctness.__func__


class _TimedOutputMismatch(Exception):
    """A timed call returned outputs that do not match the reference."""

    def __init__(self, message: str, max_abs: float, max_rel: float):
        super().__init__(message)
        self.max_abs = max_abs
        self.max_rel = max_rel


def _poison(tensors: List[torch.Tensor]) -> None:
    """Fill outputs with values a kernel that actually ran would overwrite."""
    for t in tensors:
        if t.dtype == torch.bool:
            t.fill_(True)
        elif t.is_floating_point() or t.is_complex():
            try:
                t.fill_(float("nan"))
            except (RuntimeError, NotImplementedError):
                t.fill_(torch.finfo(t.dtype).max)
        else:
            t.fill_(torch.iinfo(t.dtype).max)


def _timed_output_mismatch(
    definition: Definition,
    out: List[torch.Tensor],
    ref_out: List[torch.Tensor],
    cfg: ResolvedEvalConfig,
) -> Optional[_TimedOutputMismatch]:
    """Return why ``out`` fails the default correctness criterion, or None."""
    for name, sol, ref in zip(definition.outputs, out, ref_out):
        if tuple(sol.shape) != tuple(ref.shape) or sol.dtype != ref.dtype:
            return _TimedOutputMismatch(
                f"output '{name}' has shape/dtype {tuple(sol.shape)}/{sol.dtype}",
                float("nan"),
                float("nan"),
            )
        for non_finite, value in ((torch.isinf, float("inf")), (torch.isnan, float("nan"))):
            try:
                if non_finite(sol).any().item():
                    return _TimedOutputMismatch(
                        f"output '{name}' contains non-finite values", value, value
                    )
            except NotImplementedError:
                pass
        abs_err, rel_err, exceeds_tol, _ = compute_error_stats(sol, ref, cfg, output_name=name)
        if exceeds_tol:
            return _TimedOutputMismatch(
                f"output '{name}' max abs error {abs_err:.3g}, max rel error {rel_err:.3g}",
                abs_err,
                rel_err,
            )
    return None
