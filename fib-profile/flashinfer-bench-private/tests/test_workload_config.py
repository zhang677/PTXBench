"""Workload-specific accuracy overrides must not leak across inputs."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flashinfer_bench.bench.config import BenchmarkConfig
from flashinfer_bench.bench.utils import compute_error_stats


SPIKY = "082481a9-4a67-5c62-8093-560bb80e4c24"
RANDN = "11bd51d8-1821-5e16-a119-095a19663c76"
CAUSAL_RANDN = "99fc7564-9812-5041-8d2b-a46f729fcb8d"


def definition(name="mha_bwd_d96"):
    return SimpleNamespace(name=name, op_type="attention", outputs=["dQ", "dK", "dV"])


def test_d96_only_relaxes_the_original_spiky_workload():
    cfg = BenchmarkConfig.from_yaml(str(Path(__file__).parents[1] / "acc_config.yaml"))
    reference = torch.zeros(1000)
    candidate = reference.clone()
    candidate[0] = 1
    for name, uid, relaxed in [
        ("mha_bwd_d96", SPIKY, True),
        ("mha_bwd_d96", RANDN, False),
        ("mha_bwd_d96", None, False),
        ("mha_bwd_d96_causal", CAUSAL_RANDN, False),
        ("mha_bwd_d96_causal", SPIKY, False),
    ]:
        resolved = cfg.resolve_eval_config(definition(name), workload_uuid=uid)
        for output in definition().outputs:
            _, _, rejected, ratio = compute_error_stats(candidate, reference, resolved, output)
            assert ratio == 0.999
            assert rejected == (not relaxed)
    candidate[1] = 1
    spiky = cfg.resolve_eval_config(definition(), workload_uuid=SPIKY)
    assert compute_error_stats(candidate, reference, spiky, "dQ")[2]


def test_workload_inherits_defaults_and_checks_output_names():
    cfg = BenchmarkConfig(
        op_type_config={"attention": {"iterations": 2}},
        definition_config={"mha_bwd_d96": {"atol": 0.02, "rtol": 0.03}},
        workload_config={"mha_bwd_d96": {
            "one": {"atol": 0.04},
            "bad": {"per_output_required_matched_ratio": {"typo": 0.99}},
        }},
    )
    result = cfg.resolve_eval_config(definition(), workload_uuid="one")
    assert (result.iterations, result.atol, result.rtol) == (2, 0.04, 0.03)
    assert cfg.resolve_eval_config(definition(), workload_uuid="two").atol == 0.02
    with pytest.raises(ValueError, match="typo"):
        cfg.resolve_eval_config(definition(), workload_uuid="bad")


@pytest.mark.parametrize(
    "name, uid, ratios",
    [
        (
            "gdn_bwd_qk8_v16_d128_k_last",
            "42bead90-d0a9-5d61-9298-039d4332434f",
            {"dk": 0.9998, "dg": 0.9998},
        ),
        (
            "kda_prefill_h96_d128_k_last",
            "98795012-0be6-57e8-9859-2a68491df00b",
            {"final_state": 0.99999},
        ),
        (
            "kda_prefill_h96_d128_k_last",
            "0951c7c9-9300-51fc-890a-57ea59697703",
            {"final_state": 0.99999},
        ),
        (
            "gdn_prefill_direct_gates_h96_d128_k_last",
            "2ed2bf38-1d1f-5766-a957-fa803024242f",
            {"new_state": 0.99999},
        ),
        (
            "gdn_bwd_h96_d128_k_last",
            "be87b4bc-8e7e-5b78-a246-7f0058bc2c58",
            {"dk": 0.999, "db": 0.999, "dg": 0.995},
        ),
    ],
)
def test_gdn_kda_accuracy_is_scoped_to_known_workloads(name, uid, ratios):
    cfg = BenchmarkConfig.from_yaml(str(Path(__file__).parents[1] / "acc_config.yaml"))
    task = SimpleNamespace(name=name, op_type=name.split("_")[0], outputs=list(ratios))
    resolved = cfg.resolve_eval_config(task, workload_uuid=uid)
    assert resolved.per_output_required_matched_ratio == ratios
    for other in (None, "unknown"):
        fallback = cfg.resolve_eval_config(task, workload_uuid=other)
        assert fallback.per_output_required_matched_ratio == {}
        assert fallback.required_matched_ratio in (None, 1.0)
