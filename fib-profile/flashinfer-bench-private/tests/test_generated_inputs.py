"""GeneratedInput plumbing: parsing, one call per generator group, tensor_key, validation."""

import pytest
import torch

from flashinfer_bench.bench import input_generators as ig
from flashinfer_bench.bench.utils import gen_inputs
from flashinfer_bench.data import Definition, GeneratedInput, Workload

DEFN = Definition.model_validate({
    "name": "toy_scaled_gemm",
    "op_type": "gemm",
    "axes": {"m": {"type": "var"}, "k": {"type": "const", "value": 8}},
    "inputs": {
        "X": {"dtype": "float32", "shape": ["m", "k"]},
        "S": {"dtype": "float32", "shape": ["m"]},
        "Y": {"dtype": "float32", "shape": ["m", "k"]},
    },
    "outputs": {"O": {"dtype": "float32", "shape": ["m", "k"]}},
    "reference": "def run(X, S, Y):\n    return X * S[:, None] + Y\n",
})

CALLS = []


@ig.register_input_generator("toy_pair")
def _toy_pair(workload, device, params):
    CALLS.append(dict(params))
    m, k = workload.axes["m"], workload.axes["k"]
    x = torch.randn(m, k, device=device, generator=ig._make_generator(device, params))
    return {"X": x, "S": x.abs().amax(dim=1), "bad_shape": torch.zeros(3)}


def make_workload(inputs):
    return Workload.model_validate({"uuid": "u", "axes": {"m": 4, "k": 8}, "inputs": inputs})


def gen(params=None, **extra):
    spec = {"type": "generated", "generator": "toy_pair", "params": params or {}}
    spec.update(extra)
    return spec


def test_parse():
    wl = make_workload({"X": gen(), "S": gen(), "Y": {"type": "random"}})
    assert isinstance(wl.inputs["X"], GeneratedInput)
    assert wl.inputs["X"].tensor_key is None


def test_one_call_per_group_and_coupled_values():
    CALLS.clear()
    wl = make_workload({"X": gen(), "S": gen(), "Y": {"type": "random"}})
    x, s, y = gen_inputs(DEFN, wl, "cpu")
    assert len(CALLS) == 1  # X and S share one call
    assert torch.equal(s, x.abs().amax(dim=1))  # and come from the same draw
    assert y.shape == (4, 8)


def test_fresh_values_unless_seeded():
    wl = make_workload({"X": gen(), "S": gen()})
    assert not torch.equal(gen_inputs(DEFN, wl, "cpu")[0], gen_inputs(DEFN, wl, "cpu")[0])
    wl = make_workload({"X": gen({"seed": 7}), "S": gen({"seed": 7})})
    assert torch.equal(gen_inputs(DEFN, wl, "cpu")[0], gen_inputs(DEFN, wl, "cpu")[0])


def test_different_params_are_separate_groups():
    CALLS.clear()
    wl = make_workload({"X": gen({"seed": 1}), "S": gen({"seed": 2})})
    gen_inputs(DEFN, wl, "cpu")
    assert len(CALLS) == 2


def test_tensor_key_and_validation():
    wl = make_workload({"X": gen(), "S": gen(tensor_key="bad_shape")})
    with pytest.raises(ValueError, match="needs"):
        gen_inputs(DEFN, wl, "cpu")
    wl = make_workload({"X": gen(), "S": gen(tensor_key="missing")})
    with pytest.raises(ValueError, match="not 'missing'"):
        gen_inputs(DEFN, wl, "cpu")
    wl = make_workload({"X": {"type": "generated", "generator": "nope"}})
    with pytest.raises(ValueError, match="Unknown input generator"):
        gen_inputs(DEFN, wl, "cpu")
