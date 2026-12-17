"""Specification for workloads, which defines the input tensors for a kernel."""

from typing import Any, Dict, Literal, Optional, Union

from pydantic import Field, model_validator

from .utils import BaseModelWithDocstrings, NonEmptyString, NonNegativeInt


class RandomInput(BaseModelWithDocstrings):
    """Random input generation descriptor.

    Represents a specification for generating random tensor input data
    during workload execution and benchmarking.
    """

    type: Literal["random"] = "random"
    """The input type identifier for random data generation."""

    distribution: Literal["default", "normal", "uniform"] = "default"
    """Optional distribution; default preserves the original dtype-specific generator."""
    mean: float = Field(default=0.0, allow_inf_nan=False)
    std: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    low: float = Field(default=0.0, allow_inf_nan=False)
    high: float = Field(default=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_distribution(self):
        if self.distribution == "uniform" and self.high <= self.low:
            raise ValueError("uniform random inputs require high > low")
        return self


class ScalarInput(BaseModelWithDocstrings):
    """Scalar literal input specification.

    Represents a scalar value (integer, float, or boolean) that will be
    used as a direct input parameter to the computational workload.
    """

    type: Literal["scalar"] = "scalar"
    """The input type identifier for scalar values."""
    value: Union[int, float, bool]
    """The scalar value to be used as input. Must be int, float, or bool."""


class SafetensorsInput(BaseModelWithDocstrings):
    """Input specification for data loaded from safetensors files.

    Represents tensor data that will be loaded from a safetensors file
    using a specific tensor key within that file.
    """

    type: Literal["safetensors"] = "safetensors"
    """The input type identifier for safetensors data."""
    path: NonEmptyString
    """Path to the safetensors file containing the tensor data. The path is relative to the root
    path of the TraceSet."""
    tensor_key: NonEmptyString
    """Key identifier for the specific tensor within the safetensors file."""


class GeneratedInput(BaseModelWithDocstrings):
    """Input produced by a registered generator at evaluation time.

    Some inputs must be generated together, e.g. FP8 data and the scale factors from the
    same quantization. Inputs that name the same ``generator`` with equal ``params`` share
    one generator call per trial, and each takes the generated tensor ``tensor_key``
    (default: the input's own name). Like ``RandomInput``, every trial gets fresh values,
    so no blob or stored output is needed.
    """

    type: Literal["generated"] = "generated"
    """The input type identifier for generated data."""
    generator: NonEmptyString
    """Name of a generator in ``flashinfer_bench.bench.input_generators``."""
    params: Dict[str, Any] = Field(default_factory=dict)
    """Generator-specific parameters (JSON values)."""
    tensor_key: Optional[NonEmptyString] = None
    """Key of the generated tensor this input takes; defaults to the input name."""


InputSpec = Union[RandomInput, SafetensorsInput, ScalarInput, GeneratedInput]
"""Union type representing all possible input specification types."""


class Workload(BaseModelWithDocstrings):
    """Concrete workload configuration for benchmarking.

    Defines a specific instance of a computational workload with concrete
    values for all variable axes and specifications for all input data.
    This represents an executable configuration that can be benchmarked.
    """

    axes: Dict[str, NonNegativeInt]
    """Dictionary mapping axis names to their concrete integer values. All values must be
    positive."""
    inputs: Dict[str, InputSpec]
    """Dictionary mapping input names to their data specifications."""
    uuid: NonEmptyString
    """Unique identifier for this specific workload configuration."""
    outputs: Optional[Dict[str, SafetensorsInput]] = None
    """Optional dictionary mapping output names to safetensors specifications. When provided,
    these stored reference outputs can be used in place of running the live baseline (selected
    via the per-request ``run_baseline=False`` flag on ``/evaluate``)."""
