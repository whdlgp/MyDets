from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor

from export.common.wrapper import ExportWrapper
from export.inference.inference import Inference


@dataclass
class VerifyOutput:
    """Comparison of one raw output.

    Attributes:
        failures: (index, torch value, onnx value, diff, tolerance) of each failed value.
    """
    shape: tuple[int, ...]
    max_diff: float
    mean_diff: float
    total: int
    failures: list[tuple[tuple[int, ...], float, float, float, float]]
    allclose: bool


def compare_output(expected: Tensor, actual: Tensor, absolute_tolerance: float, relative_tolerance: float) -> VerifyOutput:
    """Compare a raw output of the torch model with the one of the onnx model.

    Args:
        expected: output of the torch model.
        actual: output of the onnx model.
        absolute_tolerance: allowed difference of a value.
        relative_tolerance: allowed difference in proportion to the onnx value.

    Returns:
        Comparison, with an infinite difference when the shapes differ.
    """
    if expected.shape != actual.shape:
        return VerifyOutput(tuple(actual.shape), math.inf, math.inf, expected.numel(), [], False)

    expected, actual = expected.double(), actual.double()
    diff = (expected - actual).abs()
    tolerance = absolute_tolerance + relative_tolerance * actual.abs()
    failures = []

    for index in (diff > tolerance).nonzero().tolist():
        place = tuple(index)
        failures.append((place, expected[place].item(), actual[place].item(), diff[place].item(), tolerance[place].item()))

    # an empty output has no max
    max_diff = diff.max().item() if diff.numel() else 0.0
    mean_diff = diff.mean().item() if diff.numel() else 0.0
    allclose = torch.allclose(expected, actual, relative_tolerance, absolute_tolerance)
    return VerifyOutput(tuple(actual.shape), max_diff, mean_diff, diff.numel(), failures, allclose)


class Verifier:
    """Compare the raw outputs of a torch model and its onnx model."""

    def __init__(self, torch_model: ExportWrapper, onnx_model: Inference, absolute_tolerance: float = 0.0001, relative_tolerance: float = 0.001) -> None:
        """Initialize the verifier.

        Args:
            torch_model: torch model to compare, with the input normalization inside.
            onnx_model: onnx model to compare, opened on onnxruntime.
            absolute_tolerance: allowed difference of a value. Defaults to 0.0001.
            relative_tolerance: allowed difference in proportion to the onnx value. Defaults to 0.001.
        """
        self.torch_model = torch_model
        self.onnx_model = onnx_model
        self.absolute_tolerance = absolute_tolerance
        self.relative_tolerance = relative_tolerance

    def compare(self, images: np.ndarray) -> dict[str, VerifyOutput]:
        """Compare each raw output of the torch model and the onnx model, by output name.

        A value fails when |diff| > absolute + relative * |onnx|.

        Args:
            images: RGB float32 of shape (batch, 3, height, width), with values in [0, 255].
        """
        # the outputs of both models
        tensor = torch.from_numpy(images).to(self.torch_model.mean.device)

        with torch.no_grad():
            torch_outputs = self.torch_model.outputs(tensor)

        onnx_outputs = self.onnx_model.run(images)

        # each output by name
        results = {}

        for name, output in torch_outputs.items():
            results[name] = compare_output(output.cpu(), onnx_outputs[name], self.absolute_tolerance, self.relative_tolerance)

        return results
