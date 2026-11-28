from dataclasses import dataclass

import numpy as np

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


class Verifier:
    """Compare the raw outputs of a torch model and its onnx model."""

    def __init__(self, torch_model: ExportWrapper, onnx_model: Inference, absolute_tolerance: float = ..., relative_tolerance: float = ...) -> None:
        """Initialize the verifier.

        Args:
            torch_model: torch model to compare, with the input normalization inside.
            onnx_model: onnx model to compare, opened on onnxruntime.
            absolute_tolerance: allowed difference of a value. Defaults to 0.0001.
            relative_tolerance: allowed difference in proportion to the onnx value. Defaults to 0.001.
        """
        ...

    def compare(self, images: np.ndarray) -> dict[str, VerifyOutput]:
        """Compare each raw output of the torch model and the onnx model, by output name.

        A value fails when |diff| > absolute + relative * |onnx|.

        Args:
            images: RGB float32 of shape (batch, 3, height, width), with values in [0, 255].
        """
        ...
