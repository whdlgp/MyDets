from pathlib import Path

import numpy as np
from torch import Tensor


class Inference:
    """Onnx model opened on onnxruntime."""

    path: Path
    image_size: tuple[int, int] | None

    def __init__(self, path: Path) -> None:
        """Initialize the inference, with image_size None when the input size is dynamic.

        Args:
            path: onnx file of the exporter.
        """
        ...

    def run(self, images: np.ndarray) -> dict[str, Tensor]:
        """Run the onnx model and return the raw head outputs by name.

        Args:
            images: RGB float32 of shape (batch, 3, height, width), with values in [0, 255].
        """
        ...
