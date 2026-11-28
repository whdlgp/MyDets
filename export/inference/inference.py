from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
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
        self.path = path
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.output_names = [output.name for output in self.session.get_outputs()]

        # the input size, which is a name when it is dynamic
        _, _, height, width = self.session.get_inputs()[0].shape
        self.image_size = None if isinstance(height, str) else (width, height)

    def run(self, images: np.ndarray) -> dict[str, Tensor]:
        """Run the onnx model and return the raw head outputs by name.

        Args:
            images: RGB float32 of shape (batch, 3, height, width), with values in [0, 255].
        """
        outputs = self.session.run(self.output_names, {"images": images})
        return {name: torch.from_numpy(output) for name, output in zip(self.output_names, outputs)}
