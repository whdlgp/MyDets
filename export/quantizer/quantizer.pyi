from collections.abc import Iterable
from pathlib import Path

import numpy as np


class Quantizer:
    """Convert onnx files to fp16 or int8."""

    def __init__(self, per_channel: bool = ..., reduce_range: bool = ...) -> None:
        """Initialize the quantizer.

        Args:
            per_channel: quantize each channel of the int8 weights on its own. Defaults to False.
            reduce_range: use 7 bits for the int8 weights, for old cpus. Defaults to False.
        """
        ...

    def fp16(self, path: Path, output_path: Path) -> None:
        """Convert an onnx file to fp16 and save it.

        Args:
            path: onnx file to convert.
            output_path: onnx file to save.
        """
        ...

    def int8_dynamic(self, path: Path, output_path: Path) -> None:
        """Convert an onnx file to int8, quantizing the activations at run time.

        Args:
            path: onnx file to convert.
            output_path: onnx file to save.
        """
        ...

    def int8_static(self, path: Path, output_path: Path, images: Iterable[np.ndarray]) -> None:
        """Convert an onnx file to int8, quantizing the activations with calibration images.

        Args:
            path: onnx file to convert.
            output_path: onnx file to save.
            images: RGB float32 of shape (1, 3, height, width) with values in [0, 255], iterated again for each pass.
        """
        ...
