from collections.abc import Iterable
from pathlib import Path

import numpy as np
import onnx
import onnxruntime.quantization as ortq
from onnxruntime.transformers.float16 import convert_float_to_float16


class CalibrationImages(ortq.CalibrationDataReader):
    """Read inputs of an onnx model for the calibration of a static quantization."""

    def __init__(self, images: Iterable[np.ndarray]) -> None:
        """Initialize the reader.

        Args:
            images: inputs of the onnx model, iterated again for each pass.
        """
        self.images = images
        self.iterator = iter(images)

    def get_next(self) -> dict | None:
        """Return the next input, or None when all inputs were read."""
        image = next(self.iterator, None)
        return None if image is None else {"images": image}

    def rewind(self) -> None:
        """Start reading the inputs again."""
        self.iterator = iter(self.images)


class Quantizer:
    """Convert onnx files to fp16 or int8."""

    def __init__(self, per_channel: bool = False, reduce_range: bool = False) -> None:
        """Initialize the quantizer.

        Args:
            per_channel: quantize each channel of the int8 weights on its own. Defaults to False.
            reduce_range: use 7 bits for the int8 weights, for old cpus. Defaults to False.
        """
        self.per_channel = per_channel
        self.reduce_range = reduce_range

    def fp16(self, path: Path, output_path: Path) -> None:
        """Convert an onnx file to fp16 and save it.

        Args:
            path: onnx file to convert.
            output_path: onnx file to save.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        model = convert_float_to_float16(onnx.load(path), keep_io_types=True)
        onnx.save(model, output_path)

    def int8_dynamic(self, path: Path, output_path: Path) -> None:
        """Convert an onnx file to int8, quantizing the activations at run time.

        Args:
            path: onnx file to convert.
            output_path: onnx file to save.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ortq.quantize_dynamic(
            path, output_path,
            per_channel=self.per_channel, reduce_range=self.reduce_range, weight_type=ortq.QuantType.QInt8
        )

    def int8_static(self, path: Path, output_path: Path, images: Iterable[np.ndarray]) -> None:
        """Convert an onnx file to int8, quantizing the activations with calibration images.

        Args:
            path: onnx file to convert.
            output_path: onnx file to save.
            images: RGB float32 of shape (1, 3, height, width) with values in [0, 255], iterated again for each pass.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ortq.quantize_static(
            path, output_path, CalibrationImages(images), quant_format=ortq.QuantFormat.QDQ, activation_type=ortq.QuantType.QUInt8, weight_type=ortq.QuantType.QInt8,
            calibrate_method=ortq.CalibrationMethod.MinMax, per_channel=self.per_channel, reduce_range=self.reduce_range, calibration_providers=["CPUExecutionProvider"]
        )
