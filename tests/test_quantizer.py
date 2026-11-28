from pathlib import Path
import tempfile

import cv2
import numpy as np

from common.data.dataset import DetectionDataset
from export.exporter.exporter import Exporter
from export.inference.inference import Inference
from export.quantizer.quantizer import Quantizer
from tests.fake_dataset import make_dataset
from tests.test_exporter import SIZE
from tests.test_wrapper import make_wrapper

COUNT = 10
TOLERANCES = {"fp16": 0.001, "int8_dynamic": 0.01, "int8_static": 0.01}


class CountedImages:
    """Images that count the images read and the passes started."""

    def __init__(self, images: list[np.ndarray]) -> None:
        self.images = images
        self.read = 0
        self.passes = 0

    def __iter__(self):
        self.passes += 1

        for image in self.images:
            self.read += 1
            yield image


def to_input(image: np.ndarray) -> np.ndarray:
    """Resize a BGR image to the size of the test and convert it to the input of the onnx model."""
    resized = cv2.resize(image, SIZE)
    rgb = resized[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(rgb[None], dtype=np.float32)


def main():
    """Convert an onnx model to fp16, dynamic int8 and static int8, then run each result on the same input as the original.

    Usage: uv run python -m tests.test_quantizer
    """
    print("exporting a detector to onnx and converting it, please wait...\n")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "fake"
        make_dataset(root)
        dataset = DetectionDataset(root / "val")
        images = CountedImages([to_input(dataset[i][0]) for i in range(COUNT)])

        path = Path(tmp) / "model.onnx"
        Exporter(make_wrapper()).export(path, SIZE)
        original = Inference(path)
        expected = original.run(images.images[0])
        print(f"original: {path.stat().st_size / 1024:.0f} KB, input {images.images[0].shape}, outputs {[(name, tuple(o.shape)) for name, o in expected.items()]}")

        # each conversion into a directory that does not exist yet
        quantizer = Quantizer()
        converters = {
            "fp16": lambda output_path: quantizer.fp16(path, output_path),
            "int8_dynamic": lambda output_path: quantizer.int8_dynamic(path, output_path),
            "int8_static": lambda output_path: quantizer.int8_static(path, output_path, images)
        }

        for name, convert in converters.items():
            output_path = Path(tmp) / name / "model.onnx"
            convert(output_path)

            # the result opens, takes the same input and gives the same outputs within the precision of the mode
            converted = Inference(output_path)
            outputs = converted.run(images.images[0])
            diff = max((outputs[key] - expected[key]).abs().max().item() for key in expected)
            size, before = output_path.stat().st_size, path.stat().st_size
            print(f"{name}: {size / 1024:.0f} KB ({size / before:.0%}), input size {converted.image_size}, max diff to original {diff:.2e}")
            assert list(outputs) == list(expected) and all(outputs[key].shape == expected[key].shape for key in expected)
            assert converted.image_size == SIZE and diff < TOLERANCES[name]

            if name != "int8_static":
                assert size < before

        print(f"\nstatic calibration read {images.read} images in {images.passes} pass(es)")
        assert images.read >= COUNT and images.passes >= 1

        # per channel and reduced range are passed on
        output_path = Path(tmp) / "channel" / "model.onnx"
        Quantizer(True, True).int8_dynamic(path, output_path)
        print(f"per_channel and reduce_range: {output_path.stat().st_size / 1024:.0f} KB")
        assert output_path.exists()

    print("\nall checks passed")


if __name__ == "__main__":
    main()
