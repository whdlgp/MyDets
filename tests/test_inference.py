from pathlib import Path
import tempfile

import numpy as np
import torch

from export.exporter.exporter import Exporter
from export.inference.inference import Inference
from tests.test_exporter import SIZE
from tests.test_wrapper import make_wrapper, torch_outputs


def max_difference(expected: dict[str, torch.Tensor], actual: dict[str, torch.Tensor]) -> float:
    """Return the largest difference of the outputs of the same names."""
    assert list(expected) == list(actual)
    return max((expected[name] - actual[name]).abs().max().item() for name in expected)


def main():
    """Open a fixed size and a dynamic size onnx model and compare its outputs with the torch outputs.

    Usage: uv run python -m tests.test_inference
    """
    print("exporting a detector to onnx twice, please wait...\n")
    wrapper = make_wrapper()
    exporter = Exporter(wrapper)
    width, height = SIZE
    rng = np.random.default_rng(0)

    with tempfile.TemporaryDirectory() as tmp:
        # fixed size
        path = Path(tmp) / "fixed.onnx"
        exporter.export(path, SIZE)
        fixed = Inference(path)
        images = rng.uniform(0, 255, (1, 3, height, width)).astype(np.float32)
        outputs = fixed.run(images)
        diff = max_difference(torch_outputs(wrapper, images), outputs)
        print(f"fixed: image_size {fixed.image_size}, input {images.shape} -> outputs {[(name, tuple(o.shape)) for name, o in outputs.items()]}, max diff to torch {diff:.2e}")
        assert fixed.path == path and fixed.image_size == SIZE and diff < 1e-4
        assert all(isinstance(o, torch.Tensor) and o.dtype == torch.float32 for o in outputs.values())

        # the same model on the same images gives the same outputs
        assert all(torch.equal(outputs[name], fixed.run(images)[name]) for name in outputs)

        # a fixed size input takes only its size
        try:
            fixed.run(rng.uniform(0, 255, (1, 3, 128, 128)).astype(np.float32))
        except Exception as error:
            print(f"  input of another size: {type(error).__name__}")
        else:
            raise AssertionError("a fixed size onnx model took another input size")

        # dynamic size
        path = Path(tmp) / "dynamic.onnx"
        exporter.export(path, SIZE, dynamic=True)
        dynamic = Inference(path)
        print(f"\ndynamic: image_size {dynamic.image_size}")
        assert dynamic.image_size is None

        for batch, w, h in [(1, width, height), (2, 384, 288), (3, 192, 320)]:
            images = rng.uniform(0, 255, (batch, 3, h, w)).astype(np.float32)
            outputs = dynamic.run(images)
            diff = max_difference(torch_outputs(wrapper, images), outputs)
            print(f"  batch {batch} size {w}x{h}: scores {tuple(outputs['scores'].shape)}, max diff to torch {diff:.2e}")
            assert outputs["scores"].shape[0] == batch and diff < 1e-4

    print("\nall checks passed")


if __name__ == "__main__":
    main()
