from pathlib import Path
import json
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common.device.device import Device
from export.exporter.exporter import Exporter
from tests.test_wrapper import make_wrapper, torch_outputs

SIZE = (320, 256)


def run_onnx(path: Path, images: np.ndarray) -> dict[str, np.ndarray]:
    """Run an onnx file on onnxruntime and return its outputs by name."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [output.name for output in session.get_outputs()]
    return dict(zip(names, session.run(names, {"images": images})))


def max_difference(expected: dict[str, torch.Tensor], actual: dict[str, np.ndarray]) -> float:
    """Return the largest difference of the outputs of the same names."""
    assert list(expected) == list(actual)
    return max((expected[name] - torch.from_numpy(actual[name])).abs().max().item() for name in expected)


def main():
    """Export a detector with random weights to a fixed size, a dynamic size and a simplified onnx file, and compare each with the torch outputs.

    Usage: uv run python -m tests.test_exporter
    """
    print("exporting a detector to onnx five times, please wait...\n")
    wrapper = make_wrapper()
    exporter = Exporter(wrapper)
    width, height = SIZE
    rng = np.random.default_rng(0)

    with tempfile.TemporaryDirectory() as tmp:
        # fixed size with the defaults, in a directory that does not exist yet
        path = Path(tmp) / "model" / "fixed.onnx"
        images = rng.uniform(0, 255, (1, 3, height, width)).astype(np.float32)
        exporter.export(path, SIZE)
        model = onnx.load(str(path))
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        metadata = session.get_modelmeta().custom_metadata_map
        opset = {item.domain: item.version for item in model.opset_import}[""]
        outputs = torch_outputs(wrapper, images)
        diff = max_difference(outputs, run_onnx(path, images))
        shapes = [(name, tuple(o.shape)) for name, o in outputs.items()]
        print(f"fixed: {path.name} {path.stat().st_size / 1024:.0f} KB, opset {opset}, input {session.get_inputs()[0].shape}")
        print(f"  outputs {shapes}, max diff to torch {diff:.2e}")
        print(f"metadata: {metadata}")
        assert opset == 19 and session.get_inputs()[0].shape == [1, 3, height, width]
        assert set(metadata) == {"input", "image_size", "strides", "head"}
        assert metadata["image_size"] == json.dumps(SIZE) and metadata["strides"] == json.dumps(wrapper.detector.head.in_strides) and metadata["head"] == "BasicHead"
        assert diff < 1e-4

        # the wrapper is still in eval mode, which torch.onnx.export gives back
        assert not wrapper.training and not wrapper.detector.training

        # another opset
        path = Path(tmp) / "opset.onnx"
        exporter.export(path, SIZE, opset=17)
        opset = {item.domain: item.version for item in onnx.load(str(path)).opset_import}[""]
        print(f"\nopset 17: file opset {opset}")
        assert opset == 17

        # dynamic size, run at another batch size and another input size
        path = Path(tmp) / "dynamic.onnx"
        exporter.export(path, SIZE, dynamic=True)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        metadata = session.get_modelmeta().custom_metadata_map
        print(f"\ndynamic: {path.name} {path.stat().st_size / 1024:.0f} KB, input {session.get_inputs()[0].shape}, image_size {metadata['image_size']}")
        assert metadata["image_size"] == "dynamic"

        for batch, w, h in [(1, width, height), (2, 384, 288), (3, 192, 320)]:
            images = rng.uniform(0, 255, (batch, 3, h, w)).astype(np.float32)
            diff = max_difference(torch_outputs(wrapper, images), run_onnx(path, images))
            print(f"  batch {batch} size {w}x{h}: max diff to torch {diff:.2e}")
            assert diff < 1e-4

        # simplified
        path = Path(tmp) / "simplified.onnx"
        images = rng.uniform(0, 255, (1, 3, height, width)).astype(np.float32)
        exporter.export(path, SIZE, simplify=True)
        nodes = len(onnx.load(str(path)).graph.node)
        plain = len(onnx.load(str(Path(tmp) / "model" / "fixed.onnx")).graph.node)
        diff = max_difference(torch_outputs(wrapper, images), run_onnx(path, images))
        print(f"\nsimplified: {path.name} {nodes} nodes (plain {plain}), max diff to torch {diff:.2e}")
        assert nodes < plain and diff < 1e-4

        # a detector on the default device
        device = Device().torch_device
        on_device = make_wrapper(device)
        path = Path(tmp) / "device.onnx"
        Exporter(on_device).export(path, SIZE)
        diff = max_difference(torch_outputs(on_device, images), run_onnx(path, images))
        print(f"\ndevice {device}: max diff to torch {diff:.2e}")
        assert diff < 1e-4

    print("\nall checks passed")


if __name__ == "__main__":
    main()
