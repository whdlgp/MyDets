from pathlib import Path
import tempfile

import numpy as np
import torch

from export.exporter.exporter import Exporter
from export.inference.inference import Inference
from export.verifier.verifier import Verifier
from tests.test_exporter import SIZE
from tests.test_wrapper import make_wrapper, torch_outputs


class Tampered(Inference):
    """Onnx model whose outputs are changed on purpose."""

    def __init__(self, path: Path, change) -> None:
        super().__init__(path)
        self.change = change

    def run(self, images: np.ndarray) -> dict[str, torch.Tensor]:
        return self.change(super().run(images))


def show(results: dict) -> None:
    """Print the result of each output."""
    for name, r in results.items():
        print(f"  {name} {r.shape}: max diff {r.max_diff:.2e}, mean diff {r.mean_diff:.2e}, failed {len(r.failures)}/{r.total}, allclose {r.allclose}")


def main():
    """Compare an onnx export with the torch model of its wrapper, then onnx outputs changed on purpose.

    Usage: uv run python -m tests.test_verifier
    """
    print("exporting a detector to onnx, please wait...\n")
    wrapper = make_wrapper()
    width, height = SIZE
    images = np.random.default_rng(0).uniform(0, 255, (1, 3, height, width)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.onnx"
        Exporter(wrapper).export(path, SIZE)

        # an export against its torch model
        verifier = Verifier(wrapper, Inference(path))
        results = verifier.compare(images)
        print(f"export against the torch model, tolerance {verifier.absolute_tolerance} + {verifier.relative_tolerance} * |onnx|:")
        show(results)
        assert list(results) == list(torch_outputs(wrapper, images))
        assert all(r.allclose and not r.failures for r in results.values())

        # one value changed on purpose, which fails with its place and values
        index = (0, 2, 3, 4)

        def change_value(outputs: dict) -> dict:
            outputs["scores"][index] += 0.01
            return outputs

        results = Verifier(wrapper, Tampered(path, change_value)).compare(images)
        print("\none value of scores changed by 0.01:")
        show(results)
        place, torch_value, onnx_value, diff, tolerance = results["scores"].failures[0]
        print(f"  failure: index {place}, torch {torch_value:.6f}, onnx {onnx_value:.6f}, diff {diff:.6f}, tolerance {tolerance:.6f}")
        expected = torch_outputs(wrapper, images)
        assert len(results["scores"].failures) == 1 and place == index and not results["scores"].allclose
        assert abs(torch_value - expected["scores"][index].item()) < 1e-6 and abs(onnx_value - torch_value - 0.01) < 1e-5
        assert abs(diff - 0.01) < 1e-5 and diff > tolerance
        assert results["boxes"].allclose and not results["boxes"].failures

        # the limit is |diff| <= absolute + relative * |onnx|, here without the relative part
        def shift(amount: float):
            return lambda outputs: {name: output + amount for name, output in outputs.items()}

        inside = Verifier(wrapper, Tampered(path, shift(0.0009)), 0.001, 0.0).compare(images)
        outside = Verifier(wrapper, Tampered(path, shift(0.0015)), 0.001, 0.0).compare(images)
        passed = [r.allclose for r in inside.values()]
        failed = [(len(r.failures), r.total) for r in outside.values()]
        print(f"\nabsolute tolerance 0.001 without relative: values off by 0.0009 pass {passed}, off by 0.0015 fail {failed}")
        assert all(r.allclose for r in inside.values()) and all(not r.allclose and len(r.failures) == r.total for r in outside.values())

        # a looser verifier accepts the changed value
        loose = Verifier(wrapper, Tampered(path, change_value), 0.1, 0.0).compare(images)
        print(f"verifier with absolute tolerance 0.1: allclose {[r.allclose for r in loose.values()]}")
        assert all(r.allclose for r in loose.values())

        # a different shape
        shaped = Verifier(wrapper, Tampered(path, lambda outputs: {**outputs, "boxes": outputs["boxes"][:, :, :4]})).compare(images)
        print(f"\nboxes with another shape: shape {shaped['boxes'].shape}, max diff {shaped['boxes'].max_diff}, allclose {shaped['boxes'].allclose}")
        assert shaped["scores"].allclose and not shaped["boxes"].allclose and np.isinf(shaped["boxes"].max_diff) and not shaped["boxes"].failures

    print("\nall checks passed")


if __name__ == "__main__":
    main()
