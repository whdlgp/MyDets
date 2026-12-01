import numpy as np
import torch

from engine.common.device import Device
from engine.export.wrapper import ExportWrapper
from engine.models.builder import Builder
from tests.engine.training.trainer import CONFIG, MEAN, STD


def make_wrapper(device: torch.device = torch.device("cpu")) -> ExportWrapper:
    """Build a wrapper of a detector with random weights, which is in train mode before the wrapper."""
    torch.manual_seed(0)
    detector = Builder().build(CONFIG["model"], 3).to(device).train()
    return ExportWrapper(detector, MEAN, STD)


def torch_outputs(wrapper: ExportWrapper, images: np.ndarray) -> dict[str, torch.Tensor]:
    """Run the wrapper on the images and return its outputs on the cpu."""
    with torch.no_grad():
        outputs = wrapper.outputs(torch.from_numpy(images).to(wrapper.mean.device))

    return {name: output.cpu() for name, output in outputs.items()}


def main():
    """Wrap a detector in train mode and check its eval mode, its normalization and its outputs on the cpu and the default device.

    Usage: uv run python -m tests.engine.export.wrapper
    """
    rng = np.random.default_rng(0)

    for device in dict.fromkeys([torch.device("cpu"), Device().torch_device]):
        wrapper = make_wrapper(device)
        detector = wrapper.detector
        images = rng.uniform(0, 255, (2, 3, 256, 320)).astype(np.float32)
        print(f"device {device}: wrapper in eval mode {not wrapper.training}, detector in eval mode {not detector.training}, mean on {wrapper.mean.device}")
        assert not wrapper.training and not detector.training
        assert wrapper.mean.device.type == device.type and wrapper.std.device.type == device.type
        assert wrapper.mean.shape == wrapper.std.shape == (1, 3, 1, 1)

        # the outputs are those of the detector on the normalized images
        mean = torch.tensor(MEAN).reshape(1, 3, 1, 1).to(device)
        std = torch.tensor(STD).reshape(1, 3, 1, 1).to(device)
        tensor = torch.from_numpy(images).to(device)

        with torch.no_grad():
            direct = detector((tensor / 255 - mean) / std)
            outputs = wrapper.outputs(tensor)
            as_tuple = wrapper(tensor)

        print(f"  input {tuple(tensor.shape)} range [{images.min():.1f}, {images.max():.1f}], outputs {[(name, tuple(o.shape)) for name, o in outputs.items()]}")
        assert list(outputs) == list(direct) and all(torch.equal(outputs[name], direct[name]) for name in direct)

        # forward gives the same values as a tuple in the order of the names
        assert isinstance(as_tuple, tuple) and all(torch.equal(a, b) for a, b in zip(as_tuple, outputs.values()))

        # the mean pixel is zero and the mean plus the standard deviation is one after the normalization
        for pixel, value in [(255 * np.array(MEAN), 0.0), (255 * (np.array(MEAN) + np.array(STD)), 1.0)]:
            flat = np.broadcast_to(pixel.astype(np.float32).reshape(1, 3, 1, 1), (1, 3, 64, 64)).copy()
            normalized = torch.full((1, 3, 64, 64), value, device=device)

            with torch.no_grad():
                result = wrapper.outputs(torch.from_numpy(flat).to(device))
                expected = detector(normalized)

            diff = max((result[name] - expected[name]).abs().max().item() for name in expected)
            print(f"  constant image of {pixel.round(2).tolist()} equals the detector input {value}: max diff {diff:.2e}")
            assert diff < 1e-5

    print("\nall checks passed")


if __name__ == "__main__":
    main()
