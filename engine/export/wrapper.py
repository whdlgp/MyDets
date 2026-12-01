import torch
from torch import Tensor, nn

from engine.models.base import Detector


class ExportWrapper(nn.Module):
    """Detector for the export, with the input normalization inside."""

    def __init__(self, detector: Detector, mean: tuple[float, float, float], std: tuple[float, float, float]) -> None:
        """Initialize the wrapper.

        Args:
            detector: detector with its weights loaded, which the wrapper puts in eval mode.
            mean: mean of each RGB channel, for pixel values in [0, 1].
            std: standard deviation of each RGB channel, for pixel values in [0, 1].
        """
        super().__init__()
        self.detector = detector
        self.register_buffer("mean", torch.tensor(mean).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).reshape(1, 3, 1, 1))

        # the wrapper on the device of the detector, in eval mode that torch.onnx.export gives back
        self.to(next(detector.parameters()).device).eval()

    def outputs(self, images: Tensor) -> dict[str, Tensor]:
        """Return the raw head outputs by name."""
        return self.detector((images / 255 - self.mean) / self.std)

    def forward(self, images: Tensor) -> tuple[Tensor, ...]:
        """Return the raw head outputs in the order of outputs."""
        return tuple(self.outputs(images).values())
