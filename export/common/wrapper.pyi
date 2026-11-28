from torch import Tensor, nn

from common.models.base import Detector


class ExportWrapper(nn.Module):
    """Detector for the export, with the input normalization inside."""

    def __init__(self, detector: Detector, mean: tuple[float, float, float], std: tuple[float, float, float]) -> None:
        """Initialize the wrapper.

        Args:
            detector: detector with its weights loaded, which the wrapper puts in eval mode.
            mean: mean of each RGB channel, for pixel values in [0, 1].
            std: standard deviation of each RGB channel, for pixel values in [0, 1].
        """
        ...

    def outputs(self, images: Tensor) -> dict[str, Tensor]:
        """Return the raw head outputs by name."""
        ...

    def forward(self, images: Tensor) -> tuple[Tensor, ...]:
        """Return the raw head outputs in the order of outputs."""
        ...
