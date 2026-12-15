from collections.abc import Callable

from torch import Tensor, nn

from ..base import Backbone


class BasicBackbone(Backbone):
    """Plain convolution stages, each halving the resolution, and the basic example of a backbone."""

    def __init__(self, widths: tuple[int, ...] = (16, 32, 64, 128, 128), activation: Callable[..., nn.Module] = nn.ReLU) -> None:
        """Initialize the backbone.

        Args:
            widths: output channels of each stage, where every stage halves the resolution. Defaults to (16, 32, 64, 128, 128).
            activation: function that creates the activation, such as an activation class. Defaults to nn.ReLU.
        """
        super().__init__()
        layers = []
        channels = 3

        for width in widths:
            layers += [nn.Conv2d(channels, width, 3, 2, 1, bias=False), nn.BatchNorm2d(width), activation()]
            channels = width

        self.stages = nn.Sequential(*layers)
        self.out_channels = [widths[-1]]
        self.out_strides = [2 ** len(widths)]

    def forward(self, images: Tensor) -> list[Tensor]:
        """Extract the feature map of the last stage.

        Args:
            images: batch of images of shape (B, 3, H, W).

        Returns:
            Feature maps, only the last stage.
        """
        return [self.stages(images)]
