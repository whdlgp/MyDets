from collections.abc import Callable

from torch import Tensor, nn

from ..base import Neck


class BasicNeck(Neck):
    """1x1 convolution on each level, and the basic example of a neck."""

    def __init__(self, in_channels: list[int], in_strides: list[int], out_channels: int = 32, activation: Callable[..., nn.Module] = nn.ReLU) -> None:
        """Initialize the neck.

        Args:
            in_channels: channels of each input feature map.
            in_strides: stride of each input feature map.
            out_channels: channels of every output feature map. Defaults to 32.
            activation: function that creates the activation, such as an activation class. Defaults to nn.ReLU.
        """
        super().__init__(in_channels, in_strides)
        self.convs = nn.ModuleList([nn.Sequential(nn.Conv2d(channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), activation()) for channels in in_channels])
        self.out_channels = [out_channels] * len(in_channels)
        self.out_strides = list(in_strides)

    def forward(self, features: list[Tensor]) -> list[Tensor]:
        """Convert the channels of each level.

        Args:
            features: backbone feature maps, from high to low resolution.

        Returns:
            Feature maps with the same sizes and out_channels channels.
        """
        return [conv(feature) for conv, feature in zip(self.convs, features)]
