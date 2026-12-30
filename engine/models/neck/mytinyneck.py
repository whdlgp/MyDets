# based on: head convolutions of MyTinyDetector
# differences:
#   - norm: none (default), ln, gn or bn (original none)
#   - stride of the second conv: 2 (default) or 1 (original 2)

from collections.abc import Callable

from torch import Tensor, nn
from torchvision.ops import DropBlock2d

from ..base import Neck


class LayerNorm(nn.LayerNorm):
    """Layer norm over the channels of each position of a feature map."""

    def forward(self, x: Tensor) -> Tensor:
        """Normalize the channels.

        Args:
            x: input of shape (B, C, H, W).

        Returns:
            Output of shape (B, C, H, W).
        """
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def make_norm(norm: str, channels: int) -> nn.Module:
    """Create a normalization layer.

    Args:
        norm: "none" for no normalization, "ln" for layer norm over the channels, "gn" for group norm with 16 groups, or "bn" for batch norm.
        channels: number of channels.

    Returns:
        The normalization layer.
    """
    if norm == "none":
        return nn.Identity()

    if norm == "ln":
        return LayerNorm(channels, eps=1e-6)

    if norm == "gn":
        return nn.GroupNorm(16, channels)

    if norm == "bn":
        return nn.BatchNorm2d(channels)

    raise ValueError(f"unknown norm {norm}, expected none, ln, gn or bn")


class MyTinyNeck(Neck):
    """Two 3x3 convolutions with a DropBlock between them, on the lowest resolution feature map only."""

    def __init__(
        self, in_channels: list[int], in_strides: list[int],
        out_channels: int = 256, stride: int = 2, drop_probability: float = 0.1, drop_size: int = 3, norm: str = "none",
        activation: Callable[..., nn.Module] = nn.ReLU
    ) -> None:
        """Initialize the neck.

        Args:
            in_channels: channels of each input feature map.
            in_strides: stride of each input feature map.
            out_channels: channels of the output feature map. Defaults to 256.
            stride: stride of the second convolution, 2 to halve the resolution or 1 to keep it. Defaults to 2.
            drop_probability: probability of dropping a position in training. Defaults to 0.1.
            drop_size: side of the dropped blocks. Defaults to 3.
            norm: "none", "ln", "gn" or "bn", where gn needs out_channels divisible by 16. Defaults to "none".
            activation: function that creates the activation, such as an activation class. Defaults to nn.ReLU.
        """
        super().__init__(in_channels, in_strides)
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels[-1], out_channels, 3, padding=1),
            make_norm(norm, out_channels),
            activation(),
            DropBlock2d(drop_probability, drop_size),
            nn.Conv2d(out_channels, out_channels, 3, stride, 1),
            make_norm(norm, out_channels),
            activation()
        )
        self.out_channels = [out_channels]
        self.out_strides = [stride * in_strides[-1]]

    def forward(self, features: list[Tensor]) -> list[Tensor]:
        """Convert the last feature map.

        Args:
            features: backbone feature maps, from high to low resolution.

        Returns:
            A single feature map.
        """
        return [self.layers(features[-1])]
