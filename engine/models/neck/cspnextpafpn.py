# based on: CSPNeXt-PAFPN (RTMDet)
# differences:
#   - upsample: to the size of the merged level (original 2x, the same when the sizes halve exactly)
#   - norm: bn (default) or gn

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..base import Neck


def make_norm(norm: str, channels: int) -> nn.Module:
    """Create a normalization layer.

    Args:
        norm: "bn" for batch norm, or "gn" for group norm with 16 groups.
        channels: number of channels.

    Returns:
        The normalization layer.
    """
    if norm == "gn":
        return nn.GroupNorm(16, channels)

    if norm == "bn":
        return nn.BatchNorm2d(channels)

    raise ValueError(f"unknown norm {norm}, expected gn or bn")


class ConvNormAct(nn.Sequential):
    """Convolution without bias, normalization and activation."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, groups: int = 1, norm: str = "bn",
        activation: Callable[..., nn.Module] = nn.SiLU
    ) -> None:
        """Initialize the layers.

        Args:
            in_channels: input channels.
            out_channels: output channels.
            kernel_size: kernel size of the convolution, padded by half of it.
            stride: stride of the convolution. Defaults to 1.
            groups: groups of the convolution, the input channels for a depthwise one. Defaults to 1.
            norm: "bn" or "gn". Defaults to "bn".
            activation: function that creates the activation, such as an activation class. Defaults to nn.SiLU.
        """
        conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, kernel_size // 2, groups=groups, bias=False)
        super().__init__(conv, make_norm(norm, out_channels), activation())


class CSPNeXtBlock(nn.Module):
    """3x3 convolution and a 5x5 depthwise separable convolution, without a residual."""

    def __init__(self, channels: int, norm: str = "bn", activation: Callable[..., nn.Module] = nn.SiLU) -> None:
        """Initialize the layers.

        Args:
            channels: input and output channels.
            norm: "bn" or "gn". Defaults to "bn".
            activation: function that creates the activation, such as an activation class. Defaults to nn.SiLU.
        """
        super().__init__()
        self.conv = ConvNormAct(channels, channels, 3, norm=norm, activation=activation)
        self.depthwise = ConvNormAct(channels, channels, 5, groups=channels, norm=norm, activation=activation)
        self.pointwise = ConvNormAct(channels, channels, 1, norm=norm, activation=activation)

    def forward(self, x: Tensor) -> Tensor:
        """Compute the block.

        Args:
            x: input of shape (B, C, H, W).

        Returns:
            Output of shape (B, C, H, W).
        """
        return self.pointwise(self.depthwise(self.conv(x)))


class CSPLayer(nn.Module):
    """Two 1x1 branches, one through the blocks, concatenated and merged by a 1x1 convolution."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int, norm: str = "bn", activation: Callable[..., nn.Module] = nn.SiLU) -> None:
        """Initialize the layers.

        Args:
            in_channels: input channels.
            out_channels: output channels, where each branch has half of them.
            num_blocks: number of blocks of the main branch.
            norm: "bn" or "gn". Defaults to "bn".
            activation: function that creates the activation, such as an activation class. Defaults to nn.SiLU.
        """
        super().__init__()
        half = out_channels // 2
        self.main = ConvNormAct(in_channels, half, 1, norm=norm, activation=activation)
        self.short = ConvNormAct(in_channels, half, 1, norm=norm, activation=activation)
        self.blocks = nn.Sequential(*[CSPNeXtBlock(half, norm, activation) for _ in range(num_blocks)])
        self.out = ConvNormAct(2 * half, out_channels, 1, norm=norm, activation=activation)

    def forward(self, x: Tensor) -> Tensor:
        """Compute the layer.

        Args:
            x: input of shape (B, in_channels, H, W).

        Returns:
            Output of shape (B, out_channels, H, W).
        """
        return self.out(torch.cat([self.blocks(self.main(x)), self.short(x)], dim=1))


class CSPNeXtPAFPN(Neck):
    """Top-down and bottom-up paths that concatenate and merge by CSP layers, with a 3x3 convolution to the output channels on every level."""

    def __init__(
        self, in_channels: list[int], in_strides: list[int], out_channels: int = 256, num_blocks: int = 3, norm: str = "bn",
        activation: Callable[..., nn.Module] = nn.SiLU
    ) -> None:
        """Initialize the neck.

        Args:
            in_channels: channels of each input feature map.
            in_strides: stride of each input feature map.
            out_channels: channels of every output feature map, 256 for the l size. Defaults to 256.
            num_blocks: number of blocks of each CSP layer, 3 for the l size. Defaults to 3.
            norm: "bn" or "gn" for every normalization, where gn needs channels divisible by 16. Defaults to "bn".
            activation: function that creates the activation, such as an activation class. Defaults to nn.SiLU.
        """
        super().__init__(in_channels, in_strides)
        levels = range(len(in_channels) - 1)

        # top-down: the higher level is reduced to the channels of the lower one, upsampled and merged with it
        self.reduces = nn.ModuleList([ConvNormAct(in_channels[i + 1], in_channels[i], 1, norm=norm, activation=activation) for i in levels])
        self.top_down = nn.ModuleList([CSPLayer(2 * in_channels[i], in_channels[i], num_blocks, norm, activation) for i in levels])

        # bottom-up: the lower level is downsampled and merged with the reduced higher one
        self.downs = nn.ModuleList([ConvNormAct(in_channels[i], in_channels[i], 3, 2, norm=norm, activation=activation) for i in levels])
        self.bottom_up = nn.ModuleList([CSPLayer(2 * in_channels[i], in_channels[i + 1], num_blocks, norm, activation) for i in levels])

        self.outs = nn.ModuleList([ConvNormAct(channels, out_channels, 3, norm=norm, activation=activation) for channels in in_channels])
        self.out_channels = [out_channels] * len(in_channels)
        self.out_strides = list(in_strides)

    def forward(self, features: list[Tensor]) -> list[Tensor]:
        """Merge the levels in both directions.

        Args:
            features: backbone feature maps, from high to low resolution.

        Returns:
            Feature maps with the same sizes and out_channels channels.
        """
        # top-down, from the lowest resolution
        reduced = list(features)
        merged = features[-1]

        for i in reversed(range(len(features) - 1)):
            reduced[i + 1] = self.reduces[i](merged)
            upsampled = F.interpolate(reduced[i + 1], size=features[i].shape[-2:], mode="nearest")
            merged = self.top_down[i](torch.cat([upsampled, features[i]], dim=1))

        # bottom-up, from the highest resolution
        outputs = [merged]

        for i in range(len(features) - 1):
            down = self.downs[i](outputs[-1])
            outputs.append(self.bottom_up[i](torch.cat([down, reduced[i + 1]], dim=1)))

        return [out(output) for out, output in zip(self.outs, outputs)]
