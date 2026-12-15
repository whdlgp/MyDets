# based on: CSPNeXt (RTMDet)
# differences:
#   - spp: none in the last stage (original spp of kernel 5, 9 and 13)
#   - norm: bn (default) or gn

from collections.abc import Callable

import torch
from torch import Tensor, nn

from ..base import Backbone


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
    """3x3 convolution and a 5x5 depthwise separable convolution, with an optional residual."""

    def __init__(self, channels: int, residual: bool, norm: str = "bn", activation: Callable[..., nn.Module] = nn.SiLU) -> None:
        """Initialize the layers.

        Args:
            channels: input and output channels.
            residual: whether to add the input to the output.
            norm: "bn" or "gn". Defaults to "bn".
            activation: function that creates the activation, such as an activation class. Defaults to nn.SiLU.
        """
        super().__init__()
        self.residual = residual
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
        y = self.pointwise(self.depthwise(self.conv(x)))

        if self.residual:
            return y + x

        return y


class ChannelAttention(nn.Module):
    """Scale of each channel from its global average, by a 1x1 convolution and a hard sigmoid."""

    def __init__(self, channels: int) -> None:
        """Initialize the layers.

        Args:
            channels: input and output channels.
        """
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 1)
        self.gate = nn.Hardsigmoid()
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Scale the channels.

        Args:
            x: input of shape (B, C, H, W).

        Returns:
            Output of shape (B, C, H, W).
        """
        return x * self.gate(self.conv(x.mean((2, 3), keepdim=True)))


class CSPLayer(nn.Module):
    """Two 1x1 branches, one through the blocks, concatenated, scaled by the channel attention and merged by a 1x1 convolution."""

    def __init__(self, channels: int, num_blocks: int, residual: bool, norm: str = "bn", activation: Callable[..., nn.Module] = nn.SiLU) -> None:
        """Initialize the layers.

        Args:
            channels: input and output channels, where each branch has half of them.
            num_blocks: number of blocks of the main branch.
            residual: whether the blocks add their input to their output.
            norm: "bn" or "gn". Defaults to "bn".
            activation: function that creates the activation, such as an activation class. Defaults to nn.SiLU.
        """
        super().__init__()
        half = channels // 2
        self.main = ConvNormAct(channels, half, 1, norm=norm, activation=activation)
        self.short = ConvNormAct(channels, half, 1, norm=norm, activation=activation)
        self.blocks = nn.Sequential(*[CSPNeXtBlock(half, residual, norm, activation) for _ in range(num_blocks)])
        self.attention = ChannelAttention(2 * half)
        self.out = ConvNormAct(2 * half, channels, 1, norm=norm, activation=activation)

    def forward(self, x: Tensor) -> Tensor:
        """Compute the layer.

        Args:
            x: input of shape (B, C, H, W).

        Returns:
            Output of shape (B, C, H, W).
        """
        y = torch.cat([self.blocks(self.main(x)), self.short(x)], dim=1)
        return self.out(self.attention(y))


class CSPNeXtLike(Backbone):
    """CSPNeXt of RTMDet without the spp, whose size is set by the depth and the width factors."""

    def __init__(self, deepen_factor: float = 1.0, widen_factor: float = 1.0, norm: str = "bn", activation: Callable[..., nn.Module] = nn.SiLU) -> None:
        """Initialize the backbone.

        Args:
            deepen_factor: factor of the number of blocks of each stage, 1.0 for the l size. Defaults to 1.0.
            widen_factor: factor of the channels of each stage, 1.0 for the l size. Defaults to 1.0.
            norm: "bn" or "gn" for every normalization, where gn needs channels divisible by 16. Defaults to "bn".
            activation: function that creates the activation, such as an activation class. Defaults to nn.SiLU.
        """
        super().__init__()
        widths = [int(width * widen_factor) for width in [64, 128, 256, 512, 1024]]
        depths = [max(round(depth * deepen_factor), 1) for depth in [3, 6, 6, 3]]
        self.stem = nn.Sequential(
            ConvNormAct(3, widths[0] // 2, 3, 2, norm=norm, activation=activation),
            ConvNormAct(widths[0] // 2, widths[0] // 2, 3, norm=norm, activation=activation),
            ConvNormAct(widths[0] // 2, widths[0], 3, norm=norm, activation=activation)
        )

        # each stage halves the resolution, and only the last one has blocks without the residual
        stages = []

        for i, depth in enumerate(depths):
            down = ConvNormAct(widths[i], widths[i + 1], 3, 2, norm=norm, activation=activation)
            layer = CSPLayer(widths[i + 1], depth, i < len(depths) - 1, norm, activation)
            stages.append(nn.Sequential(down, layer))

        self.stages = nn.ModuleList(stages)
        self.out_channels = widths[2:]
        self.out_strides = [8, 16, 32]

    def forward(self, images: Tensor) -> list[Tensor]:
        """Extract the feature maps of stride 8, 16 and 32.

        Args:
            images: batch of images of shape (B, 3, H, W).

        Returns:
            Feature maps of the last three stages.
        """
        x = self.stem(images)
        features = []

        for stage in self.stages:
            x = stage(x)
            features.append(x)

        return features[1:]
