# based on: CSPDarknet53-tiny
# differences:
#   - bottleneck: 5x5 depthwise, 1x1 expand, 1x1 reduce, residual, 1x1 (original two 3x3 convs, concat, 1x1)
#   - outputs: + stride 8 feature map
#   - norm: gn (default) or bn (original bn)

from collections.abc import Callable
from functools import partial

import torch
from torch import Tensor, nn

from ..base import Backbone


def make_norm(norm: str, channels: int) -> nn.Module:
    """Create a normalization layer.

    Args:
        norm: "gn" for group norm with 16 groups, or "bn" for batch norm.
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
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, norm: str = "gn",
        activation: Callable[..., nn.Module] = partial(nn.LeakyReLU, negative_slope=0.1)
    ) -> None:
        """Initialize the layers.

        Args:
            in_channels: input channels.
            out_channels: output channels.
            kernel_size: kernel size of the convolution, padded by half of it.
            stride: stride of the convolution. Defaults to 1.
            norm: "gn" or "bn". Defaults to "gn".
            activation: function that creates the activation, such as an activation class. Defaults to partial(nn.LeakyReLU, negative_slope=0.1).
        """
        conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, kernel_size // 2, bias=False)
        super().__init__(conv, make_norm(norm, out_channels), activation())


class DepthwiseBottleneck(nn.Module):
    """Depthwise convolution, a 1x1 expansion with a residual, and a 1x1 convolution to the output channels."""

    def __init__(
        self, channels: int, norm: str = "gn", depthwise_kernel_size: int = 5, bottleneck_expansion: int = 4,
        activation: Callable[..., nn.Module] = partial(nn.LeakyReLU, negative_slope=0.1)
    ) -> None:
        """Initialize the layers.

        Args:
            channels: output channels, where the input has half of them.
            norm: "gn" or "bn". Defaults to "gn".
            depthwise_kernel_size: kernel size of the depthwise convolution. Defaults to 5.
            bottleneck_expansion: channel ratio of the 1x1 expansion. Defaults to 4.
            activation: function that creates the activation, such as an activation class. Defaults to partial(nn.LeakyReLU, negative_slope=0.1).
        """
        super().__init__()
        half = channels // 2
        self.depthwise = nn.Conv2d(half, half, depthwise_kernel_size, padding=depthwise_kernel_size // 2, groups=half, bias=False)
        self.norm = make_norm(norm, half)
        self.expand = nn.Conv2d(half, half * bottleneck_expansion, 1, bias=False)
        self.act = activation()
        self.reduce = nn.Conv2d(half * bottleneck_expansion, half, 1, bias=False)
        self.out = ConvNormAct(half, channels, 1, norm=norm, activation=activation)

    def forward(self, x: Tensor) -> Tensor:
        """Compute the bottleneck.

        Args:
            x: input of shape (B, C/2, H, W).

        Returns:
            Output of shape (B, C, H, W).
        """
        t = self.norm(self.depthwise(x))
        t = self.reduce(self.act(self.expand(t))) + x
        return self.out(t)


class Stage(nn.Module):
    """Stage that splits y in two halves, runs the bottleneck on the back half and concatenates."""

    def __init__(
        self, in_channels: int, channels: int, norm: str = "gn", depthwise_kernel_size: int = 5, bottleneck_expansion: int = 4, pool: bool = True,
        activation: Callable[..., nn.Module] = partial(nn.LeakyReLU, negative_slope=0.1)
    ) -> None:
        """Initialize the layers.

        Args:
            in_channels: input channels.
            channels: channels of y and z, which makes the output twice as many.
            norm: "gn" or "bn". Defaults to "gn".
            depthwise_kernel_size: kernel size of the depthwise convolution of the bottleneck. Defaults to 5.
            bottleneck_expansion: channel ratio of the 1x1 expansion of the bottleneck. Defaults to 4.
            pool: whether to halve the resolution with a 2x2 max pool at the end. Defaults to True.
            activation: function that creates the activation, such as an activation class. Defaults to partial(nn.LeakyReLU, negative_slope=0.1).
        """
        super().__init__()
        self.channels = channels
        self.conv = ConvNormAct(in_channels, channels, 3, norm=norm, activation=activation)
        self.bottleneck = DepthwiseBottleneck(channels, norm, depthwise_kernel_size, bottleneck_expansion, activation)
        self.pool = nn.MaxPool2d(2, 2, ceil_mode=True) if pool else nn.Identity()

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Compute the stage.

        Args:
            x: input of shape (B, in_channels, H, W).

        Returns:
            The output of shape (B, 2C, H, W), or half of the size with pool, and z of shape (B, C, H, W).
        """
        y = self.conv(x)
        z = self.bottleneck(y[:, self.channels // 2:])
        return self.pool(torch.cat([y, z], dim=1)), z


class CSPDarknet53TinyLike(Backbone):
    """CSPDarknet53-tiny stages whose bottleneck is the depthwise bottleneck."""

    def __init__(
        self, norm: str = "gn", depthwise_kernel_size: int = 5, bottleneck_expansion: int = 4,
        activation: Callable[..., nn.Module] = partial(nn.LeakyReLU, negative_slope=0.1)
    ) -> None:
        """Initialize the backbone.

        Args:
            norm: "gn" or "bn" for every normalization. Defaults to "gn".
            depthwise_kernel_size: kernel size of the depthwise convolution of the bottleneck. Defaults to 5.
            bottleneck_expansion: channel ratio of the 1x1 expansion of the bottleneck. Defaults to 4.
            activation: function that creates the activation, such as an activation class. Defaults to partial(nn.LeakyReLU, negative_slope=0.1).
        """
        super().__init__()
        self.stem = nn.Sequential(ConvNormAct(3, 32, 3, 2, norm, activation), ConvNormAct(32, 64, 3, 2, norm, activation))
        self.stage1 = Stage(64, 64, norm, depthwise_kernel_size, bottleneck_expansion, activation=activation)
        self.stage2 = Stage(128, 128, norm, depthwise_kernel_size, bottleneck_expansion, activation=activation)
        self.stage3 = Stage(256, 256, norm, depthwise_kernel_size, bottleneck_expansion, activation=activation)
        self.top = ConvNormAct(512, 512, 3, norm=norm, activation=activation)
        self.out_channels = [128, 256, 512]
        self.out_strides = [8, 16, 32]

    def forward(self, images: Tensor) -> list[Tensor]:
        """Extract the feature maps of stride 8, 16 and 32.

        Args:
            images: batch of images of shape (B, 3, H, W).

        Returns:
            Feature maps with 128, 256 and 512 channels.
        """
        x, _ = self.stage1(self.stem(images))
        x, c3 = self.stage2(x)
        x, c4 = self.stage3(x)
        return [c3, c4, self.top(x)]
