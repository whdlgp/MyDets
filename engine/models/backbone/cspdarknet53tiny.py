# based on: CSPDarknet53-tiny
# differences:
#   - outputs: + stride 8 feature map
#   - norm: bn or gn

from collections.abc import Callable
from functools import partial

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
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, norm: str = "bn",
        activation: Callable[..., nn.Module] = partial(nn.LeakyReLU, negative_slope=0.1)
    ) -> None:
        """Initialize the layers.

        Args:
            in_channels: input channels.
            out_channels: output channels.
            kernel_size: kernel size of the convolution, padded by half of it.
            stride: stride of the convolution. Defaults to 1.
            norm: "bn" or "gn". Defaults to "bn".
            activation: function that creates the activation, such as an activation class. Defaults to partial(nn.LeakyReLU, negative_slope=0.1).
        """
        conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, kernel_size // 2, bias=False)
        super().__init__(conv, make_norm(norm, out_channels), activation())


class Stage(nn.Module):
    """Stage where two 3x3 convolutions and a 1x1 convolution make z from the back half of y."""

    def __init__(self, in_channels: int, channels: int, norm: str = "bn", activation: Callable[..., nn.Module] = partial(nn.LeakyReLU, negative_slope=0.1)) -> None:
        """Initialize the layers.

        Args:
            in_channels: input channels.
            channels: channels of y and z, which makes the output twice as many.
            norm: "bn" or "gn". Defaults to "bn".
            activation: function that creates the activation, such as an activation class. Defaults to partial(nn.LeakyReLU, negative_slope=0.1).
        """
        super().__init__()
        self.channels = channels
        self.conv = ConvNormAct(in_channels, channels, 3, norm=norm, activation=activation)
        self.first = ConvNormAct(channels // 2, channels // 2, 3, norm=norm, activation=activation)
        self.second = ConvNormAct(channels // 2, channels // 2, 3, norm=norm, activation=activation)
        self.out = ConvNormAct(channels, channels, 1, norm=norm, activation=activation)
        self.pool = nn.MaxPool2d(2, 2, ceil_mode=True)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Compute the stage.

        Args:
            x: input of shape (B, in_channels, H, W).

        Returns:
            The output of shape (B, 2C, H/2, W/2), and z of shape (B, C, H, W).
        """
        y = self.conv(x)
        a = self.first(y[:, self.channels // 2:])
        b = self.second(a)
        z = self.out(torch.cat([b, a], dim=1))
        return self.pool(torch.cat([y, z], dim=1)), z


class CSPDarknet53Tiny(Backbone):
    """CSPDarknet53-tiny, which the stride 8 output is taken from."""

    def __init__(self, norm: str = "bn", activation: Callable[..., nn.Module] = partial(nn.LeakyReLU, negative_slope=0.1)) -> None:
        """Initialize the backbone.

        Args:
            norm: "bn" or "gn" for every normalization. Defaults to "bn".
            activation: function that creates the activation, such as an activation class. Defaults to partial(nn.LeakyReLU, negative_slope=0.1).
        """
        super().__init__()
        self.stem = nn.Sequential(ConvNormAct(3, 32, 3, 2, norm, activation), ConvNormAct(32, 64, 3, 2, norm, activation))
        self.stage1 = Stage(64, 64, norm, activation)
        self.stage2 = Stage(128, 128, norm, activation)
        self.stage3 = Stage(256, 256, norm, activation)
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
