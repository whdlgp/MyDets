# based on: PANet (top-down and bottom-up paths)
# differences:
#   - input: 1x1 conv with norm and activation on every level (original 1x1 conv only)
#   - merge: concat, then a stage without pooling (original add, then a 3x3 conv)
#   - upsample: to the size of the merged level (original 2x)
#   - stage bottleneck: 5x5 depthwise, 1x1 expand, 1x1 reduce, residual, 1x1
#   - activation: LeakyReLU 0.1 by default (original none in the top-down path, ReLU in the bottom-up path)
#   - norm: gn (default) or bn (original none)

from collections.abc import Callable
from functools import partial

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..base import Neck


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


class PAFPNLike(Neck):
    """Top-down and bottom-up paths that concatenate, with a lateral 1x1 convolution on every input and the stage without pooling."""

    def __init__(
        self, in_channels: list[int], in_strides: list[int], out_channels: int = 128, norm: str = "gn", depthwise_kernel_size: int = 5, bottleneck_expansion: int = 4,
        activation: Callable[..., nn.Module] = partial(nn.LeakyReLU, negative_slope=0.1)
    ) -> None:
        """Initialize the neck.

        Args:
            in_channels: channels of each input feature map.
            in_strides: stride of each input feature map.
            out_channels: channels of every output feature map, which is even. Defaults to 128.
            norm: "gn" or "bn" for every normalization. Defaults to "gn".
            depthwise_kernel_size: kernel size of the depthwise convolution of the bottleneck. Defaults to 5.
            bottleneck_expansion: channel ratio of the 1x1 expansion of the bottleneck. Defaults to 4.
            activation: function that creates the activation, such as an activation class. Defaults to partial(nn.LeakyReLU, negative_slope=0.1).
        """
        super().__init__(in_channels, in_strides)
        self.laterals = nn.ModuleList([ConvNormAct(channels, out_channels, 1, norm=norm, activation=activation) for channels in in_channels])

        # one stage per merge, on the concatenation of two maps
        merges = len(in_channels) - 1
        stage_args = (2 * out_channels, out_channels // 2, norm, depthwise_kernel_size, bottleneck_expansion)
        self.top_down = nn.ModuleList([Stage(*stage_args, pool=False, activation=activation) for _ in range(merges)])
        self.downs = nn.ModuleList([ConvNormAct(out_channels, out_channels, 3, 2, norm, activation) for _ in range(merges)])
        self.bottom_up = nn.ModuleList([Stage(*stage_args, pool=False, activation=activation) for _ in range(merges)])
        self.out_channels = [out_channels] * len(in_channels)
        self.out_strides = list(in_strides)

    def forward(self, features: list[Tensor]) -> list[Tensor]:
        """Merge the levels from low to high resolution and back.

        Args:
            features: backbone feature maps, from high to low resolution.

        Returns:
            Feature maps with out_channels channels and the sizes of the inputs.
        """
        lateral = [conv(feature) for conv, feature in zip(self.laterals, features)]

        # top down, where the lowest resolution is kept as it is
        top = [lateral[-1]]

        for i in range(len(lateral) - 2, -1, -1):
            up = F.interpolate(top[0], size=lateral[i].shape[-2:], mode="nearest")
            top.insert(0, self.top_down[i](torch.cat([up, lateral[i]], dim=1))[0])

        # bottom up
        outputs = [top[0]]

        for i in range(1, len(top)):
            down = self.downs[i - 1](outputs[-1])
            outputs.append(self.bottom_up[i - 1](torch.cat([down, top[i]], dim=1))[0])

        return outputs
