# based on: ConvNeXt
# differences:
#   - outputs: stride 8, 16 and 32 feature maps (original class scores)
#   - norm: ln (default), gn or bn (original ln)

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torchvision.ops import StochasticDepth

from ..base import Backbone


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
        norm: "ln" for layer norm over the channels, "gn" for group norm with 16 groups, or "bn" for batch norm.
        channels: number of channels.

    Returns:
        The normalization layer.
    """
    if norm == "ln":
        return LayerNorm(channels, eps=1e-6)

    if norm == "gn":
        return nn.GroupNorm(16, channels)

    if norm == "bn":
        return nn.BatchNorm2d(channels)

    raise ValueError(f"unknown norm {norm}, expected ln, gn or bn")


class ConvNeXtBlock(nn.Module):
    """7x7 depthwise convolution and an inverted bottleneck of 1x1 convolutions, scaled per channel, with a residual."""

    def __init__(
        self, channels: int, drop_probability: float = 0.0, layer_scale: float = 1e-6, norm: str = "ln",
        activation: Callable[..., nn.Module] = nn.GELU
    ) -> None:
        """Initialize the layers.

        Args:
            channels: input and output channels.
            drop_probability: probability of skipping the block for an image in training. Defaults to 0.0.
            layer_scale: initial scale of each channel. Defaults to 1e-06.
            norm: "ln", "gn" or "bn". Defaults to "ln".
            activation: function that creates the activation, such as an activation class. Defaults to nn.GELU.
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 7, padding=3, groups=channels),
            make_norm(norm, channels),
            nn.Conv2d(channels, 4 * channels, 1),
            activation(),
            nn.Conv2d(4 * channels, channels, 1)
        )
        self.scale = nn.Parameter(torch.full((channels, 1, 1), layer_scale))
        self.drop = StochasticDepth(drop_probability, "row")

    def forward(self, x: Tensor) -> Tensor:
        """Compute the block.

        Args:
            x: input of shape (B, C, H, W).

        Returns:
            Output of shape (B, C, H, W).
        """
        return x + self.drop(self.scale * self.layers(x))


class ConvNeXtLike(Backbone):
    """ConvNeXt whose normalization can be chosen, of the tiny size by default."""

    def __init__(
        self, depths: tuple[int, ...] = (3, 3, 9, 3), widths: tuple[int, ...] = (96, 192, 384, 768),
        stochastic_depth: float = 0.1, layer_scale: float = 1e-6, norm: str = "ln",
        activation: Callable[..., nn.Module] = nn.GELU
    ) -> None:
        """Initialize the backbone.

        Args:
            depths: number of blocks of each of the four stages. Defaults to (3, 3, 9, 3).
            widths: channels of each of the four stages. Defaults to (96, 192, 384, 768).
            stochastic_depth: probability of skipping the last block in training, rising linearly from 0 at the first one. Defaults to 0.1.
            layer_scale: initial scale of each channel of the blocks. Defaults to 1e-06.
            norm: "ln", "gn" or "bn" for every normalization, where gn needs channels divisible by 16. Defaults to "ln".
            activation: function that creates the activation, such as an activation class. Defaults to nn.GELU.
        """
        super().__init__()
        drop_probabilities = torch.linspace(0, stochastic_depth, sum(depths)).tolist()
        stages = []

        for i, (depth, width) in enumerate(zip(depths, widths)):
            # the first stage starts with the stem, and the others halve the resolution
            if i == 0:
                down = nn.Sequential(nn.Conv2d(3, width, 4, 4), make_norm(norm, width))
            else:
                down = nn.Sequential(make_norm(norm, widths[i - 1]), nn.Conv2d(widths[i - 1], width, 2, 2))

            start = sum(depths[:i])
            blocks = [ConvNeXtBlock(width, p, layer_scale, norm, activation) for p in drop_probabilities[start:start + depth]]
            stages.append(nn.Sequential(down, *blocks))

        self.stages = nn.ModuleList(stages)
        self.out_channels = list(widths[1:])
        self.out_strides = [8, 16, 32]

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, images: Tensor) -> list[Tensor]:
        """Extract the feature maps of stride 8, 16 and 32.

        Args:
            images: batch of images of shape (B, 3, H, W).

        Returns:
            Feature maps of the last three stages.
        """
        x = images
        features = []

        for stage in self.stages:
            x = stage(x)
            features.append(x)

        return features[1:]
