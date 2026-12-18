# based on: HybridEncoder (RT-DETR, D-FINE)
# differences:
#   - upsample: to the size of the merged level (original 2x, the same when the sizes halve exactly)
#   - fixed:
#       - transformer layers: 1, on the last level
#       - dropout: 0
#       - position temperature: 10000

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..base import Neck


def position_embedding(width: int, height: int, channels: int, device: torch.device) -> Tensor:
    """Compute the 2D sine-cosine position embedding of a grid.

    Args:
        width: width of the grid.
        height: height of the grid.
        channels: channels of the embedding, divisible by 4.
        device: device of the embedding.

    Returns:
        Embedding of shape (1, height * width, channels) in row-major order, the sines and cosines of y, then of x.
    """
    quarter = channels // 4
    omega = 1.0 / 10000 ** (torch.arange(quarter, dtype=torch.float32, device=device) / quarter)
    rows = torch.arange(height, dtype=torch.float32, device=device)
    columns = torch.arange(width, dtype=torch.float32, device=device)
    ys, xs = torch.meshgrid(rows, columns, indexing="ij")
    y = ys.flatten()[:, None] * omega[None]
    x = xs.flatten()[:, None] * omega[None]
    return torch.cat([y.sin(), y.cos(), x.sin(), x.cos()], dim=1)[None]


class ConvNorm(nn.Sequential):
    """Convolution without bias, batch norm and an optional activation."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, groups: int = 1,
        activation: Callable[..., nn.Module] | None = None
    ) -> None:
        """Initialize the layers.

        Args:
            in_channels: input channels.
            out_channels: output channels.
            kernel_size: kernel size of the convolution, padded by half of it.
            stride: stride of the convolution. Defaults to 1.
            groups: groups of the convolution, the input channels for a depthwise one. Defaults to 1.
            activation: function that creates the activation, or None for no activation. Defaults to None.
        """
        conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, kernel_size // 2, groups=groups, bias=False)
        act = activation() if activation is not None else nn.Identity()
        super().__init__(conv, nn.BatchNorm2d(out_channels), act)


class VGGBlock(nn.Module):
    """3x3 and 1x1 convolutions with batch norm in parallel, added and activated."""

    def __init__(self, channels: int, activation: Callable[..., nn.Module]) -> None:
        """Initialize the layers.

        Args:
            channels: input and output channels.
            activation: function that creates the activation, such as an activation class.
        """
        super().__init__()
        self.conv3 = ConvNorm(channels, channels, 3)
        self.conv1 = ConvNorm(channels, channels, 1)
        self.act = activation()

    def forward(self, x: Tensor) -> Tensor:
        """Compute the block.

        Args:
            x: input of shape (B, C, H, W).

        Returns:
            Output of shape (B, C, H, W).
        """
        return self.act(self.conv3(x) + self.conv1(x))


class CSPLayer(nn.Module):
    """Two 1x1 branches, one through the VGG blocks, added."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int, activation: Callable[..., nn.Module]) -> None:
        """Initialize the layers.

        Args:
            in_channels: input channels.
            out_channels: output channels of each branch.
            num_blocks: number of VGG blocks of the main branch.
            activation: function that creates the activation, such as an activation class.
        """
        super().__init__()
        self.main = ConvNorm(in_channels, out_channels, 1, activation=activation)
        self.short = ConvNorm(in_channels, out_channels, 1, activation=activation)
        self.blocks = nn.Sequential(*[VGGBlock(out_channels, activation) for _ in range(num_blocks)])

    def forward(self, x: Tensor) -> Tensor:
        """Compute the layer.

        Args:
            x: input of shape (B, in_channels, H, W).

        Returns:
            Output of shape (B, out_channels, H, W).
        """
        return self.blocks(self.main(x)) + self.short(x)


class ELANBlock(nn.Module):
    """RepNCSPELAN4: a 1x1 convolution split in two halves, two CSP stages on the second half, the four parts concatenated and merged by a 1x1 convolution."""

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int, num_blocks: int, activation: Callable[..., nn.Module]) -> None:
        """Initialize the layers.

        Args:
            in_channels: input channels, also the channels of the first convolution.
            out_channels: output channels.
            hidden_channels: channels of the CSP stages.
            num_blocks: number of VGG blocks of each CSP layer.
            activation: function that creates the activation, such as an activation class.
        """
        super().__init__()
        self.input = ConvNorm(in_channels, in_channels, 1, activation=activation)
        self.stage1 = nn.Sequential(
            CSPLayer(in_channels // 2, hidden_channels, num_blocks, activation),
            ConvNorm(hidden_channels, hidden_channels, 3, activation=activation)
        )
        self.stage2 = nn.Sequential(
            CSPLayer(hidden_channels, hidden_channels, num_blocks, activation),
            ConvNorm(hidden_channels, hidden_channels, 3, activation=activation)
        )
        self.output = ConvNorm(in_channels + 2 * hidden_channels, out_channels, 1, activation=activation)

    def forward(self, x: Tensor) -> Tensor:
        """Compute the block.

        Args:
            x: input of shape (B, in_channels, H, W).

        Returns:
            Output of shape (B, out_channels, H, W).
        """
        first, second = self.input(x).chunk(2, dim=1)
        third = self.stage1(second)
        fourth = self.stage2(third)
        return self.output(torch.cat([first, second, third, fourth], dim=1))


class TransformerLayer(nn.Module):
    """Post-norm transformer encoder layer, with the position added to the queries and the keys."""

    def __init__(self, channels: int, ffn_channels: int, num_heads: int, activation: Callable[..., nn.Module]) -> None:
        """Initialize the layers.

        Args:
            channels: channels of the tokens.
            ffn_channels: hidden channels of the feed-forward network.
            num_heads: number of attention heads.
            activation: function that creates the activation of the feed-forward network.
        """
        super().__init__()
        self.attention = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.linear1 = nn.Linear(channels, ffn_channels)
        self.linear2 = nn.Linear(ffn_channels, channels)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.act = activation()

    def forward(self, x: Tensor, position: Tensor) -> Tensor:
        """Compute the layer.

        Args:
            x: tokens of shape (B, N, C).
            position: position embedding of shape (1, N, C).

        Returns:
            Tokens of shape (B, N, C).
        """
        query = x + position
        x = self.norm1(x + self.attention(query, query, x)[0])
        return self.norm2(x + self.linear2(self.act(self.linear1(x))))


class HybridEncoder(Neck):
    """Transformer layer on the lowest resolution level, then top-down and bottom-up paths of ELAN blocks."""

    def __init__(
        self, in_channels: list[int], in_strides: list[int],
        out_channels: int = 256, ffn_channels: int = 1024, num_heads: int = 8, num_blocks: int = 2, expansion: float = 1.0,
        activation: Callable[..., nn.Module] = nn.SiLU, transformer_activation: Callable[..., nn.Module] = nn.GELU
    ) -> None:
        """Initialize the neck.

        Args:
            in_channels: channels of each input feature map.
            in_strides: stride of each input feature map.
            out_channels: channels of every output feature map, divisible by 4 and num_heads. Defaults to 256.
            ffn_channels: hidden channels of the feed-forward network of the transformer layer. Defaults to 1024.
            num_heads: number of attention heads of the transformer layer. Defaults to 8.
            num_blocks: number of VGG blocks of each CSP layer, 1 for the s size. Defaults to 2.
            expansion: ratio of the channels of the CSP stages to half of out_channels, 0.5 for the s size. Defaults to 1.0.
            activation: function that creates the activation of the convolutions, such as an activation class. Defaults to nn.SiLU.
            transformer_activation: function that creates the activation of the transformer layer. Defaults to nn.GELU.
        """
        super().__init__(in_channels, in_strides)
        levels = range(len(in_channels) - 1)
        hidden_channels = round(expansion * out_channels // 2)

        self.projections = nn.ModuleList([ConvNorm(channels, out_channels, 1) for channels in in_channels])
        self.transformer = TransformerLayer(out_channels, ffn_channels, num_heads, transformer_activation)

        # top-down: the higher level goes through a 1x1 convolution, is upsampled and merged with the lower one
        self.laterals = nn.ModuleList([ConvNorm(out_channels, out_channels, 1) for _ in levels])
        self.top_down = nn.ModuleList([ELANBlock(2 * out_channels, out_channels, hidden_channels, num_blocks, activation) for _ in levels])

        # bottom-up: the lower level is downsampled by a 1x1 and a 3x3 depthwise convolution and merged with the higher one
        self.downs = nn.ModuleList([
            nn.Sequential(ConvNorm(out_channels, out_channels, 1), ConvNorm(out_channels, out_channels, 3, 2, out_channels))
            for _ in levels
        ])
        self.bottom_up = nn.ModuleList([ELANBlock(2 * out_channels, out_channels, hidden_channels, num_blocks, activation) for _ in levels])

        self.out_channels = [out_channels] * len(in_channels)
        self.out_strides = list(in_strides)

    def forward(self, features: list[Tensor]) -> list[Tensor]:
        """Encode the lowest resolution level and merge the levels in both directions.

        Args:
            features: backbone feature maps, from high to low resolution.

        Returns:
            Feature maps with the same sizes and out_channels channels.
        """
        projected = [projection(feature) for projection, feature in zip(self.projections, features)]

        # transformer layer on the tokens of the lowest resolution level
        batch, channels, height, width = projected[-1].shape
        tokens = projected[-1].flatten(2).transpose(1, 2)
        position = position_embedding(width, height, channels, tokens.device)
        tokens = self.transformer(tokens, position)
        projected[-1] = tokens.transpose(1, 2).reshape(batch, channels, height, width)

        # top-down, from the lowest resolution
        laterals = list(projected)
        merged = projected[-1]

        for i in reversed(range(len(projected) - 1)):
            laterals[i + 1] = self.laterals[i](merged)
            upsampled = F.interpolate(laterals[i + 1], size=projected[i].shape[-2:], mode="nearest")
            merged = self.top_down[i](torch.cat([upsampled, projected[i]], dim=1))

        # bottom-up, from the highest resolution
        outputs = [merged]

        for i in range(len(projected) - 1):
            down = self.downs[i](outputs[-1])
            outputs.append(self.bottom_up[i](torch.cat([down, laterals[i + 1]], dim=1)))

        return outputs
