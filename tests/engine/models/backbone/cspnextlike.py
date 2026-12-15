import torch
from torch import nn

from engine.models.backbone.cspnextlike import CSPLayer, CSPNeXtLike


def convs(module: nn.Module) -> list[tuple[int, int, int, int, int]]:
    """List (in, out, kernel, stride, groups) of the convolutions of a module in order."""
    return [(m.in_channels, m.out_channels, m.kernel_size[0], m.stride[0], m.groups) for m in module.modules() if isinstance(m, nn.Conv2d)]


def layer_convs(channels: int, num_blocks: int) -> list[tuple[int, int, int, int, int]]:
    """List the convolutions of a CSP layer of the paper: the two branches, the blocks, the attention and the output."""
    half = channels // 2
    block = [(half, half, 3, 1, 1), (half, half, 5, 1, half), (half, half, 1, 1, 1)]
    return [(channels, half, 1, 1, 1), (channels, half, 1, 1, 1)] + num_blocks * block + [(channels, channels, 1, 1, 1), (channels, channels, 1, 1, 1)]


def check_backbone() -> None:
    """Check that the backbone has the layers of the paper without the spp, the shapes, the sizes and the options."""
    stem = [(3, 32, 3, 2, 1), (32, 32, 3, 1, 1), (32, 64, 3, 1, 1)]
    stages = []

    for in_channels, channels, num_blocks in [(64, 128, 3), (128, 256, 6), (256, 512, 6), (512, 1024, 3)]:
        stages += [(in_channels, channels, 3, 2, 1)] + layer_convs(channels, num_blocks)

    backbone = CSPNeXtLike().eval()
    print(f"CSPNeXtLike: {len(convs(backbone))} convolutions, {sum(p.numel() for p in backbone.parameters())} parameters, out_channels {backbone.out_channels}, out_strides {backbone.out_strides}")
    assert convs(backbone) == stem + stages and backbone.out_channels == [256, 512, 1024] and backbone.out_strides == [8, 16, 32]

    # only the attention convolutions have a bias, which starts at zero
    biases = [m.bias for m in backbone.modules() if isinstance(m, nn.Conv2d) and m.bias is not None]
    assert len(biases) == 4 and all(torch.all(b == 0) for b in biases)

    # shapes, also of inputs that are not multiples of the stride
    for height, width in [(320, 256), (256, 384), (65, 97)]:
        features = backbone(torch.randn(1, 3, height, width))
        sizes = [(-(-height // s), -(-width // s)) for s in backbone.out_strides]
        assert [tuple(f.shape) for f in features] == [(1, c, h, w) for c, (h, w) in zip(backbone.out_channels, sizes)], (height, width)

    # the residual is in every stage but the last
    residuals = [{block.residual for block in stage[1].blocks} for stage in backbone.stages]
    assert residuals == [{True}, {True}, {True}, {False}]

    # the sizes of the paper by the depth and the width factors
    for name, deepen_factor, widen_factor, channels, depths in [("s", 0.33, 0.5, [128, 256, 512], [1, 2, 2, 1]), ("m", 0.67, 0.75, [192, 384, 768], [2, 4, 4, 2])]:
        sized = CSPNeXtLike(deepen_factor, widen_factor)
        print(f"{name}: out_channels {sized.out_channels}, blocks {[len(stage[1].blocks) for stage in sized.stages]}")
        assert sized.out_channels == channels and [len(stage[1].blocks) for stage in sized.stages] == depths

    # the layer gives the output of the merged branches scaled by the attention
    layer = CSPLayer(64, 2, True).eval()
    x = torch.randn(2, 64, 8, 12)
    y = torch.cat([layer.blocks(layer.main(x)), layer.short(x)], dim=1)
    assert torch.allclose(layer(x), layer.out(y * layer.attention.gate(layer.attention.conv(y.mean((2, 3), keepdim=True)))))

    # the gradient reaches every weight
    backbone.train()
    sum(f.sum() for f in backbone(torch.randn(2, 3, 64, 64))).backward()
    missing = [name for name, p in backbone.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print(f"parameters without gradient: {missing}")
    assert not missing

    # the norm and the activation options
    gn = CSPNeXtLike(0.33, 0.5, norm="gn", activation=nn.ReLU)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in gn.modules()) and not any(isinstance(m, nn.SiLU) for m in gn.modules())

    # freeze
    backbone.freeze()
    backbone.train()
    assert not backbone.training and not any(p.requires_grad for p in backbone.parameters())


def main():
    """Check the CSPNeXtLike backbone against the paper.

    Usage: uv run python -m tests.engine.models.backbone.cspnextlike
    """
    check_backbone()


if __name__ == "__main__":
    main()
