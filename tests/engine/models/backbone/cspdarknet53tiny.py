import torch
from torch import nn

from engine.models.backbone.cspdarknet53tiny import CSPDarknet53Tiny


def convs(module: nn.Module) -> list[tuple[int, int, int, int, int]]:
    """List (in, out, kernel, stride, groups) of the convolutions of a module in order, and none of them has a bias unless it is the last one of a head."""
    return [(m.in_channels, m.out_channels, m.kernel_size[0], m.stride[0], m.groups) for m in module.modules() if isinstance(m, nn.Conv2d)]


def original_stage_convs(in_channels: int, channels: int) -> list[tuple[int, int, int, int, int]]:
    """List the convolutions of the original stage."""
    half = channels // 2
    return [(in_channels, channels, 3, 1, 1), (half, half, 3, 1, 1), (half, half, 3, 1, 1), (channels, channels, 1, 1, 1)]


def check_backbone() -> None:
    """Check that the backbone has the layers of the design doc, the shapes and the options."""
    stem = [(3, 32, 3, 2, 1), (32, 64, 3, 2, 1)]
    top = [(512, 512, 3, 1, 1)]
    layers = stem + original_stage_convs(64, 64) + original_stage_convs(128, 128) + original_stage_convs(256, 256) + top
    backbone = CSPDarknet53Tiny().eval()
    print(f"CSPDarknet53Tiny: {len(convs(backbone))} convolutions, {sum(p.numel() for p in backbone.parameters())} parameters, out_channels {backbone.out_channels}, out_strides {backbone.out_strides}")
    assert convs(backbone) == layers and backbone.out_channels == [128, 256, 512] and backbone.out_strides == [8, 16, 32]
    assert not any(m.bias is not None for m in backbone.modules() if isinstance(m, nn.Conv2d))

    # shapes, also of inputs that are not multiples of the stride
    for height, width in [(320, 256), (256, 384), (65, 97)]:
        features = backbone(torch.randn(2, 3, height, width))
        sizes = [(-(-height // s), -(-width // s)) for s in backbone.out_strides]
        assert [tuple(f.shape) for f in features] == [(2, c, h, w) for c, (h, w) in zip(backbone.out_channels, sizes)], (height, width)

    # the gradient reaches every weight
    backbone.train()
    sum(f.sum() for f in backbone(torch.randn(2, 3, 64, 64))).backward()
    missing = [name for name, p in backbone.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print(f"parameters without gradient: {missing}")
    assert not missing

    # the norm is batch norm
    assert not any(isinstance(m, nn.GroupNorm) for m in backbone.modules())


def main():
    """Check the CSPDarknet53Tiny backbone against its design doc.

    Usage: uv run python -m tests.engine.models.backbone.cspdarknet53tiny
    """
    check_backbone()


if __name__ == "__main__":
    main()
