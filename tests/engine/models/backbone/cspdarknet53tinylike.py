import torch
from torch import nn

from engine.models.backbone.cspdarknet53tinylike import CSPDarknet53TinyLike, Stage


def convs(module: nn.Module) -> list[tuple[int, int, int, int, int]]:
    """List (in, out, kernel, stride, groups) of the convolutions of a module in order, and none of them has a bias unless it is the last one of a head."""
    return [(m.in_channels, m.out_channels, m.kernel_size[0], m.stride[0], m.groups) for m in module.modules() if isinstance(m, nn.Conv2d)]


def stage_convs(in_channels: int, channels: int) -> list[tuple[int, int, int, int, int]]:
    """List the convolutions of the new stage written in the design doc."""
    half = channels // 2
    return [(in_channels, channels, 3, 1, 1), (half, half, 5, 1, half), (half, 4 * half, 1, 1, 1), (4 * half, half, 1, 1, 1), (half, channels, 1, 1, 1)]


def check_backbone() -> None:
    """Check that the backbone has the layers of the design doc, the shapes and the options."""
    stem = [(3, 32, 3, 2, 1), (32, 64, 3, 2, 1)]
    top = [(512, 512, 3, 1, 1)]
    layers = stem + stage_convs(64, 64) + stage_convs(128, 128) + stage_convs(256, 256) + top
    backbone = CSPDarknet53TinyLike().eval()
    print(f"CSPDarknet53TinyLike: {len(convs(backbone))} convolutions, {sum(p.numel() for p in backbone.parameters())} parameters, out_channels {backbone.out_channels}, out_strides {backbone.out_strides}")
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

    # the stage gives concat(y, z) with z from the back half of y, and halves the size only with the pool
    stage = Stage(64, 64, pool=False).eval()
    x = torch.randn(2, 64, 16, 24)
    out, z = stage(x)
    y = stage.conv(x)
    assert out.shape == (2, 128, 16, 24) and z.shape == (2, 64, 16, 24)
    assert torch.equal(out[:, :64], y) and torch.equal(out[:, 64:], z) and torch.allclose(z, stage.bottleneck(y[:, 32:]))
    pooled, _ = Stage(64, 64).eval()(x)
    assert pooled.shape == (2, 128, 8, 12)

    # the norm option
    gn = CSPDarknet53TinyLike()
    bn_count = sum(isinstance(m, nn.BatchNorm2d) for m in gn.modules())
    groups = {m.num_groups for m in gn.modules() if isinstance(m, nn.GroupNorm)}
    print(f"default norm gn: BatchNorm2d {bn_count}, GroupNorm groups {groups}, {sum(isinstance(m, nn.GroupNorm) for m in gn.modules())} layers")
    assert bn_count == 0 and groups == {16}
    assert not any(isinstance(m, nn.GroupNorm) for m in CSPDarknet53TinyLike(norm="bn").modules())

    try:
        CSPDarknet53TinyLike(norm="ln")
    except ValueError as error:
        print("norm ln:", error)
        assert "unknown norm ln" in str(error)
    else:
        raise AssertionError("norm ln was accepted")

    # freeze
    backbone = CSPDarknet53TinyLike()
    backbone.freeze()
    backbone.train()
    assert not backbone.training and not any(p.requires_grad for p in backbone.parameters())


def main():
    """Check the CSPDarknet53TinyLike backbone against its design doc.

    Usage: uv run python -m tests.engine.models.backbone.cspdarknet53tinylike
    """
    check_backbone()


if __name__ == "__main__":
    main()
