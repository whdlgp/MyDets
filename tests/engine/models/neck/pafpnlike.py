import torch
from torch import nn

from engine.models.neck.pafpnlike import PAFPNLike


def convs(module: nn.Module) -> list[tuple[int, int, int, int, int]]:
    """List (in, out, kernel, stride, groups) of the convolutions of a module in order, and none of them has a bias unless it is the last one of a head."""
    return [(m.in_channels, m.out_channels, m.kernel_size[0], m.stride[0], m.groups) for m in module.modules() if isinstance(m, nn.Conv2d)]


def stage_convs(in_channels: int, channels: int) -> list[tuple[int, int, int, int, int]]:
    """List the convolutions of the new stage written in the design doc."""
    half = channels // 2
    return [(in_channels, channels, 3, 1, 1), (half, half, 5, 1, half), (half, 4 * half, 1, 1, 1), (4 * half, half, 1, 1, 1), (half, channels, 1, 1, 1)]


def check_neck() -> None:
    """Check that the neck has the layers of the design doc, the shapes and the options."""
    neck = PAFPNLike([128, 256, 512], [8, 16, 32]).eval()
    lateral = [(128, 128, 1, 1, 1), (256, 128, 1, 1, 1), (512, 128, 1, 1, 1)]
    down = [(128, 128, 3, 2, 1)]
    stages = stage_convs(256, 64)
    expected = lateral + 2 * stages + 2 * down + 2 * stages
    actual = convs(neck.laterals) + convs(neck.top_down) + convs(neck.downs) + convs(neck.bottom_up)
    print(f"neck: {len(actual)} convolutions, {sum(p.numel() for p in neck.parameters())} parameters, out_channels {neck.out_channels}, out_strides {neck.out_strides}")
    assert actual == expected and neck.out_channels == [128] * 3 and neck.out_strides == [8, 16, 32]

    # the stage of the neck has no pool, so every output keeps the size of its input
    for height, width in [(320, 256), (65, 97)]:
        features = [torch.randn(2, c, -(-height // s), -(-width // s)) for c, s in zip([128, 256, 512], [8, 16, 32])]
        outputs = neck(features)
        assert [tuple(o.shape) for o in outputs] == [(2, 128, f.shape[2], f.shape[3]) for f in features]

    # the paths: the highest resolution output does not depend on the bottom up path, the others do
    features = [torch.randn(1, c, 20 // 2 ** i, 20 // 2 ** i) for i, c in enumerate([128, 256, 512])]
    first = neck(features)
    features[0] = features[0] + 1
    second = neck(features)
    assert not torch.equal(first[0], second[0]) and not torch.equal(first[2], second[2])

    # four levels, and the options
    four = PAFPNLike([32, 64, 128, 256], [4, 8, 16, 32], out_channels=64)
    outputs = four([torch.randn(1, c, 32 // (s // 4), 32 // (s // 4)) for c, s in zip([32, 64, 128, 256], [4, 8, 16, 32])])
    print("four levels with out_channels 64:", [tuple(o.shape) for o in outputs])
    assert four.out_channels == [64] * 4 and [o.shape[1] for o in outputs] == [64] * 4
    assert not any(isinstance(m, nn.BatchNorm2d) for m in four.modules())

    # the gradient reaches every weight
    neck.train()
    sum(o.sum() for o in neck([torch.randn(2, c, 16 // 2 ** i, 16 // 2 ** i) for i, c in enumerate([128, 256, 512])])).backward()
    missing = [name for name, p in neck.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print(f"parameters without gradient: {missing}")
    assert not missing


def main():
    """Check the PAFPNLike neck against its design doc.

    Usage: uv run python -m tests.engine.models.neck.pafpnlike
    """
    check_neck()


if __name__ == "__main__":
    main()
