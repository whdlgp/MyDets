import torch
from torch import nn

from engine.models.neck.cspnextpafpn import CSPNeXtPAFPN


def convs(module: nn.Module) -> list[tuple[int, int, int, int, int]]:
    """List (in, out, kernel, stride, groups) of the convolutions of a module in order."""
    return [(m.in_channels, m.out_channels, m.kernel_size[0], m.stride[0], m.groups) for m in module.modules() if isinstance(m, nn.Conv2d)]


def layer_convs(in_channels: int, channels: int, num_blocks: int) -> list[tuple[int, int, int, int, int]]:
    """List the convolutions of a CSP layer of the neck: the two branches, the blocks and the output."""
    half = channels // 2
    block = [(half, half, 3, 1, 1), (half, half, 5, 1, half), (half, half, 1, 1, 1)]
    return [(in_channels, half, 1, 1, 1), (in_channels, half, 1, 1, 1)] + num_blocks * block + [(channels, channels, 1, 1, 1)]


def check_neck() -> None:
    """Check that the neck has the layers of the paper, the shapes, the paths and the options."""
    in_channels, in_strides = [256, 512, 1024], [8, 16, 32]
    neck = CSPNeXtPAFPN(in_channels, in_strides).eval()
    expected = [(512, 256, 1, 1, 1), (1024, 512, 1, 1, 1)]
    expected += layer_convs(512, 256, 3) + layer_convs(1024, 512, 3)
    expected += [(256, 256, 3, 2, 1), (512, 512, 3, 2, 1)]
    expected += layer_convs(512, 512, 3) + layer_convs(1024, 1024, 3)
    expected += [(256, 256, 3, 1, 1), (512, 256, 3, 1, 1), (1024, 256, 3, 1, 1)]
    print(f"neck: {len(convs(neck))} convolutions, {sum(p.numel() for p in neck.parameters())} parameters, out_channels {neck.out_channels}, out_strides {neck.out_strides}")
    assert convs(neck) == expected and neck.out_channels == [256] * 3 and neck.out_strides == in_strides

    # every output keeps the size of its input, also of inputs that are not multiples of the stride
    for height, width in [(320, 256), (256, 384), (65, 97)]:
        features = [torch.randn(1, c, -(-height // s), -(-width // s)) for c, s in zip(in_channels, in_strides)]
        outputs = neck(features)
        assert [tuple(o.shape) for o in outputs] == [(1, 256, f.shape[2], f.shape[3]) for f in features]

    # the paths: every output depends on the highest and on the lowest resolution input
    features = [torch.randn(1, c, 256 // s, 256 // s) for c, s in zip(in_channels, in_strides)]
    first = neck(features)

    for level in [0, 2]:
        changed = list(features)
        changed[level] = changed[level] + 1
        second = neck(changed)
        assert all(not torch.equal(a, b) for a, b in zip(first, second)), level

    # the gradient reaches every weight
    neck.train()
    sum(o.sum() for o in neck([torch.randn(2, c, 128 // s, 128 // s) for c, s in zip(in_channels, in_strides)])).backward()
    missing = [name for name, p in neck.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print(f"parameters without gradient: {missing}")
    assert not missing

    # four levels, and the options
    four = CSPNeXtPAFPN([32, 64, 128, 256], [4, 8, 16, 32], out_channels=64, num_blocks=1, norm="gn", activation=nn.ReLU)
    outputs = four([torch.randn(1, c, 64 // s, 64 // s) for c, s in zip([32, 64, 128, 256], [4, 8, 16, 32])])
    print("four levels with out_channels 64:", [tuple(o.shape) for o in outputs])
    assert four.out_channels == [64] * 4 and [o.shape[1] for o in outputs] == [64] * 4
    assert not any(isinstance(m, (nn.BatchNorm2d, nn.SiLU)) for m in four.modules())


def main():
    """Check the CSPNeXtPAFPN neck against the paper.

    Usage: uv run python -m tests.engine.models.neck.cspnextpafpn
    """
    check_neck()


if __name__ == "__main__":
    main()
