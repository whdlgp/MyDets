import torch
from torch import nn

from engine.models.neck.hybridencoder import HybridEncoder


def convs(module: nn.Module) -> list[tuple[int, int, int, int, int]]:
    """List (in, out, kernel, stride, groups) of the convolutions of a module in order."""
    return [(m.in_channels, m.out_channels, m.kernel_size[0], m.stride[0], m.groups) for m in module.modules() if isinstance(m, nn.Conv2d)]


def elan_convs(channels: int, hidden: int, num_blocks: int) -> list[tuple[int, int, int, int, int]]:
    """List the convolutions of an ELAN block of the neck: the input, the two CSP stages and the output."""
    block = [(hidden, hidden, 3, 1, 1), (hidden, hidden, 1, 1, 1)]
    stage1 = [(channels, hidden, 1, 1, 1), (channels, hidden, 1, 1, 1)] + num_blocks * block + [(hidden, hidden, 3, 1, 1)]
    stage2 = [(hidden, hidden, 1, 1, 1), (hidden, hidden, 1, 1, 1)] + num_blocks * block + [(hidden, hidden, 3, 1, 1)]
    return [(2 * channels, 2 * channels, 1, 1, 1)] + stage1 + stage2 + [(2 * channels + 2 * hidden, channels, 1, 1, 1)]


def check_neck() -> None:
    """Check that the neck has the layers of the paper and the official m size, the shapes, the paths and the options."""
    in_channels, in_strides = [384, 768, 1536], [8, 16, 32]
    neck = HybridEncoder(in_channels, in_strides).eval()
    expected = [(384, 256, 1, 1, 1), (768, 256, 1, 1, 1), (1536, 256, 1, 1, 1)]
    expected += [(256, 256, 1, 1, 1)] * 2
    expected += elan_convs(256, 128, 2) * 2
    expected += [(256, 256, 1, 1, 1), (256, 256, 3, 2, 256)] * 2
    expected += elan_convs(256, 128, 2) * 2
    parameters = sum(p.numel() for p in neck.parameters())
    print(f"neck: {len(convs(neck))} convolutions, {parameters} parameters, out_channels {neck.out_channels}, out_strides {neck.out_strides}")
    assert convs(neck) == expected and neck.out_channels == [256] * 3 and neck.out_strides == in_strides

    # the parameters of the official m size
    assert parameters == 7799040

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

    # four levels, and the options of the s size
    four = HybridEncoder([32, 64, 128, 256], [4, 8, 16, 32], out_channels=64, ffn_channels=128, num_heads=4, num_blocks=1, expansion=0.5, activation=nn.ReLU, transformer_activation=nn.SiLU)
    outputs = four([torch.randn(1, c, 64 // s, 64 // s) for c, s in zip([32, 64, 128, 256], [4, 8, 16, 32])])
    print("four levels with out_channels 64:", [tuple(o.shape) for o in outputs])
    assert four.out_channels == [64] * 4 and [o.shape[1] for o in outputs] == [64] * 4
    assert convs(four.top_down[0]) == elan_convs(64, 16, 1)
    assert isinstance(four.transformer.act, nn.SiLU) and not any(isinstance(m, (nn.SiLU, nn.GELU)) for m in four.top_down.modules())


def main():
    """Check the HybridEncoder neck against the paper and the official m size.

    Usage: uv run python -m tests.engine.models.neck.hybridencoder
    """
    check_neck()


if __name__ == "__main__":
    main()
