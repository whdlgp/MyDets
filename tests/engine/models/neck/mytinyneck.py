import torch
from torch import nn

from engine.models.neck.mytinyneck import MyTinyNeck


def check_neck() -> None:
    """Check the layers, the shapes and the options of the neck."""
    in_channels, in_strides = [192, 384, 768], [8, 16, 32]
    neck = MyTinyNeck(in_channels, in_strides).eval()
    convs = [(m.in_channels, m.out_channels, m.kernel_size[0], m.stride[0]) for m in neck.modules() if isinstance(m, nn.Conv2d)]
    print(f"MyTinyNeck: {convs}, out_channels {neck.out_channels}, out_strides {neck.out_strides}")
    assert convs == [(768, 256, 3, 1), (256, 256, 3, 2)] and neck.out_channels == [256] and neck.out_strides == [64]

    # a single output with half the resolution of the last input
    features = [torch.randn(1, c, 448 // s, 320 // s) for c, s in zip(in_channels, in_strides)]
    outputs = neck(features)
    print("outputs", [tuple(o.shape) for o in outputs])
    assert [tuple(o.shape) for o in outputs] == [(1, 256, 7, 5)]

    # the resolution is kept with a stride of 1
    kept = MyTinyNeck(in_channels, in_strides, stride=1)
    outputs = kept(features)
    print("stride 1:", [tuple(o.shape) for o in outputs], "out_strides", kept.out_strides)
    assert [tuple(o.shape) for o in outputs] == [(1, 256, 14, 10)] and kept.out_strides == [32]

    # every norm and the activation options
    for norm, layer in [("ln", nn.LayerNorm), ("gn", nn.GroupNorm), ("bn", nn.BatchNorm2d)]:
        chosen = MyTinyNeck(in_channels, in_strides, out_channels=64, norm=norm, activation=nn.SiLU)
        assert sum(isinstance(m, layer) for m in chosen.modules()) == 2 and not any(isinstance(m, nn.ReLU) for m in chosen.modules())
        assert chosen(features)[0].shape == (1, 64, 7, 5)


def main():
    """Check the MyTinyNeck neck.

    Usage: uv run python -m tests.engine.models.neck.mytinyneck
    """
    check_neck()


if __name__ == "__main__":
    main()
