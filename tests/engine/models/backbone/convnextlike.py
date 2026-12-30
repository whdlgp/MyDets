import torch
from torch import nn
from torchvision.models import convnext_tiny

from engine.models.backbone.convnextlike import ConvNeXtLike


def check_backbone() -> None:
    """Check that the backbone has the layers of the tiny size, the shapes, the initialization and the options."""
    backbone = ConvNeXtLike().eval()
    convs = [m for m in backbone.modules() if isinstance(m, nn.Conv2d)]
    parameters = sum(p.numel() for p in backbone.parameters())
    expected = sum(p.numel() for p in convnext_tiny().features.parameters())
    print(f"ConvNeXtLike: {len(convs)} convolutions, {parameters} parameters, out_channels {backbone.out_channels}, out_strides {backbone.out_strides}")
    assert parameters == expected and backbone.out_channels == [192, 384, 768] and backbone.out_strides == [8, 16, 32]

    # shapes
    for height, width in [(320, 256), (256, 384)]:
        features = backbone(torch.randn(1, 3, height, width))
        assert [tuple(f.shape) for f in features] == [(1, c, height // s, width // s) for c, s in zip(backbone.out_channels, backbone.out_strides)]

    # the probability of skipping a block rises from the first one to the last one
    drops = [block.drop.p for stage in backbone.stages for block in list(stage)[1:]]
    print(f"stochastic depth of {len(drops)} blocks: {drops[0]:.3f} to {drops[-1]:.3f}")
    assert len(drops) == 18 and drops == sorted(drops) and drops[0] == 0 and abs(drops[-1] - 0.1) < 1e-6

    # every norm and the activation options, where the gradient reaches every weight
    for norm in ["ln", "gn", "bn"]:
        small = ConvNeXtLike((1, 1, 1, 1), (16, 32, 48, 64), stochastic_depth=0.0, norm=norm, activation=nn.SiLU)
        sum(f.sum() for f in small(torch.randn(2, 3, 64, 64))).backward()
        missing = [name for name, p in small.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
        print(f"{norm}: parameters without gradient {missing}")
        assert not missing and not any(isinstance(m, nn.GELU) for m in small.modules())

    # freeze
    backbone.freeze()
    backbone.train()
    assert not backbone.training and not any(p.requires_grad for p in backbone.parameters())


def main():
    """Check the ConvNeXtLike backbone.

    Usage: uv run python -m tests.engine.models.backbone.convnextlike
    """
    check_backbone()


if __name__ == "__main__":
    main()
