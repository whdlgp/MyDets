import torch
from torch import nn

from engine.common.structures import Targets
from engine.models.backbone.basic import BasicBackbone
from engine.models.builder import Builder
from engine.models.head.basic import BasicHead
from engine.models.neck.basic import BasicNeck


def check_backbone() -> None:
    """Check the shapes, the options and the gradient of the basic backbone."""
    # the default backbone halves the resolution five times
    backbone = BasicBackbone().eval()
    print(f"default: out_channels {backbone.out_channels}, out_strides {backbone.out_strides}")

    for height, width in [(320, 256), (65, 97)]:
        features = backbone(torch.randn(2, 3, height, width))
        print(f"input {height}x{width} -> {len(features)} feature map of {tuple(features[0].shape)}")
        assert len(features) == 1 and features[0].shape == (2, 128, -(-height // 32), -(-width // 32))

    assert backbone.out_channels == [128] and backbone.out_strides == [32]

    # the widths set the stages
    small = BasicBackbone(widths=(8, 16))
    features = small(torch.randn(1, 3, 64, 64))
    print(f"widths (8, 16): out_channels {small.out_channels}, out_strides {small.out_strides}, feature map {tuple(features[0].shape)}")
    assert small.out_channels == [16] and small.out_strides == [4] and features[0].shape == (1, 16, 16, 16)

    # the activation class is used in every stage
    silu = BasicBackbone(activation=nn.SiLU)
    count = sum(isinstance(m, nn.SiLU) for m in silu.modules())
    print(f"activation SiLU: {count} SiLU modules, ReLU: {sum(isinstance(m, nn.ReLU) for m in silu.modules())}")
    assert count == 5 and not any(isinstance(m, nn.ReLU) for m in silu.modules())

    # the gradient reaches every weight
    backbone.train()
    backbone(torch.randn(2, 3, 64, 64))[0].sum().backward()
    missing = [name for name, p in backbone.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print(f"parameters without gradient: {missing}")
    assert not missing


def check_neck() -> None:
    """Check the channels, the sizes, the options and the gradient of the basic neck."""
    # every level gets the same channels and keeps its size
    in_channels, in_strides = [64, 128, 256], [8, 16, 32]
    neck = BasicNeck(in_channels, in_strides).eval()
    features = [torch.randn(2, c, 40 // (s // 8), 32 // (s // 8)) for c, s in zip(in_channels, in_strides)]
    outputs = neck(features)
    print(f"in_channels {in_channels} -> out_channels {neck.out_channels}, out_strides {neck.out_strides}")
    print("feature maps", [tuple(f.shape) for f in features], "->", [tuple(o.shape) for o in outputs])
    assert neck.out_channels == [32, 32, 32] and neck.out_strides == in_strides
    assert [o.shape for o in outputs] == [(2, 32, f.shape[2], f.shape[3]) for f in features]

    # a single level, and the options
    single = BasicNeck([64], [8], out_channels=24, activation=nn.GELU)
    output = single([torch.randn(1, 64, 10, 12)])[0]
    print(f"single level with out_channels 24: out_channels {single.out_channels}, output {tuple(output.shape)}, GELU modules {sum(isinstance(m, nn.GELU) for m in single.modules())}")
    assert single.out_channels == [24] and output.shape == (1, 24, 10, 12) and any(isinstance(m, nn.GELU) for m in single.modules())

    # the gradient reaches every weight of every level
    neck.train()
    sum(o.sum() for o in neck([f.clone() for f in features])).backward()
    missing = [name for name, p in neck.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print(f"parameters without gradient: {missing}")
    assert not missing


GRID = (4, 6)


def perfect_outputs(target: Targets, num_classes: int) -> dict[str, torch.Tensor]:
    """Build the raw outputs that predict one ground truth box exactly, with a strong score only at its center cell."""
    height, width = GRID
    cx, cy, w, h = target.boxes[0].tolist()
    column, row = int(cx * width), int(cy * height)
    scores = torch.full((1, num_classes, height, width), -20.0)
    scores[0, target.labels[0], row, column] = 20.0
    boxes = torch.zeros(1, 4, height, width)
    boxes[0, :, row, column] = torch.logit(torch.tensor([cx * width - column, cy * height - row, w, h]))
    return {"scores": scores, "boxes": boxes}


def check_head() -> None:
    """Check the outputs, the decoding, the loss and the gradient of the basic head."""
    head = BasicHead([32], [8], 3, top_k=5)

    # the outputs have one score per class and four box values in every cell
    outputs = head([torch.randn(2, 32, *GRID)])
    print("outputs", {name: tuple(value.shape) for name, value in outputs.items()})
    assert outputs["scores"].shape == (2, 3, *GRID) and outputs["boxes"].shape == (2, 4, *GRID)

    # more than one feature map is refused
    try:
        BasicHead([32, 32], [8, 16], 3)
    except ValueError as error:
        print("two feature maps:", error)
        assert "single feature map" in str(error)
    else:
        raise AssertionError("two feature maps were accepted")

    # decode returns at most top_k detections per image, sorted by score, with valid normalized boxes
    detections = head.decode(outputs)
    print(f"decode of random outputs: {[len(d.scores) for d in detections]} detections, best scores {detections[0].scores[:3].tolist()}")
    assert len(detections) == 2 and all(len(d.scores) <= 5 for d in detections)
    assert all((d.scores[:-1] >= d.scores[1:]).all() and ((d.boxes >= 0) & (d.boxes <= 1)).all() for d in detections)

    # the loss on a ground truth box is zero for the perfect outputs and large for random ones, and decode gives the box back
    target = Targets(torch.tensor([[0.55, 0.30, 0.20, 0.40]]), torch.tensor([2]), {})
    perfect = perfect_outputs(target, 3)
    good = head.loss(perfect, [target], {})
    bad = head.loss({"scores": outputs["scores"][:1], "boxes": outputs["boxes"][:1]}, [target], {})
    print("loss of the perfect outputs", {k: round(v.item(), 5) for k, v in good.items()}, "of random outputs", {k: round(v.item(), 3) for k, v in bad.items()})
    assert good["loss"] < 1e-3 and bad["loss"] > 1.0 and torch.isclose(good["loss"], good["cls"] + good["box"], atol=1e-6)
    detected = head.decode(perfect)[0]
    print(f"decode of the perfect outputs: best box {detected.boxes[0].tolist()}, score {detected.scores[0].item():.3f}, label {detected.labels[0].item()}, the other {len(detected.scores) - 1} detections score at most {detected.scores[1:].max().item():.1e}")
    assert detected.labels[0] == 2 and torch.allclose(detected.boxes[0], target.boxes[0], atol=1e-5) and detected.scores[1:].max() < 1e-6

    # a score next to a stronger one is not a peak, so it is not a detection
    near = perfect["scores"].clone()
    near[0, 2, 1, 2] = 5.0
    near_scores = head.decode({"scores": near, "boxes": perfect["boxes"]})[0].scores
    print(f"a score of {torch.sigmoid(torch.tensor(5.0)).item():.3f} next to the peak: detection scores {[round(s, 3) for s in near_scores.tolist()]}")
    assert near_scores[0] == 1.0 and not (near_scores > 0.5)[1:].any()

    # images without objects still give a loss, and the gradient reaches every weight
    empty = Targets(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), {})
    head.train()
    losses = head.loss(head([torch.randn(2, 32, *GRID)]), [empty, Targets(torch.tensor([[0.2, 0.7, 0.3, 0.3]]), torch.tensor([0]), {"ignore_boxes": torch.zeros(0, 4)})], {"epoch": 3})
    losses["loss"].backward()
    missing = [name for name, p in head.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print("loss with an empty image", {k: round(v.item(), 3) for k, v in losses.items()}, "parameters without gradient:", missing)
    assert torch.isfinite(losses["loss"]) and not missing


CONFIG = {
    "backbone": {"type": "BasicBackbone", "args": {"widths": [8, 16, 32], "activation": {"type": "SiLU"}}},
    "neck": {"type": "BasicNeck", "args": {"out_channels": 24, "activation": {"type": "LeakyReLU", "args": {"negative_slope": 0.2}}}},
    "head": {"type": "BasicHead", "args": {"top_k": 7}}
}


class ThinBackbone(BasicBackbone):
    """A backbone of a user, added to the builder."""

    def __init__(self) -> None:
        super().__init__(widths=(4, 8, 16))


def raises(builder: Builder, config: dict) -> str:
    """Build a detector that must fail and return the error message."""
    try:
        builder.build(config, 3)
    except ValueError as error:
        return str(error)

    raise AssertionError("the detector was built")


def check_builder() -> None:
    """Check that the builder connects the modules from a config and refuses wrong names."""
    builder = Builder()
    backbones = [c.__name__ for c in builder.backbones]
    necks = [c.__name__ for c in builder.necks]
    heads = [c.__name__ for c in builder.heads]
    print("implementations:", backbones, necks, heads, "activations:", [c.__name__ for c in builder.activations])

    # the modules are built from the config and connected in order
    detector = builder.build(CONFIG, 3)
    backbone = detector.backbone
    neck = detector.neck
    head = detector.head
    print(f"backbone out_channels {backbone.out_channels}, out_strides {backbone.out_strides}")
    print(f"neck     in_channels {neck.in_channels}, in_strides {neck.in_strides} -> out_channels {neck.out_channels}, out_strides {neck.out_strides}")
    print(f"head     in_channels {head.in_channels}, in_strides {head.in_strides}, num_classes {head.num_classes}, top_k {head.top_k}")
    assert neck.in_channels == backbone.out_channels == [32] and neck.in_strides == backbone.out_strides == [8]
    assert head.in_channels == neck.out_channels == [24] and head.in_strides == neck.out_strides == [8] and head.num_classes == 3 and head.top_k == 7

    # the list of yaml became the tuple, and each activation block became its class with its args
    convs = sum(isinstance(m, nn.Conv2d) for m in backbone.modules())
    silu = sum(isinstance(m, nn.SiLU) for m in backbone.modules())
    slopes = [m.negative_slope for m in neck.modules() if isinstance(m, nn.LeakyReLU)]
    print(f"widths [8, 16, 32] -> {convs} convolutions, SiLU modules {silu}, LeakyReLU slopes of the neck {slopes}")
    assert convs == 3 and silu == 3 and slopes == [0.2]

    # the detector runs from the images to the raw outputs
    outputs = detector(torch.randn(2, 3, 64, 96))
    print("outputs", {name: tuple(value.shape) for name, value in outputs.items()})
    assert outputs["scores"].shape == (2, 3, 8, 12)

    # a section without args uses the defaults
    default = builder.build({"backbone": {"type": "BasicBackbone"}, "neck": {"type": "BasicNeck"}, "head": {"type": "BasicHead"}}, 5)
    print(f"no args: backbone out_strides {default.backbone.out_strides}, neck out_channels {default.neck.out_channels}, head num_classes {default.head.num_classes}")
    assert default.backbone.out_strides == [32] and default.neck.out_channels == [32] and default.head.num_classes == 5

    # wrong names are refused with the choices
    unknown_type = raises(builder, CONFIG | {"neck": {"type": "NoSuchNeck"}})
    unknown_activation = raises(builder, CONFIG | {"backbone": {"type": "BasicBackbone", "args": {"activation": {"type": "Mish"}}}})
    print("unknown type:", unknown_type)
    print("unknown activation:", unknown_activation)
    assert "unknown type NoSuchNeck" in unknown_type and "BasicNeck" in unknown_type
    assert "unknown type Mish" in unknown_activation and "SiLU" in unknown_activation

    # a class of a user is built after it is added to the builder
    builder.backbones.append(ThinBackbone)
    thin = builder.build(CONFIG | {"backbone": {"type": "ThinBackbone"}}, 3)
    print(f"added ThinBackbone: out_channels {thin.backbone.out_channels}, neck in_channels {thin.neck.in_channels}")
    assert thin.backbone.out_channels == [16] and thin.neck.in_channels == [16]


def main():
    """Show what the basic backbone, neck and head do, and how the builder connects them.

    Usage: uv run python -m tests.engine.models.models
    """
    for name, check in [("backbone", check_backbone), ("neck", check_neck), ("head", check_head), ("builder", check_builder)]:
        print(f"\n[{name}]")
        check()


if __name__ == "__main__":
    main()
