from itertools import permutations
import math

import torch
from torch import nn

from engine.common.structures import Targets
from engine.models.head.dfinedecoderlike import DFINEDecoderLike


def make_targets() -> list[Targets]:
    """Make the ground truth of two images, with three boxes and one box."""
    first = Targets(torch.tensor([[0.5, 0.5, 0.2, 0.3], [0.3, 0.4, 0.1, 0.1], [0.7, 0.6, 0.3, 0.2]]), torch.tensor([1, 2, 3]), {})
    second = Targets(torch.tensor([[0.2, 0.2, 0.1, 0.2]]), torch.tensor([4]), {})
    return [first, second]


def reference_cost(logits: torch.Tensor, box: torch.Tensor, target: Targets, gt: int) -> float:
    """Compute the matching cost of a query and a ground truth box, written out without tensors."""
    p = torch.sigmoid(logits[target.labels[gt]]).item()
    focal = 0.25 * (1 - p) ** 2 * -math.log(p + 1e-8) - 0.75 * p ** 2 * -math.log(1 - p + 1e-8)
    cx, cy, w, h = box.tolist()
    gx, gy, gw, gh = target.boxes[gt].tolist()
    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    a1, b1, a2, b2 = gx - gw / 2, gy - gh / 2, gx + gw / 2, gy + gh / 2
    inter = max(min(x2, a2) - max(x1, a1), 0) * max(min(y2, b2) - max(y1, b1), 0)
    union = w * h + gw * gh - inter
    enclose = (max(x2, a2) - min(x1, a1)) * (max(y2, b2) - min(y1, b1))
    giou = inter / union - (enclose - union) / enclose
    return 5 * (abs(cx - gx) + abs(cy - gy) + abs(w - gw) + abs(h - gh)) + 2 * focal - 2 * giou


def check_layers() -> None:
    """Check the parameters of the official m size, the bins and the initial boxes."""
    head = DFINEDecoderLike([256, 256, 256], [8, 16, 32], 80)
    parameters = sum(p.numel() for p in head.parameters())
    print(f"head: {len(head.layers)} layers, {parameters} parameters")

    # the parameters of the official m size, without its two constants up and reg_scale
    assert parameters == 5764396

    # the bins of reg_scale 4 are symmetric, with the outer ones at -4, -2 and 2, 4
    half = [-4, -2, -1.78813, -1.59122, -1.40822, -1.23815, -1.08008, -0.93318, -0.79666, -0.66977, -0.55185, -0.44225, -0.34039, -0.24573, -0.15775, -0.07599]
    expected = torch.tensor(half + [0] + [-value for value in reversed(half)])
    print(f"bins: {[round(value, 5) for value in head.bins[:4].tolist()]} ... {[round(value, 5) for value in head.bins[-4:].tolist()]}")
    assert head.bins.shape == (33,) and torch.allclose(head.bins, expected, atol=1e-5)

    # at first every layer has the first boxes, and the distillation is zero
    head.train()
    features = [torch.randn(2, 256, 64 // 2 ** i, 64 // 2 ** i) for i in range(3)]
    outputs = head(features, make_targets())
    losses = head.loss(outputs, make_targets(), {})
    same = all(torch.allclose(boxes, outputs["pre_boxes"], atol=1e-6) for boxes in list(outputs["aux_boxes"]) + [outputs["boxes"]])
    print(f"initial: every layer has the first boxes {same}, ddf {losses['ddf'].item()}")
    assert same and losses["ddf"] == 0

    # every input feature map has the same channels and its own number of points
    for in_channels, num_points in [([128, 256], (3, 6)), ([256, 256], (3, 6, 3))]:
        try:
            DFINEDecoderLike(in_channels, [8, 16], 80, num_points=num_points)
        except ValueError as error:
            print("refused:", error)
        else:
            raise AssertionError(f"{in_channels} with {num_points} was accepted")

    # other channels than hidden_channels go through a projection
    projected = DFINEDecoderLike([384, 384, 384], [8, 16, 32], 80)
    assert isinstance(projected.projections[0][0], nn.Conv2d) and isinstance(head.projections[0], nn.Identity)


def check_outputs() -> None:
    """Check the outputs of training and eval, and the denoising queries."""
    head = DFINEDecoderLike([64, 64], [16, 32], 5, hidden_channels=64, ffn_channels=128, num_layers=3, num_points=(4, 4), num_queries=20, num_denoising=10)
    features = [torch.randn(2, 64, 8, 12), torch.randn(2, 64, 4, 6)]
    targets = make_targets()

    # training outputs, with the denoising groups of the ground truth
    head.train()
    outputs = head(features, targets)
    shapes = {name: tuple(value.shape) for name, value in outputs.items()}
    print("train outputs", shapes)
    assert shapes["logits"] == (2, 20, 5) and shapes["corners"] == (2, 20, 4 * 33) and shapes["aux_boxes"] == (2, 2, 20, 4)
    assert shapes["dn_logits"] == (3, 2, 18, 5) and shapes["dn_pre_boxes"] == (2, 18, 4)

    # three groups of the three boxes, each positive then negative, seeing only their own group, and the queries seeing none of them
    queries, reference, mask = head.denoise(targets)
    groups = torch.arange(18) // 6
    print(f"denoising: queries {tuple(queries.shape)}, reference {tuple(reference.shape)}, mask {tuple(mask.shape)}")
    assert queries.shape == (2, 18, 64) and reference.shape == (2, 18, 4) and mask.shape == (38, 38)
    assert torch.equal(mask[:18, :18], groups[:, None] != groups[None]) and mask[18:, :18].all() and not mask[:, 18:].any()

    # the padding of the second image has no query content
    assert not queries[1, 1:3].any() and queries[1, 0].any() and queries[1, 3].any()

    # without ground truth boxes, no denoising queries
    empty = [Targets(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), {})] * 2
    assert head.denoise(empty) is None and "dn_logits" not in head(features, empty)

    # eval outputs of the last layer only
    head.eval()
    outputs = head(features)
    print("eval outputs", {name: tuple(value.shape) for name, value in outputs.items()})
    assert list(outputs) == ["logits", "boxes"] and outputs["logits"].shape == (2, 20, 5)


def check_matching() -> None:
    """Check the Hungarian matching against every permutation, and the united matching."""
    head = DFINEDecoderLike([64], [32], 4, hidden_channels=64, num_points=(4,), num_queries=5)
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(1, 5, 4, generator=generator)
    boxes = torch.cat([0.2 + 0.6 * torch.rand(1, 5, 2, generator=generator), 0.05 + 0.3 * torch.rand(1, 5, 2, generator=generator)], dim=-1)
    target = Targets(torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.6, 0.5, 0.1, 0.3], [0.5, 0.7, 0.3, 0.1]]), torch.tensor([0, 2, 2]), {})
    rows, columns = head.match(logits, boxes, [target])[0]

    best = min(permutations(range(5), 3), key=lambda queries: sum(reference_cost(logits[0, q], boxes[0, q], target, g) for g, q in enumerate(queries)))
    got = [rows[columns == g].item() for g in range(3)]
    print(f"matching: queries {got} for the boxes 0, 1, 2, every permutation {list(best)}")
    assert got == list(best) and rows.tolist() == sorted(rows.tolist())

    # the united matching keeps the ground truth matched most often to each query
    matchings = [
        [(torch.tensor([0, 1]), torch.tensor([0, 1]))],
        [(torch.tensor([0, 1]), torch.tensor([0, 2]))],
        [(torch.tensor([0, 3]), torch.tensor([1, 2]))]
    ]
    united_rows, united_columns = head.unite(matchings)[0]
    united = dict(zip(united_rows.tolist(), united_columns.tolist()))
    print(f"united: {united}")
    assert united[0] == 0 and united[3] == 2 and united[1] in (1, 2) and len(united) == 3


def check_loss_decode() -> None:
    """Check the losses of training and eval, the gradients and the decoding."""
    head = DFINEDecoderLike([64, 64], [16, 32], 5, hidden_channels=64, ffn_channels=128, num_layers=3, num_points=(4, 4), num_queries=20, num_denoising=10)
    features = [torch.randn(2, 64, 8, 12), torch.randn(2, 64, 4, 6)]
    targets = make_targets()

    # random last linears instead of zeros, so that the layers differ and the gradient reaches the linears before them
    for mlp in [head.enc_box, head.pre_box] + list(head.box_heads) + [estimator.mlp for estimator in head.estimators]:
        nn.init.normal_(mlp[-2].weight, 0.0, 0.05)

    head.train()
    losses = head.loss(head(features, targets), targets, {})
    print("train losses", {name: round(value.item(), 4) for name, value in losses.items()})
    assert list(losses) == ["loss", "vfl", "l1", "giou", "fgl", "ddf"] and all(torch.isfinite(value) for value in losses.values())
    assert torch.isclose(losses["loss"], sum(value for name, value in losses.items() if name != "loss")) and losses["ddf"] > 0

    losses["loss"].backward()
    missing = [name for name, p in head.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print(f"parameters without gradient: {missing}")
    assert not missing

    # use_mal changes only the class loss, to the matchability-aware loss
    mal_head = DFINEDecoderLike([64, 64], [16, 32], 5, hidden_channels=64, ffn_channels=128, num_layers=3, num_points=(4, 4), num_queries=20, num_denoising=10, use_mal=True)
    mal_head.load_state_dict(head.state_dict())

    with torch.no_grad():
        outputs = head(features, targets)

    varifocal = head.loss(outputs, targets, {})
    mal = mal_head.loss(outputs, targets, {})
    print("use_mal losses", {name: round(value.item(), 4) for name, value in mal.items()})
    assert list(mal) == ["loss", "mal", "l1", "giou", "fgl", "ddf"] and all(torch.equal(mal[name], varifocal[name]) for name in ["l1", "giou", "fgl", "ddf"])

    # at probability 0.5: a query on its box gives -log 0.5, an unmatched one 0.5 ** 1.5 * -log 0.5
    box = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]]])
    single = Targets(box[0, :1], torch.tensor([0]), {})
    pairs = mal_head.gather([(torch.tensor([0]), torch.tensor([0]))], [single])
    value = mal_head.varifocal(torch.zeros(1, 2, 1), box, pairs, 1.0)
    expected = math.log(2) * (1 + 0.5 ** 1.5)
    print(f"matchability-aware loss of one matched and one unmatched query: {value.item():.4f}, expected {expected:.4f}")
    assert abs(value.item() - expected) < 1e-5

    # an image without objects
    empty = Targets(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), {})
    losses = head.loss(head(features, [empty, targets[1]]), [empty, targets[1]], {})
    nothing = head.loss(head(features, [empty, empty]), [empty, empty], {})
    print("with an empty image", {name: round(value.item(), 4) for name, value in losses.items()}, "without objects", {name: round(value.item(), 4) for name, value in nothing.items()})
    assert all(torch.isfinite(value) for value in list(losses.values()) + list(nothing.values())) and nothing["l1"] == 0

    # eval outputs give the losses of the last layer
    head.eval()

    with torch.no_grad():
        outputs = head(features)

    losses = head.loss(outputs, targets, {})
    print("eval losses", {name: round(value.item(), 4) for name, value in losses.items()})
    assert list(losses) == ["loss", "vfl", "l1", "giou"]

    # the highest scores over the queries and the classes, with the box of their query
    outputs = {"logits": torch.full((1, 3, 5), -10.0), "boxes": torch.rand(1, 3, 4)}
    outputs["logits"][0, 2, 1] = 5.0
    outputs["logits"][0, 2, 4] = 3.0
    outputs["logits"][0, 0, 1] = 1.0
    detection = head.decode(outputs, max_detections=3)[0]
    print(f"decode: labels {detection.labels.tolist()}, scores {[round(s, 4) for s in detection.scores.tolist()]}")
    assert detection.labels.tolist() == [1, 4, 1] and torch.equal(detection.boxes[:2], outputs["boxes"][0, [2, 2]]) and torch.equal(detection.boxes[2], outputs["boxes"][0, 0])
    assert torch.allclose(detection.scores, torch.sigmoid(torch.tensor([5.0, 3.0, 1.0])))
    assert len(head.decode({"logits": torch.zeros(2, 20, 5), "boxes": torch.zeros(2, 20, 4)})[1].scores) == 100


def main():
    """Check the DFINEDecoderLike head against the paper and the official m size.

    Usage: uv run python -m tests.engine.models.head.dfinedecoderlike
    """
    check_layers()
    check_outputs()
    check_matching()
    check_loss_decode()


if __name__ == "__main__":
    main()
