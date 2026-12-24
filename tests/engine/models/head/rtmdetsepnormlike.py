import math

import torch
from torch import nn

from engine.common.structures import Targets
from engine.models.head.rtmdetsepnormlike import RTMDetSepNormLike


def convs(module: nn.Module) -> list[tuple[int, int, int, int, int]]:
    """List (in, out, kernel, stride, groups) of the convolutions of a module in order, and none of them has a bias unless it is the last one of a head."""
    return [(m.in_channels, m.out_channels, m.kernel_size[0], m.stride[0], m.groups) for m in module.modules() if isinstance(m, nn.Conv2d)]


def make_outputs(head: RTMDetSepNormLike, batch: int, size: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    """Make random raw outputs, with distances of 5 to 60 pixels."""
    outputs = {}

    for i, stride in enumerate(head.in_strides):
        cells = size // stride
        outputs[f"cls_{i}"] = torch.randn(batch, head.num_classes, cells, cells, generator=generator)
        outputs[f"reg_{i}"] = 5 + 55 * torch.rand(batch, 4, cells, cells, generator=generator)

    return outputs


def reference_assign(scores, boxes, points, gt_boxes, gt_labels, gt_mask):
    """Assign the points with loops, on the formula of the design doc and in float64."""
    batch, count = scores.shape[:2]
    positive = torch.zeros(batch, count, dtype=torch.bool)
    best = torch.zeros(batch, count, dtype=torch.long)
    best_iou = torch.zeros(batch, count)

    for b in range(batch):
        owners = {}

        for g in range(gt_boxes.shape[1]):
            if not gt_mask[b, g]:
                continue

            x1, y1, x2, y2 = gt_boxes[b, g].double().tolist()
            rows = []

            for p in range(count):
                px, py = points[p].double().tolist()
                bx1, by1, bx2, by2 = boxes[b, p].double().tolist()
                inter = max(min(x2, bx2) - max(x1, bx1), 0) * max(min(y2, by2) - max(y1, by1), 0)
                union = (x2 - x1) * (y2 - y1) + max(bx2 - bx1, 0) * max(by2 - by1, 0) - inter
                iou = inter / union
                inside = min(px - x1, py - y1, x2 - px, y2 - py) > 1e-9
                rows.append((float(scores[b, p, gt_labels[b, g]]) * iou ** 6, p, iou, inside))

            # the top 13 by the metric first, and of them the points inside the box with an overlap
            for metric, p, iou, inside in sorted(rows, reverse=True)[:13]:
                if inside and metric > 0:
                    owners.setdefault(p, []).append((g, iou))

        for p, found in owners.items():
            g, iou = max(found, key=lambda item: item[1])
            positive[b, p], best[b, p], best_iou[b, p] = True, g, iou

    return positive, best, best_iou


def check_head() -> None:
    """Check the layers, the outputs, the assigner, the loss and the decoding of the head."""
    head = RTMDetSepNormLike([128, 128, 128], [8, 16, 32], 3)
    generator = torch.Generator().manual_seed(0)

    # the layers: the convolutions are shared by the levels, the norms and the predictions are not
    layers = [(128, 128, 3, 1, 1)] * 4 + [(128, 3, 1, 1, 1)] * 3 + [(128, 4, 1, 1, 1)] * 3
    batch_norms = sum(isinstance(m, (nn.GroupNorm, nn.BatchNorm2d)) for m in head.modules())
    print(f"head: {len(convs(head))} convolutions, {batch_norms} norm layers, {sum(p.numel() for p in head.parameters())} parameters")
    assert sorted(convs(head)) == sorted(layers) and batch_norms == 12

    # the initialization
    weights = torch.cat([m.weight.flatten() for m in head.modules() if isinstance(m, nn.Conv2d)])
    bias = head.cls_preds[0].bias[0].item()
    print(f"conv weights mean {weights.mean().item():.5f} std {weights.std().item():.5f}, cls bias {bias:.4f}, reg bias {head.reg_preds[0].bias.tolist()}")
    assert abs(weights.mean()) < 1e-3 and abs(weights.std() - 0.01) < 1e-3 and abs(bias + 4.5951) < 1e-3 and not head.reg_preds[0].bias.any()

    # the distances are multiplied by the stride
    for pred in head.reg_preds:
        nn.init.zeros_(pred.weight)
        nn.init.constant_(pred.bias, 1.0)

    outputs = head([torch.randn(2, 128, 40 // 2 ** i, 40 // 2 ** i) for i in range(3)])
    print("outputs", {name: tuple(value.shape) for name, value in outputs.items()}, "reg values", [outputs[f"reg_{i}"].unique().tolist() for i in range(3)])
    assert [outputs[f"reg_{i}"].unique().tolist() for i in range(3)] == [[8.0], [16.0], [32.0]]
    assert outputs["cls_0"].shape == (2, 3, 40, 40) and outputs["reg_2"].shape == (2, 4, 10, 10)

    # with the exp option, the distances are the exp of the predictions multiplied by the stride
    exp_head = RTMDetSepNormLike([128, 128, 128], [8, 16, 32], 3, exp_distances=True)

    for pred in exp_head.reg_preds:
        nn.init.zeros_(pred.weight)
        nn.init.constant_(pred.bias, math.log(2.0))

    outputs = exp_head([torch.randn(2, 128, 40 // 2 ** i, 40 // 2 ** i) for i in range(3)])
    print("exp reg values", [outputs[f"reg_{i}"].unique().tolist() for i in range(3)])
    assert [outputs[f"reg_{i}"].unique().tolist() for i in range(3)] == [[16.0], [32.0], [64.0]]

    # different channels cannot share the convolutions
    try:
        RTMDetSepNormLike([64, 128], [8, 16], 3)
    except ValueError as error:
        print("different channels:", error)
        assert "same channels" in str(error)
    else:
        raise AssertionError("different channels were accepted")

    # the assigner of the loops and the one of the batch pick the same points
    head = RTMDetSepNormLike([128, 128], [8, 16], 4)
    outputs = make_outputs(head, 3, 160, generator)
    cls, reg, points, _, _ = head.flatten(outputs)
    boxes = torch.cat([points - reg[..., :2], points + reg[..., 2:]], dim=-1)
    gt_boxes = torch.tensor([
        [[20.0, 30, 100, 120], [60, 20, 150, 90], [0, 0, 0, 0]],
        [[10.0, 10, 70, 150], [0, 0, 0, 0], [0, 0, 0, 0]],
        [[30.0, 40, 130, 100], [50, 60, 140, 150], [20, 20, 60, 50]]
    ])
    gt_labels = torch.tensor([[0, 3, 0], [2, 0, 0], [1, 1, 2]])
    gt_mask = torch.tensor([[True, True, False], [True, False, False], [True, True, True]])
    scores = cls.sigmoid()
    got = head.assign(scores, boxes, points, gt_boxes[gt_mask], gt_labels[gt_mask], gt_mask.nonzero()[:, 0])
    want = reference_assign(scores, boxes, points, gt_boxes, gt_labels, gt_mask)
    print(f"assigner: {got[0].sum().item()} positive points of {got[0].numel()}, same as the loops: {torch.equal(got[0], want[0])}")
    assert torch.equal(got[0], want[0]) and torch.equal(gt_boxes[gt_mask][got[1][got[0]]], gt_boxes[want[0].nonzero()[:, 0], want[1][want[0]]]) and torch.allclose(got[2][got[0]], want[2][want[0]].float(), atol=1e-5)
    assert (got[0].sum(1) <= torch.tensor([26, 13, 39])).all() and (got[0].sum(1) > 0).all()

    # the loss on the same assignment, written out with loops
    targets = []

    for b in range(3):
        mask = gt_mask[b]
        xyxy = gt_boxes[b][mask] / 160
        targets.append(Targets(torch.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2, xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], dim=1), gt_labels[b][mask], {}))

    losses = head.loss(outputs, targets, {"epoch": 0})
    positive, best, iou = want
    focal, box_sum, total = 0.0, 0.0, iou[positive].double().sum().clamp(min=1.0).item()

    for b in range(3):
        for p in range(cls.shape[1]):
            for c in range(4):
                x = cls[b, p, c].double()
                target = float(iou[b, p]) if positive[b, p] and gt_labels[b, best[b, p]] == c else 0.0
                focal += float(nn.functional.binary_cross_entropy_with_logits(x, torch.tensor(target, dtype=torch.double)) * abs(target - torch.sigmoid(x)) ** 2)

            if positive[b, p]:
                x1, y1, x2, y2 = boxes[b, p].double().tolist()
                gx1, gy1, gx2, gy2 = gt_boxes[b, best[b, p]].double().tolist()
                inter = max(min(x2, gx2) - max(x1, gx1), 0) * max(min(y2, gy2) - max(y1, gy1), 0)
                union = (x2 - x1) * (y2 - y1) + (gx2 - gx1) * (gy2 - gy1) - inter
                enclose = (max(x2, gx2) - min(x1, gx1)) * (max(y2, gy2) - min(y1, gy1))
                giou = inter / union - (enclose - union) / enclose
                box_sum += (1 - giou) * float(iou[b, p])

    print(f"loss: cls {losses['cls'].item():.5f} (loops {focal / total:.5f}), box {losses['box'].item():.5f} (loops {2 * box_sum / total:.5f}), loss {losses['loss'].item():.5f}")
    assert abs(losses["cls"].item() - focal / total) < 1e-4 * max(1, focal / total)
    assert abs(losses["box"].item() - 2 * box_sum / total) < 1e-4 * max(1, 2 * box_sum / total)
    assert torch.isclose(losses["loss"], losses["cls"] + losses["box"])

    # a perfect prediction has a small box loss, and images without objects give a finite loss and gradients
    head = RTMDetSepNormLike([128, 128, 128], [8, 16, 32], 3)
    empty = Targets(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), {})
    objects = Targets(torch.tensor([[0.2, 0.2, 0.08, 0.1], [0.6, 0.4, 0.3, 0.3], [0.5, 0.5, 0.9, 0.9]]), torch.tensor([1, 0, 2]), {})
    head.train()
    features = [torch.randn(2, 128, 40 // 2 ** i, 40 // 2 ** i) for i in range(3)]
    losses = head.loss(head(features), [empty, objects], {})
    losses["loss"].backward()
    missing = [name for name, p in head.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print("loss with an empty image", {k: round(v.item(), 4) for k, v in losses.items()}, "parameters without gradient:", missing)
    assert torch.isfinite(losses["loss"]) and not [name for name in missing if "_conv" in name]   # a level without positive points has no gradient
    nothing = head.loss(head(features), [empty, empty], {})
    print("loss without any object", {k: round(v.item(), 4) for k, v in nothing.items()})
    assert torch.isfinite(nothing["loss"]) and nothing["box"] == 0


def check_decode() -> None:
    """Check the box restoration, the threshold, the NMS and the clipping of the decoding."""
    head = RTMDetSepNormLike([128, 128, 128], [8, 16, 32], 3)
    size = 320
    outputs = {}

    for i, stride in enumerate(head.in_strides):
        cells = size // stride
        outputs[f"cls_{i}"] = torch.full((1, 3, cells, cells), -20.0)
        outputs[f"reg_{i}"] = torch.full((1, 4, cells, cells), 10.0)

    # the point (6, 4) of the level 1 has the box x 96..156, y 64..144, a class 2 and a high score
    point = (6 * 16, 4 * 16)
    outputs["cls_1"][0, 2, 4, 6] = 10.0
    outputs["reg_1"][0, :, 4, 6] = torch.tensor([point[0] - 96.0, point[1] - 64.0, 156.0 - point[0], 144.0 - point[1]])
    detections = head.decode(outputs)
    detection = detections[0]
    expected = torch.tensor([(96 + 156) / 2 / size, (64 + 144) / 2 / size, 60 / size, 80 / size])
    print(f"one point: {len(detection.scores)} detection, box {detection.boxes[0].tolist()}, score {detection.scores[0].item():.4f}, label {detection.labels[0].item()}")
    assert len(detections) == 1 and len(detection.scores) == 1 and detection.labels[0] == 2
    assert torch.allclose(detection.boxes[0], expected, atol=1e-6) and torch.isclose(detection.scores[0], torch.sigmoid(torch.tensor(10.0)))

    # the next point of the same level predicts the same box: the class-wise NMS keeps the higher score, and a box of another class stays
    outputs["cls_1"][0, 2, 4, 7] = 9.0
    outputs["reg_1"][0, :, 4, 7] = torch.tensor([point[0] + 16 - 96.0, point[1] - 64.0, 156.0 - point[0] - 16, 144.0 - point[1]])
    outputs["cls_1"][0, 0, 4, 6] = 8.0
    detection = head.decode(outputs)[0]
    print(f"same box twice and another class: scores {[round(s, 4) for s in detection.scores.tolist()]}, labels {detection.labels.tolist()}")
    assert detection.labels.tolist() == [2, 0] and torch.allclose(detection.boxes[0], detection.boxes[1])

    # a box outside the image is clipped
    outputs["cls_1"][0, 1, 0, 0] = 7.0
    outputs["reg_1"][0, :, 0, 0] = torch.tensor([30.0, 30.0, 40.0, 40.0])
    detection = head.decode(outputs)[0]
    clipped = detection.boxes[detection.labels == 1][0]
    print("clipped box", clipped.tolist())
    assert torch.allclose(clipped, torch.tensor([20 / size, 20 / size, 40 / size, 40 / size]), atol=1e-6)

    # a box without area is not a detection, even with a high score
    outputs["cls_1"][0, 0, 2, 2] = 12.0
    outputs["reg_1"][0, :, 2, 2] = torch.tensor([-5.0, 10.0, 3.0, 10.0])
    detection = head.decode(outputs)[0]
    print(f"a box with a negative width and a score of 12: {len(detection.scores)} detections, best score {detection.scores[0].item():.4f}")
    assert len(detection.scores) == 3 and (detection.boxes[:, 2:] > 0).all()
    outputs["cls_1"][0, 0, 2, 2] = -20.0

    # the options
    assert len(head.decode(outputs, score_threshold=0.9)[0].scores) == 3
    limited = head.decode(outputs, score_threshold=0.0, max_detections=5)[0]
    assert len(limited.scores) == 5 and (limited.scores[:-1] >= limited.scores[1:]).all()
    few = head.decode(outputs, score_threshold=0.0, nms_pre=2, nms_iou=1.0)[0]
    print(f"nms_pre 2 on 3 levels: {len(few.scores)} detections")
    assert len(few.scores) == 6


def main():
    """Check the RTMDetSepNormLike head against its design doc.

    Usage: uv run python -m tests.engine.models.head.rtmdetsepnormlike
    """
    for name, check in [("head", check_head), ("decode", check_decode)]:
        print(f"\n[{name}]")
        check()


if __name__ == "__main__":
    main()
