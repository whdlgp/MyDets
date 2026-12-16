# based on: RTMDet head (shared convs, norm per level), TOOD assigner
# differences:
#   - activation: LeakyReLU by default (original SiLU)
#   - norm: gn (default) or bn (original bn)
#   - assigner: TOOD-style task-aligned (original dynamic soft label)
#   - box distances (regression): no exp by default (original exp for m, l and x)
#   - decode: boxes without area are dropped

from collections.abc import Callable
from functools import partial
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.ops import batched_nms, box_convert, generalized_box_iou_loss

from engine.common.structures import Detections, Targets
from ..base import Head

def make_norm(norm: str, channels: int) -> nn.Module:
    """Create a normalization layer.

    Args:
        norm: "gn" for group norm with 16 groups, or "bn" for batch norm.
        channels: number of channels.

    Returns:
        The normalization layer.
    """
    if norm == "gn":
        return nn.GroupNorm(16, channels)

    if norm == "bn":
        return nn.BatchNorm2d(channels)

    raise ValueError(f"unknown norm {norm}, expected gn or bn")


def batch_iou(first: Tensor, second: Tensor) -> Tensor:
    """Compute the IoU of every pair of boxes of two batches.

    Args:
        first: xyxy boxes of shape (B, G, 4).
        second: xyxy boxes of shape (B, P, 4).

    Returns:
        IoU of shape (B, G, P), where a box without area has no overlap.
    """
    low = torch.max(first[:, :, None, :2], second[:, None, :, :2])
    high = torch.min(first[:, :, None, 2:], second[:, None, :, 2:])
    intersection = (high - low).clamp(min=0).prod(-1)
    area_first = (first[..., 2:] - first[..., :2]).clamp(min=0).prod(-1)
    area_second = (second[..., 2:] - second[..., :2]).clamp(min=0).prod(-1)
    return intersection / (area_first[:, :, None] + area_second[:, None] - intersection + 1e-9)


class RTMDetSepNormLike(Head):
    """RTMDet head that shares the convolutions and keeps a norm per level, with the task-aligned assigner.

    Each point of every level predicts a score per class and the distances to the four sides of its box.
    """

    def __init__(
        self, in_channels: list[int], in_strides: list[int], num_classes: int,
        norm: str = "gn", alpha: float = 1.0, beta: float = 6.0, top_k: int = 13,
        qfl_beta: float = 2.0, cls_weight: float = 1.0, box_weight: float = 2.0, exp_distances: bool = False,
        activation: Callable[..., nn.Module] = partial(nn.LeakyReLU, negative_slope=0.1)
    ) -> None:
        """Initialize the head.

        Args:
            in_channels: channels of each input feature map, which are all the same.
            in_strides: stride of each input feature map.
            num_classes: number of object classes.
            norm: "gn" or "bn" for every normalization. Defaults to "gn".
            alpha: exponent of the score in the alignment metric of the assigner. Defaults to 1.0.
            beta: exponent of the IoU in the alignment metric of the assigner. Defaults to 6.0.
            top_k: number of positive points of each ground truth box. Defaults to 13.
            qfl_beta: exponent of the quality focal loss. Defaults to 2.0.
            cls_weight: weight of the quality focal loss. Defaults to 1.0.
            box_weight: weight of the GIoU loss. Defaults to 2.0.
            exp_distances: whether to take the exp of the predicted distances before multiplying the stride. Defaults to False.
            activation: function that creates the activation, such as an activation class. Defaults to partial(nn.LeakyReLU, negative_slope=0.1).
        """
        super().__init__(in_channels, in_strides, num_classes)

        if len(set(in_channels)) != 1:
            raise ValueError(f"expected the same channels in every level, got {in_channels}")

        self.alpha = alpha
        self.beta = beta
        self.top_k = top_k
        self.qfl_beta = qfl_beta
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.exp_distances = exp_distances
        channels = in_channels[0]

        # the convolutions are shared by the levels, and the norms and the predictions are not
        self.cls_conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.cls_conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.reg_conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.reg_conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.cls_norms1 = nn.ModuleList([make_norm(norm, channels) for _ in in_channels])
        self.cls_norms2 = nn.ModuleList([make_norm(norm, channels) for _ in in_channels])
        self.reg_norms1 = nn.ModuleList([make_norm(norm, channels) for _ in in_channels])
        self.reg_norms2 = nn.ModuleList([make_norm(norm, channels) for _ in in_channels])
        self.cls_preds = nn.ModuleList([nn.Conv2d(channels, num_classes, 1) for _ in in_channels])
        self.reg_preds = nn.ModuleList([nn.Conv2d(channels, 4, 1) for _ in in_channels])
        self.act = activation()

        # initialization
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, 0.0, 0.01)

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        for module in self.cls_preds:
            nn.init.constant_(module.bias, -math.log((1 - 0.01) / 0.01))

    def forward(self, features: list[Tensor], targets: list[Targets] | None = None) -> dict[str, Tensor]:
        """Predict the scores and the distances of every point.

        Args:
            features: neck feature maps.
            targets: unused. Defaults to None.

        Returns:
            "cls_i" of shape (B, num_classes, h, w) before the sigmoid, and "reg_i" of shape (B, 4, h, w) as the pixel distances from the point to the left, top, right and bottom sides, of each level i.
        """
        outputs = {}

        for i, feature in enumerate(features):
            cls = self.act(self.cls_norms1[i](self.cls_conv1(feature)))
            cls = self.act(self.cls_norms2[i](self.cls_conv2(cls)))
            reg = self.act(self.reg_norms1[i](self.reg_conv1(feature)))
            reg = self.act(self.reg_norms2[i](self.reg_conv2(reg)))
            outputs[f"cls_{i}"] = self.cls_preds[i](cls)
            reg = self.reg_preds[i](reg)

            if self.exp_distances:
                reg = reg.exp()

            outputs[f"reg_{i}"] = reg * self.in_strides[i]

        return outputs

    def flatten(self, outputs: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, list[int], tuple[int, int]]:
        """Put the points of every level in a row.

        Args:
            outputs: raw outputs of forward.

        Returns:
            Scores before the sigmoid of shape (B, P, num_classes), distances of shape (B, P, 4), points of shape (P, 2) in pixels, the number of points of each level, and the (width, height) of the input.
        """
        levels = range(len(self.in_strides))
        cls = torch.cat([outputs[f"cls_{i}"].flatten(2).transpose(1, 2) for i in levels], dim=1).float()
        reg = torch.cat([outputs[f"reg_{i}"].flatten(2).transpose(1, 2) for i in levels], dim=1).float()
        points, counts = [], []

        for i in levels:
            height, width = outputs[f"cls_{i}"].shape[-2:]
            rows = torch.arange(height, device=cls.device)
            columns = torch.arange(width, device=cls.device)
            ys, xs = torch.meshgrid(rows, columns, indexing="ij")
            grid = torch.stack([xs.flatten(), ys.flatten()], dim=1).float()
            points.append(grid * self.in_strides[i])
            counts.append(height * width)

        height, width = outputs["cls_0"].shape[-2:]
        return cls, reg, torch.cat(points), counts, (width * self.in_strides[0], height * self.in_strides[0])

    def assign(self, scores: Tensor, boxes: Tensor, points: Tensor, gt_boxes: Tensor, gt_labels: Tensor, gt_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Pick the positive points of every ground truth box with the task-aligned assigner, among the top_k points by the alignment metric the ones inside the box.

        Args:
            scores: scores after the sigmoid of shape (B, P, num_classes).
            boxes: predicted xyxy boxes of shape (B, P, 4).
            points: points of shape (P, 2).
            gt_boxes: xyxy ground truth boxes of shape (B, G, 4), padded.
            gt_labels: labels of shape (B, G).
            gt_mask: whether each of the G entries is a real box, of shape (B, G).

        Returns:
            Whether each point is positive of shape (B, P), the index of the ground truth box of each point, and the IoU with it.
        """
        eps = 1e-9
        deltas = torch.cat([points[None, None] - gt_boxes[:, :, None, :2], gt_boxes[:, :, None, 2:] - points[None, None]], dim=-1)
        allowed = (deltas.min(-1).values > eps) & gt_mask[:, :, None]
        iou = batch_iou(gt_boxes, boxes)
        score = scores.transpose(1, 2).gather(1, gt_labels[:, :, None].expand(-1, -1, scores.shape[1]))

        # the alignment metric in the log, which keeps the order of score^alpha * iou^beta without underflow
        metric = self.alpha * torch.log(score + eps) + self.beta * torch.log(iou + eps)
        top = metric.topk(min(self.top_k, metric.shape[-1]), dim=-1).indices
        candidate = torch.zeros_like(allowed).scatter_(2, top, True)

        # of the top candidates, only the points inside the box and with an overlap stay
        positive = candidate & allowed & (score ** self.alpha * iou ** self.beta > 0)

        # a point of several ground truth boxes goes to the one with the highest IoU
        best = torch.where(positive, iou, -1.0).argmax(1)
        return positive.any(1), best, iou.gather(1, best[:, None]).squeeze(1)

    def decode(self, outputs: dict[str, Tensor], score_threshold: float = 0.001, nms_pre: int = 30000, nms_iou: float = 0.65, max_detections: int = 300) -> list[Detections]:
        """Keep the scores above the threshold, the highest of each level, the boxes with an area, and run the class-wise NMS.

        Args:
            outputs: raw outputs of forward.
            score_threshold: scores of the detections must be above it. Defaults to 0.001.
            nms_pre: maximum number of candidates of each level before the NMS. Defaults to 30000.
            nms_iou: IoU threshold of the class-wise NMS. Defaults to 0.65.
            max_detections: maximum number of detections of an image. Defaults to 300.

        Returns:
            Detections of each image.
        """
        cls, reg, points, counts, (width, height) = self.flatten(outputs)
        scores = cls.sigmoid()
        boxes = torch.cat([points - reg[..., :2], points + reg[..., 2:]], dim=-1)
        boxes[..., 0::2] = boxes[..., 0::2].clamp(0, width)
        boxes[..., 1::2] = boxes[..., 1::2].clamp(0, height)
        sizes = boxes.new_tensor([width, height, width, height])
        detections = []

        for image_scores, image_boxes in zip(scores, boxes):
            picked_scores, picked_boxes, picked_labels = [], [], []
            start = 0

            for count in counts:
                level_scores = image_scores[start:start + count].flatten()
                indices = (level_scores > score_threshold).nonzero().squeeze(1)
                level_scores = level_scores[indices]

                if len(indices) > nms_pre:
                    level_scores, order = level_scores.topk(nms_pre)
                    indices = indices[order]

                picked_scores.append(level_scores)
                picked_boxes.append(image_boxes[start + indices // self.num_classes])
                picked_labels.append(indices % self.num_classes)
                start += count

            picked_scores = torch.cat(picked_scores)
            picked_boxes = torch.cat(picked_boxes)
            picked_labels = torch.cat(picked_labels)

            # boxes without area, from the distances that sum to zero or less or from the clamping, are not objects
            valid = (picked_boxes[:, 2] > picked_boxes[:, 0]) & (picked_boxes[:, 3] > picked_boxes[:, 1])
            picked_scores = picked_scores[valid]
            picked_boxes = picked_boxes[valid]
            picked_labels = picked_labels[valid]
            keep = batched_nms(picked_boxes, picked_scores, picked_labels, nms_iou)[:max_detections]
            kept_boxes = box_convert(picked_boxes[keep] / sizes, "xyxy", "cxcywh")
            detections.append(Detections(kept_boxes, picked_scores[keep], picked_labels[keep]))

        return detections

    def loss(self, outputs: dict[str, Tensor], targets: list[Targets], state: dict[str, int | float]) -> dict[str, Tensor]:
        """Compute the quality focal loss of the scores and the GIoU loss of the boxes of the positive points.

        Args:
            outputs: raw outputs of forward.
            targets: ground truth of each image.
            state: unused.

        Returns:
            "cls" and "box" with their weights, each divided by the sum of the IoU of the positive points, and their sum under "loss".
        """
        cls, reg, points, _, (width, height) = self.flatten(outputs)
        boxes = torch.cat([points - reg[..., :2], points + reg[..., 2:]], dim=-1)
        sizes = boxes.new_tensor([width, height, width, height])

        # ground truth in pixels, padded to the largest number of boxes
        most = max([len(t.labels) for t in targets] + [0])
        gt_boxes = boxes.new_zeros(len(targets), most, 4)
        gt_labels = torch.zeros(len(targets), most, dtype=torch.long, device=boxes.device)
        gt_mask = torch.zeros(len(targets), most, dtype=torch.bool, device=boxes.device)

        for i, target in enumerate(targets):
            count = len(target.labels)
            gt_boxes[i, :count] = box_convert(target.boxes.float(), "cxcywh", "xyxy") * sizes
            gt_labels[i, :count] = target.labels
            gt_mask[i, :count] = True

        # assignment of each image
        with torch.no_grad():
            scores = cls.sigmoid()
            positive = torch.zeros_like(cls[..., 0], dtype=torch.bool)
            best = torch.zeros_like(cls[..., 0], dtype=torch.long)
            iou = torch.zeros_like(cls[..., 0])

            for i, target in enumerate(targets):
                count = len(target.labels)

                if count:
                    assigned = self.assign(scores[i:i + 1], boxes[i:i + 1], points, gt_boxes[i:i + 1, :count], gt_labels[i:i + 1, :count], gt_mask[i:i + 1, :count])
                    positive[i], best[i], iou[i] = [value[0] for value in assigned]

        batch_ids, point_ids = positive.nonzero(as_tuple=True)
        pos_iou = iou[batch_ids, point_ids]
        pos_gt = best[batch_ids, point_ids]

        # quality focal loss, where the target of a positive is the IoU at its class
        target = torch.zeros_like(cls)
        target[batch_ids, point_ids, gt_labels[batch_ids, pos_gt]] = pos_iou
        bce = F.binary_cross_entropy_with_logits(cls, target, reduction="none")
        focal = bce * (target - cls.sigmoid()).abs().pow(self.qfl_beta)
        loss_cls = self.cls_weight * focal.sum() / pos_iou.sum().clamp(min=1.0)

        # GIoU loss weighted by the IoU
        if len(pos_iou):
            giou = generalized_box_iou_loss(boxes[batch_ids, point_ids], gt_boxes[batch_ids, pos_gt], reduction="none")
            loss_box = self.box_weight * (giou * pos_iou).sum() / pos_iou.sum().clamp(min=1.0)
        else:
            loss_box = boxes.sum() * 0

        return {"loss": loss_cls + loss_box, "cls": loss_cls, "box": loss_box}
