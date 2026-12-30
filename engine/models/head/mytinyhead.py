# based on: prediction, decoding and loss of MyTinyDetector
# differences:
#   - cell with several objects: the last object only (original mixed their classes)
#   - nms: per class (original across classes)
#   - class loss: averaged over objects (original over objects and classes)

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.ops import batched_nms, box_convert, sigmoid_focal_loss

from engine.common.structures import Detections, Targets
from ..base import Head


class MyTinyHead(Head):
    """YOLO-style head on one feature map, where each cell predicts an objectness, a box and the classes of one object."""

    def __init__(
        self, in_channels: list[int], in_strides: list[int], num_classes: int,
        focal_alpha: float = 0.25, focal_gamma: float = 2.0, box_weight: float = 3.0
    ) -> None:
        """Initialize the head.

        Args:
            in_channels: channels of each input feature map, which must be a single one.
            in_strides: stride of each input feature map.
            num_classes: number of object classes.
            focal_alpha: weight of the cells with an object in the focal loss. Defaults to 0.25.
            focal_gamma: focusing exponent of the focal loss. Defaults to 2.0.
            box_weight: weight of the box loss. Defaults to 3.0.
        """
        super().__init__(in_channels, in_strides, num_classes)

        if len(in_channels) != 1:
            raise ValueError(f"expected a single feature map, got {len(in_channels)}")

        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.box_weight = box_weight
        self.pred = nn.Conv2d(in_channels[0], 5 + num_classes, 1)

    def forward(self, features: list[Tensor], targets: list[Targets] | None = None) -> dict[str, Tensor]:
        """Predict the objectness, the box and the classes of every cell.

        Args:
            features: neck feature maps, a single one.
            targets: unused. Defaults to None.

        Returns:
            "obj" of shape (B, 1, h, w), "boxes" of shape (B, 4, h, w) as the offset of the center in the cell and the normalized size, both before the sigmoid, and "cls" of shape (B, num_classes, h, w) before the softmax.
        """
        obj, boxes, cls = self.pred(features[0]).split([1, 4, self.num_classes], dim=1)
        return {"obj": obj, "boxes": boxes, "cls": cls}

    def decode(self, outputs: dict[str, Tensor], score_threshold: float = 0.001, nms_iou: float = 0.65, max_detections: int = 300) -> list[Detections]:
        """Take the best class of every cell, keep the scores above the threshold and run the class-wise NMS.

        Args:
            outputs: raw outputs of forward.
            score_threshold: scores of the detections, objectness times class probability, must be above it. Defaults to 0.001.
            nms_iou: IoU threshold of the class-wise NMS. Defaults to 0.65.
            max_detections: maximum number of detections of an image. Defaults to 300.

        Returns:
            Detections of each image.
        """
        height, width = outputs["obj"].shape[-2:]
        raw = outputs["boxes"].sigmoid()
        columns = torch.arange(width, device=raw.device)
        rows = torch.arange(height, device=raw.device)[:, None]
        centers_x = (raw[:, 0] + columns) / width
        centers_y = (raw[:, 1] + rows) / height
        boxes = torch.stack([centers_x, centers_y, raw[:, 2], raw[:, 3]], dim=-1).flatten(1, 2)

        probabilities, labels = outputs["cls"].softmax(1).flatten(2).max(1)
        scores = outputs["obj"].sigmoid().flatten(1) * probabilities
        detections = []

        for image_boxes, image_scores, image_labels in zip(boxes, scores, labels):
            picked = image_scores > score_threshold
            picked_boxes = image_boxes[picked]
            picked_scores = image_scores[picked]
            picked_labels = image_labels[picked]
            keep = batched_nms(box_convert(picked_boxes, "cxcywh", "xyxy"), picked_scores, picked_labels, nms_iou)[:max_detections]
            detections.append(Detections(picked_boxes[keep], picked_scores[keep], picked_labels[keep]))

        return detections

    def loss(self, outputs: dict[str, Tensor], targets: list[Targets], state: dict[str, int | float]) -> dict[str, Tensor]:
        """Compute the focal loss of the objectness of every cell, and the squared errors of the box and the classes of the cells with an object.

        Args:
            outputs: raw outputs of forward.
            targets: ground truth of each image.
            state: unused.

        Returns:
            "obj", "box" with its weight and "cls", each averaged, and their sum under "loss".
        """
        obj = outputs["obj"].flatten()
        boxes = outputs["boxes"].permute(0, 2, 3, 1).reshape(-1, 4)
        cls = outputs["cls"].permute(0, 2, 3, 1).reshape(-1, self.num_classes)
        height, width = outputs["obj"].shape[-2:]

        # the cell of each object center, counted over the batch
        gt_boxes = torch.cat([t.boxes for t in targets]).to(boxes)
        gt_labels = torch.cat([t.labels for t in targets])
        gt_images = torch.tensor([i for i, t in enumerate(targets) for _ in range(len(t.labels))], dtype=torch.long, device=boxes.device)
        columns = (gt_boxes[:, 0] * width).long().clamp(0, width - 1)
        rows = (gt_boxes[:, 1] * height).long().clamp(0, height - 1)
        gt_cells = (gt_images * height + rows) * width + columns

        # a cell of several objects takes the last one
        order = torch.arange(len(gt_cells), device=boxes.device)
        last = torch.full((len(obj),), -1, device=boxes.device).scatter_reduce(0, gt_cells, order, "amax")
        cells = (last >= 0).nonzero().squeeze(1)
        picked = last[cells]

        # objectness of every cell
        loss_obj = sigmoid_focal_loss(obj, (last >= 0).to(obj), self.focal_alpha, self.focal_gamma, reduction="mean")

        if len(cells) == 0:
            zero = (boxes.sum() + cls.sum()) * 0
            return {"loss": loss_obj + zero, "obj": loss_obj, "box": zero, "cls": zero}

        # offset of the center in the cell, and the square root of the size
        predicted = boxes[cells].sigmoid()
        predicted = torch.cat([predicted[:, :2], predicted[:, 2:].clamp(min=1e-6).sqrt()], dim=1)
        offsets = torch.stack([gt_boxes[:, 0] * width - columns, gt_boxes[:, 1] * height - rows], dim=1)
        wanted = torch.cat([offsets, gt_boxes[:, 2:].clamp(min=1e-6).sqrt()], dim=1)[picked]
        loss_box = self.box_weight * F.mse_loss(predicted, wanted)

        # class probabilities
        one_hot = F.one_hot(gt_labels[picked], self.num_classes).to(cls)
        loss_cls = F.mse_loss(cls[cells].softmax(1), one_hot, reduction="sum") / len(cells)
        return {"loss": loss_obj + loss_box + loss_cls, "obj": loss_obj, "box": loss_box, "cls": loss_cls}
