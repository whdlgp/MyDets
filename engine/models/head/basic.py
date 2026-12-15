from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss

from engine.common.structures import Detections, Targets
from ..base import Head


class BasicHead(Head):
    """CenterNet-style head on one feature map, and the basic example of a head.

    Each cell predicts a score per class and a box, where the cell holding the center of an object is its positive.
    """

    def __init__(
        self, in_channels: list[int], in_strides: list[int], num_classes: int,
        top_k: int = 20, activation: Callable[..., nn.Module] = nn.ReLU
    ) -> None:
        """Initialize the head.

        Args:
            in_channels: channels of each input feature map, which must be a single one.
            in_strides: stride of each input feature map.
            num_classes: number of object classes.
            top_k: maximum number of detections of an image. Defaults to 20.
            activation: function that creates the activation, such as an activation class. Defaults to nn.ReLU.
        """
        super().__init__(in_channels, in_strides, num_classes)

        if len(in_channels) != 1:
            raise ValueError(f"expected a single feature map, got {len(in_channels)}")

        self.top_k = top_k
        channels = in_channels[0]
        self.convs = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), activation(), nn.Conv2d(channels, num_classes + 4, 1))

    def forward(self, features: list[Tensor], targets: list[Targets] | None = None) -> dict[str, Tensor]:
        """Predict the scores and the boxes of every cell.

        Args:
            features: neck feature maps, a single one.
            targets: unused. Defaults to None.

        Returns:
            "scores" of shape (B, num_classes, h, w) and "boxes" of shape (B, 4, h, w) as the offset of the center in the cell and the normalized size, both before the sigmoid.
        """
        outputs = self.convs(features[0])
        return {"scores": outputs[:, :self.num_classes], "boxes": outputs[:, self.num_classes:]}

    def decode(self, outputs: dict[str, Tensor]) -> list[Detections]:
        """Take the highest peaks of the scores, up to top_k, where a peak is the maximum of its 3x3 neighborhood.

        Args:
            outputs: raw outputs of forward.

        Returns:
            Detections of each image.
        """
        scores = outputs["scores"].sigmoid()
        batch, classes, height, width = scores.shape
        peaks = scores * (F.max_pool2d(scores, 3, 1, 1) == scores)
        top_scores, indices = peaks.flatten(1).topk(min(self.top_k, peaks[0].numel()), dim=1)
        labels = indices // (height * width)
        cells = indices % (height * width)
        raw = outputs["boxes"].sigmoid().flatten(2).gather(2, cells[:, None].expand(-1, 4, -1))
        centers_x = (cells % width + raw[:, 0]) / width
        centers_y = (cells // width + raw[:, 1]) / height
        boxes = torch.stack([centers_x, centers_y, raw[:, 2], raw[:, 3]], dim=-1)
        detections = []

        for i in range(batch):
            keep = top_scores[i] > 0
            detections.append(Detections(boxes[i][keep], top_scores[i][keep], labels[i][keep]))

        return detections

    def loss(self, outputs: dict[str, Tensor], targets: list[Targets], state: dict[str, int | float]) -> dict[str, Tensor]:
        """Compute the focal loss of the scores and the L1 loss of the boxes of the positive cells.

        Args:
            outputs: raw outputs of forward.
            targets: ground truth of each image.
            state: unused.

        Returns:
            "cls" and "box" normalized by the number of objects, and their sum under "loss".
        """
        scores, boxes = outputs["scores"], outputs["boxes"]
        height, width = scores.shape[-2:]

        # the cell of each object center
        batch_ids = torch.cat([torch.full((len(t.labels),), i) for i, t in enumerate(targets)])
        labels = torch.cat([t.labels for t in targets])
        gt = torch.cat([t.boxes for t in targets]).to(scores.device)
        columns = (gt[:, 0] * width).long().clamp(0, width - 1)
        rows = (gt[:, 1] * height).long().clamp(0, height - 1)
        wanted = torch.stack([gt[:, 0] * width - columns, gt[:, 1] * height - rows, gt[:, 2], gt[:, 3]], dim=1)

        # scores are positive at the center cell of the class
        heat = torch.zeros_like(scores)
        heat[batch_ids, labels, rows, columns] = 1.0
        count = max(len(labels), 1)
        cls = sigmoid_focal_loss(scores, heat, reduction="sum") / count
        predicted = boxes[batch_ids, :, rows, columns].sigmoid()
        box = F.l1_loss(predicted, wanted, reduction="sum") / count
        return {"loss": cls + box, "cls": cls, "box": box}
