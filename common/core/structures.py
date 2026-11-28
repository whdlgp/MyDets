from dataclasses import dataclass, field
from typing import Literal

from torch import Tensor
from torchvision.ops import box_convert


@dataclass
class Targets:
    """Ground truth of one image, with normalized cxcywh boxes."""
    boxes: Tensor
    labels: Tensor
    extras: dict[str, Tensor] = field(default_factory=dict)


@dataclass
class Detections:
    """Decoded result of one image, with normalized cxcywh boxes."""
    boxes: Tensor
    scores: Tensor
    labels: Tensor

    def convert(self, box_format: Literal["xyxy", "xywh", "cxcywh"] = "cxcywh", image_size: tuple[int, int] | None = None) -> Tensor:
        """Convert the boxes to the given format.

        Args:
            box_format: output box format. Defaults to "cxcywh".
            image_size: (width, height) to scale the boxes to pixels, or None to keep them normalized.

        Returns:
            Boxes of shape (N, 4) in the given format.
        """
        boxes = box_convert(self.boxes, "cxcywh", box_format)

        if image_size is not None:
            width, height = image_size
            boxes = boxes * boxes.new_tensor([width, height, width, height])

        return boxes
