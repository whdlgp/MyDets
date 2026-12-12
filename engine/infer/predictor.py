import numpy as np
import torch
from torchvision.ops import box_convert

from engine.common.structures import Detections
from engine.common.transforms import Compose
from engine.models.base import Detector


class Predictor:
    """Detect the objects of images with a detector."""

    def __init__(self, model: Detector, transform: Compose, device: torch.device) -> None:
        """Initialize the predictor.

        Args:
            model: detector with its weights loaded, on the device, which the predictor puts in eval mode.
            transform: prediction transform from samples to the model input.
            device: device of the model.
        """
        self.model = model.eval()
        self.transform = transform
        self.device = device

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> Detections:
        """Detect the objects of one image.

        Args:
            image: BGR image.

        Returns:
            Detections with boxes normalized to the image.
        """
        # the image as a sample whose only box covers it, to find where the transform puts the image
        frame = np.array([[0, 0.5, 0.5, 1, 1]], np.float32)
        empty = np.zeros((0, 5), np.float32)
        images, targets = self.transform([(image, frame, empty)])

        # detections of the only image, from the model input back to the image
        outputs = self.model(images.to(self.device))
        detections = self.model.head.decode(outputs)[0]
        placed = box_convert(targets[0].boxes[0].to(self.device), "cxcywh", "xyxy")
        origin = placed[:2].repeat(2)
        extent = (placed[2:] - placed[:2]).repeat(2)
        boxes = ((detections.convert("xyxy") - origin) / extent).clamp(0, 1)

        # boxes wholly in the padding have no area left in the image
        inside = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        return Detections(box_convert(boxes[inside], "xyxy", "cxcywh"), detections.scores[inside], detections.labels[inside])
