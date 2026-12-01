import numpy as np
import torch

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
        # the image as a sample without labels
        empty = np.zeros((0, 5), np.float32)
        images, _ = self.transform([(image, empty, empty)])

        # detections of the only image
        outputs = self.model(images.to(self.device))
        return self.model.head.decode(outputs)[0]
