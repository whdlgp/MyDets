import numpy as np

from common.core.structures import Detections


class Drawer:
    """Draw detections on images."""

    names: list[str]
    score_threshold: float

    def __init__(self, names: list[str], score_threshold: float) -> None:
        """Initialize the drawer.

        Args:
            names: class names.
            score_threshold: minimum score of the drawn boxes.
        """
        ...

    def draw(self, image: np.ndarray, detections: Detections) -> np.ndarray:
        """Draw the boxes above the score threshold with their class and score.

        Args:
            image: BGR image.
            detections: detections with boxes normalized to the image.

        Returns:
            Copy of the image with the boxes drawn.
        """
        ...

    def grid(self, images: list[np.ndarray], num_images: int) -> np.ndarray:
        """Fit each image in a square tile keeping its aspect ratio and tile them in a square grid.

        Args:
            images: BGR images, at most num_images.
            num_images: number of tiles, which sets the grid size.

        Returns:
            Grid image, with empty tiles when there are fewer images.
        """
        ...
