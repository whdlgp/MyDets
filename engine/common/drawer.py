import cv2
import numpy as np

from .structures import Detections

CONFIG = {
    "tile_size": 512,
    "gap": 2
}


class Drawer:
    """Draw detections on images."""

    def __init__(self, names: list[str], score_threshold: float) -> None:
        """Initialize the drawer.

        Args:
            names: class names.
            score_threshold: minimum score of the drawn boxes.
        """
        self.names = names
        self.score_threshold = score_threshold

    def draw(self, image: np.ndarray, detections: Detections) -> np.ndarray:
        """Draw the boxes above the score threshold with their class and score.

        Args:
            image: BGR image.
            detections: detections with boxes normalized to the image.

        Returns:
            Copy of the image with the boxes drawn.
        """
        height, width = image.shape[:2]
        drawn = image.copy()
        keep = detections.scores >= self.score_threshold
        boxes = detections.convert("xyxy", (width, height))[keep].round().int().tolist()
        scores = detections.scores[keep].tolist()
        labels = detections.labels[keep].tolist()

        # line and text sizes follow the image size
        thickness = max(round(max(height, width) / 300), 1)
        font_scale = 0.4 * thickness

        for (x1, y1, x2, y2), score, label in zip(boxes, scores, labels):
            hsv = np.uint8([[[label * 180 // len(self.names), 200, 255]]])
            color = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].tolist()
            text = f"{self.names[label]} {score:.2f}"
            (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            top = max(y1 - text_height - baseline, 0)

            cv2.rectangle(drawn, (x1, y1), (x2, y2), color, thickness)
            cv2.rectangle(drawn, (x1, top), (x1 + text_width, top + text_height + baseline), color, -1)
            cv2.putText(
                drawn, text, (x1, top + text_height),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA
            )

        return drawn

    def grid(self, images: list[np.ndarray], num_images: int) -> np.ndarray:
        """Fit each image in a square tile keeping its aspect ratio and tile them in a square grid.

        Args:
            images: BGR images, at most num_images.
            num_images: number of tiles, which sets the grid size.

        Returns:
            Grid image, with empty tiles when there are fewer images.
        """
        tile, gap = CONFIG["tile_size"], CONFIG["gap"]
        columns = round(num_images ** 0.5)
        rows = (num_images + columns - 1) // columns
        grid = np.full((rows * tile + (rows - 1) * gap, columns * tile + (columns - 1) * gap, 3), 255, np.uint8)

        for i, image in enumerate(images):
            height, width = image.shape[:2]
            scale = tile / max(height, width)
            new_width, new_height = max(round(width * scale), 1), max(round(height * scale), 1)

            # pad with gray
            boxed = np.full((tile, tile, 3), 128, np.uint8)
            left, top = (tile - new_width) // 2, (tile - new_height) // 2
            boxed[top:top + new_height, left:left + new_width] = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

            x, y = (i % columns) * (tile + gap), (i // columns) * (tile + gap)
            grid[y:y + tile, x:x + tile] = boxed

        return grid
