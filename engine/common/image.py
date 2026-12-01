from pathlib import Path

import cv2
import numpy as np


class ImageFile:
    """Image file read and saved as a BGR array, also at non-ascii paths on windows."""

    def __init__(self, path: Path) -> None:
        """Initialize the image file.

        Args:
            path: image file to read, or to save to.
        """
        self.path = Path(path)

    def read(self) -> np.ndarray:
        """Read the image as BGR."""
        # imdecode also reads non-ascii paths on windows
        image = cv2.imdecode(np.fromfile(self.path, np.uint8), cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError(f"cannot read image {self.path}")

        return image

    def save(self, image: np.ndarray) -> None:
        """Save a BGR image in the format of the file suffix, creating the directory when it is missing.

        Args:
            image: BGR image.
        """
        encoded = cv2.imencode(self.path.suffix, image)[1]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        encoded.tofile(self.path)
