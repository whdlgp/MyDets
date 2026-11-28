from pathlib import Path

import numpy as np


class ImageFile:
    """Image file read and saved as a BGR array, also at non-ascii paths on windows."""

    path: Path

    def __init__(self, path: Path) -> None:
        """Initialize the image file.

        Args:
            path: image file to read, or to save to.
        """
        ...

    def read(self) -> np.ndarray:
        """Read the image as BGR."""
        ...

    def save(self, image: np.ndarray) -> None:
        """Save a BGR image in the format of the file suffix, creating the directory when it is missing.

        Args:
            image: BGR image.
        """
        ...
