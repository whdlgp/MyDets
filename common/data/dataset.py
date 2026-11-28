from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from common.data.image import ImageFile

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png"}


class DetectionDataset(Dataset):
    """Images, labels and ignored boxes of one split of a dataset directory."""

    def __init__(self, split_dir: Path) -> None:
        """Initialize the dataset.

        Args:
            split_dir: split directory with images, labels and optional ignores, next to names.txt.
        """
        self.split_dir = Path(split_dir)
        self.names = (self.split_dir.parent / "names.txt").read_text().splitlines()
        self.image_paths = sorted(p for p in (self.split_dir / "images").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read an image as BGR, its labels and its ignored boxes.

        Returns:
            BGR image, labels and ignored boxes, each box as (class, cx, cy, w, h) normalized.
        """
        path = self.image_paths[index]
        image = ImageFile(path).read()
        return image, self.read_boxes("labels", path.stem), self.read_boxes("ignores", path.stem)

    def read_boxes(self, folder: str, stem: str) -> np.ndarray:
        """Read the boxes of a label file, empty when the file does not exist.

        Args:
            folder: labels or ignores.
            stem: file name of the image without the suffix.

        Returns:
            Boxes of shape (N, 5) as (class, cx, cy, w, h) normalized.
        """
        path = self.split_dir / folder / f"{stem}.txt"

        if not path.exists():
            return np.zeros((0, 5), np.float32)

        return np.array(path.read_text().split(), np.float32).reshape(-1, 5)
