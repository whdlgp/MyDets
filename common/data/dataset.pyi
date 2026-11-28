from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

IMAGE_SUFFIXES: set[str]


class DetectionDataset(Dataset):
    """Images, labels and ignored boxes of one split of a dataset directory."""

    split_dir: Path
    names: list[str]
    image_paths: list[Path]

    def __init__(self, split_dir: Path) -> None:
        """Initialize the dataset.

        Args:
            split_dir: split directory with images, labels and optional ignores, next to names.txt.
        """
        ...

    def __len__(self) -> int:
        """Return the number of images."""
        ...

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read an image as BGR, its labels and its ignored boxes.

        Returns:
            BGR image, labels and ignored boxes, each box as (class, cx, cy, w, h) normalized.
        """
        ...
