from collections.abc import Callable
from pathlib import Path

from torch.utils.data import DataLoader

from .dataset import DetectionDataset


class Loader(DataLoader):
    """Data loader of the images and targets of one split, with the transform run on each batch in the workers."""

    dataset: DetectionDataset

    def __init__(
        self, split_dir: Path, transform: Callable,
        batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool
    ) -> None:
        """Initialize the loader.

        In distributed training, the images are split over the processes.

        Args:
            split_dir: split directory with images, labels and optional ignores, next to names.txt.
            transform: transform from a list of dataset samples to the model input and the targets.
            batch_size: number of images per batch.
            shuffle: whether to shuffle the images every epoch.
            num_workers: number of worker processes.
            pin_memory: copy the batches to pinned memory, for faster transfers to the gpu.
        """
        ...
