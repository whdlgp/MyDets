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


class StageLoaders:
    """Train loaders of the epoch stages, each created when its stage starts and dropped with its workers when it ends."""

    def __init__(
        self, split_dir: Path, stages: list[tuple[int, int, Callable]],
        batch_size: int, num_workers: int, pin_memory: bool
    ) -> None:
        """Initialize the loaders.

        Args:
            split_dir: split directory with images, labels and optional ignores, next to names.txt.
            stages: (first epoch, end epoch, transform) of each stage, the end epoch excluded, contiguous from epoch 0.
            batch_size: number of images per batch.
            num_workers: number of worker processes.
            pin_memory: copy the batches to pinned memory, for faster transfers to the gpu.
        """
        ...

    def loader(self, epoch: int) -> Loader:
        """Return the loader of an epoch, replacing the loader of the previous stage."""
        ...

    def __len__(self) -> int:
        """Return the number of batches of an epoch, the same in every stage."""
        ...
