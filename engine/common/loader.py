from collections.abc import Callable
from pathlib import Path

import cv2
from torch import distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from .dataset import DetectionDataset


class Loader(DataLoader):
    """Data loader of the images and targets of one split, with the transform run on each batch in the workers."""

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
        dataset = DetectionDataset(split_dir)
        sampler = None

        # evaluation needs every image exactly once, which the padding of DistributedSampler breaks
        if dist.is_available() and dist.is_initialized():
            sampler = DistributedSampler(dataset) if shuffle else range(dist.get_rank(), len(dataset), dist.get_world_size())
            shuffle = False

        # the workers stay alive over the epochs
        persistent_workers = num_workers > 0
        super().__init__(dataset, batch_size, shuffle=shuffle, sampler=sampler, num_workers=num_workers, collate_fn=transform,
                         worker_init_fn=init_worker, pin_memory=pin_memory, persistent_workers=persistent_workers)


def init_worker(worker_id: int) -> None:
    """Stop the opencv threads of a data loader worker."""
    cv2.setNumThreads(0)
