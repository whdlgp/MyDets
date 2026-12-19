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
        starts = [start for start, _, _ in stages]
        ends = [end for _, end, _ in stages]

        # each stage starts where the previous one ends
        if not stages or starts != [0] + ends[:-1] or any(start >= end for start, end in zip(starts, ends)):
            raise ValueError(f"expected stages contiguous from epoch 0, got {list(zip(starts, ends))}")

        self.split_dir = split_dir
        self.stages = stages
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.stage = None
        self.current = None

        # a loader without workers counts the batches, which every stage has the same number of
        self.steps = len(Loader(split_dir, stages[0][2], batch_size, True, 0, False))

    def loader(self, epoch: int) -> Loader:
        """Return the loader of an epoch, replacing the loader of the previous stage."""
        stage = next(stage for stage in self.stages if stage[0] <= epoch < stage[1])

        # dropping the loader of the previous stage stops its workers
        if stage is not self.stage:
            self.current = None
            self.current = Loader(self.split_dir, stage[2], self.batch_size, True, self.num_workers, self.pin_memory)
            self.stage = stage

        return self.current

    def __len__(self) -> int:
        """Return the number of batches of an epoch, the same in every stage."""
        return self.steps


def init_worker(worker_id: int) -> None:
    """Stop the opencv threads of a data loader worker."""
    cv2.setNumThreads(0)
