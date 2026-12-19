from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class Schedule(LRScheduler):
    """Linear warmup, a flat stretch, a cosine decay and a stretch at the minimum, stepped every batch."""

    def __init__(
        self, optimizer: Optimizer, steps_per_epoch: int, epochs: int, warmup_epochs: int,
        flat_epochs: int = ..., min_lr_epochs: int = ..., min_lr_ratio: float = ...
    ) -> None:
        """Initialize the schedule.

        Args:
            optimizer: optimizer whose learning rate is scheduled.
            steps_per_epoch: number of batches of an epoch.
            epochs: number of epochs to train.
            warmup_epochs: epochs of the linear warmup.
            flat_epochs: epochs at the peak learning rate after the warmup. Defaults to 0.
            min_lr_epochs: last epochs at the minimum learning rate. Defaults to 0.
            min_lr_ratio: minimum learning rate as a ratio of the peak of each parameter group. Defaults to 0.0.
        """
        ...
