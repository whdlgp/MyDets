import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class Schedule(LRScheduler):
    """Linear warmup, a flat stretch, a cosine decay and a stretch at the minimum, stepped every batch."""

    def __init__(
        self, optimizer: Optimizer, steps_per_epoch: int, epochs: int, warmup_epochs: int,
        flat_epochs: int = 0, min_lr_epochs: int = 0, min_lr_ratio: float = 0.0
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
        min_lr_steps = min_lr_epochs * steps_per_epoch
        self.warmup_steps = max(warmup_epochs * steps_per_epoch, 1)
        self.flat_steps = flat_epochs * steps_per_epoch
        self.cosine_steps = max(epochs * steps_per_epoch - self.warmup_steps - self.flat_steps - min_lr_steps, 1)
        self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        """Return the learning rate of each parameter group at the current step."""
        step = self.last_epoch

        if step < self.warmup_steps:
            start = 1 / self.warmup_steps
            factor = start + (1 - start) * step / self.warmup_steps
        else:
            progress = min(max(step - self.warmup_steps - self.flat_steps, 0) / self.cosine_steps, 1)
            factor = self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

        return [base_lr * factor for base_lr in self.base_lrs]
