from torch.optim import Optimizer
from torch.optim.lr_scheduler import SequentialLR


class Schedule(SequentialLR):
    """Linear warmup followed by a cosine decay to 0, stepped every batch."""

    def __init__(self, optimizer: Optimizer, steps_per_epoch: int, epochs: int, warmup_epochs: int) -> None:
        """Initialize the schedule.

        Args:
            optimizer: optimizer whose learning rate is scheduled.
            steps_per_epoch: number of batches of an epoch.
            epochs: number of epochs to train.
            warmup_epochs: epochs of the linear warmup.
        """
        ...
