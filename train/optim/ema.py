import math

from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel


class Ema(AveragedModel):
    """Exponential moving average of a model, with the decay growing to 0.9998."""

    def __init__(self, model: nn.Module) -> None:
        """Initialize the average.

        Args:
            model: model to average, whose buffers are averaged too.
        """
        super().__init__(model, multi_avg_fn=update_ema, use_buffers=True)


def update_ema(averaged: list[Tensor], current: list[Tensor], num_averaged: Tensor) -> None:
    """Move the averaged weights toward the current ones, with a decay growing to 0.9998.

    Args:
        averaged: averaged weights of one device and dtype, updated in place.
        current: current weights of the model.
        num_averaged: number of updates so far.
    """
    # integer buffers such as num_batches_tracked follow the model
    if not averaged[0].is_floating_point():
        for a, c in zip(averaged, current):
            a.copy_(c)

        return

    decay = 0.9998 * (1 - math.exp(-(num_averaged.item() + 1) / 2000))

    for a, c in zip(averaged, current):
        a.lerp_(c, 1 - decay)
