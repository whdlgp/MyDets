from functools import partial
import math

from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel


class Ema(AveragedModel):
    """Exponential moving average of a model, with the decay growing to its maximum."""

    def __init__(self, model: nn.Module, decay: float = 0.9998, warmup_steps: int = 2000) -> None:
        """Initialize the average.

        Args:
            model: model to average, whose buffers are averaged too.
            decay: maximum decay. Defaults to 0.9998.
            warmup_steps: updates over which the decay grows, as the time constant of 1 - exp(-updates / warmup_steps). Defaults to 2000.
        """
        super().__init__(model, multi_avg_fn=partial(update_ema, decay=decay, warmup_steps=warmup_steps), use_buffers=True)


def update_ema(averaged: list[Tensor], current: list[Tensor], num_averaged: Tensor, decay: float, warmup_steps: int) -> None:
    """Move the averaged weights toward the current ones, with a decay growing to its maximum.

    Args:
        averaged: averaged weights of one device and dtype, updated in place.
        current: current weights of the model.
        num_averaged: number of updates so far.
        decay: maximum decay.
        warmup_steps: updates over which the decay grows.
    """
    # integer buffers such as num_batches_tracked follow the model
    if not averaged[0].is_floating_point():
        for a, c in zip(averaged, current):
            a.copy_(c)

        return

    step_decay = decay * (1 - math.exp(-(num_averaged.item() + 1) / warmup_steps))

    for a, c in zip(averaged, current):
        a.lerp_(c, 1 - step_decay)
