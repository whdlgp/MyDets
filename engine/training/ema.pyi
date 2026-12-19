from torch import nn
from torch.optim.swa_utils import AveragedModel


class Ema(AveragedModel):
    """Exponential moving average of a model, with the decay growing to its maximum."""

    module: nn.Module

    def __init__(self, model: nn.Module, decay: float = ..., warmup_steps: int = ...) -> None:
        """Initialize the average.

        Args:
            model: model to average, whose buffers are averaged too.
            decay: maximum decay. Defaults to 0.9998.
            warmup_steps: updates over which the decay grows, as the time constant of 1 - exp(-updates / warmup_steps). Defaults to 2000.
        """
        ...
