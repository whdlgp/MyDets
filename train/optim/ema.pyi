from torch import nn
from torch.optim.swa_utils import AveragedModel


class Ema(AveragedModel):
    """Exponential moving average of a model, with the decay growing to 0.9998."""

    module: nn.Module

    def __init__(self, model: nn.Module) -> None:
        """Initialize the average.

        Args:
            model: model to average, whose buffers are averaged too.
        """
        ...
