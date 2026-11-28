from torch import nn
from torch.optim import AdamW


class Optimizer(AdamW):
    """AdamW without weight decay on norms and biases."""

    def __init__(self, model: nn.Module, lr: float, weight_decay: float) -> None:
        """Initialize the optimizer.

        Args:
            model: model whose parameters are optimized.
            lr: peak learning rate.
            weight_decay: weight decay of the weights, which norms and biases (1d parameters) do not get.
        """
        ...
