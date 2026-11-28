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
        # no weight decay on 1d parameters such as norms and biases
        decay = [p for p in model.parameters() if p.ndim > 1]
        no_decay = [p for p in model.parameters() if p.ndim <= 1]
        super().__init__([{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=lr)
