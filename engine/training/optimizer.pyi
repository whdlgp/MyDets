from torch import nn
from torch.optim import AdamW


class Optimizer(AdamW):
    """AdamW, no weight decay on norms and biases, backbone learning rate as a ratio of lr."""

    def __init__(self, model: nn.Module, lr: float, weight_decay: float, backbone_lr_ratio: float = ...) -> None:
        """Initialize the optimizer.

        Args:
            model: model whose parameters are optimized.
            lr: peak learning rate.
            weight_decay: weight decay of the weights, which norms and biases (1d parameters) do not get.
            backbone_lr_ratio: learning rate of backbone as a ratio of lr. Defaults to 1.0.
        """
        ...
