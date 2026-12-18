from torch import nn
from torch.optim import AdamW


class Optimizer(AdamW):
    """AdamW, no weight decay on norms and biases, backbone learning rate as a ratio of lr."""

    def __init__(self, model: nn.Module, lr: float, weight_decay: float, backbone_lr_ratio: float = 1.0) -> None:
        """Initialize the optimizer.

        Args:
            model: model whose parameters are optimized.
            lr: peak learning rate.
            weight_decay: weight decay of the weights, which norms and biases (1d parameters) do not get.
            backbone_lr_ratio: learning rate of backbone as a ratio of lr. Defaults to 1.0.
        """
        backbone = [p for name, p in model.named_parameters() if name.startswith("backbone.")]
        rest = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
        backbone_lr = lr * backbone_lr_ratio
        groups = []

        # no weight decay on 1d parameters such as norms and biases
        for params, group_lr in [(rest, lr), (backbone, backbone_lr)]:
            decay = [p for p in params if p.ndim > 1]
            no_decay = [p for p in params if p.ndim <= 1]
            groups += [
                {"params": decay, "lr": group_lr, "weight_decay": weight_decay},
                {"params": no_decay, "lr": group_lr, "weight_decay": 0.0}
            ]

        super().__init__(groups, lr=lr)
