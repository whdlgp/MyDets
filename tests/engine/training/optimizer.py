import torch
from torch import nn

from engine.training.optimizer import Optimizer


def main():
    """Show which parameters get the weight decay, and that only they shrink.

    Usage: uv run python -m tests.engine.training.optimizer
    """
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Flatten(), nn.Linear(4, 2))
    names = {id(p): name for name, p in model.named_parameters()}

    for p in model.parameters():
        nn.init.constant_(p, 1.0)

    optimizer = Optimizer(model, lr=0.1, weight_decay=0.5)

    # the parameters of the two groups
    for group in optimizer.param_groups:
        print(f"weight_decay {group['weight_decay']}: {[(names[id(p)], tuple(p.shape)) for p in group['params']]}")

    decay, no_decay = optimizer.param_groups
    assert [names[id(p)] for p in decay["params"]] == ["0.weight", "3.weight"] and decay["weight_decay"] == 0.5
    assert [names[id(p)] for p in no_decay["params"]] == ["0.bias", "1.weight", "1.bias", "3.bias"] and no_decay["weight_decay"] == 0.0

    # a step with zero gradients leaves only the weight decay: weights shrink by lr * weight_decay, norms and biases stay
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    for p in model.parameters():
        p.grad = torch.zeros_like(p)

    optimizer.step()
    print()

    for name, p in model.named_parameters():
        ratio = (p.detach() / before[name]).mean().item()
        print(f"{name:10s} after / before = {ratio:.4f}")

        if name in ["0.weight", "3.weight"]:
            assert torch.allclose(p.detach(), before[name] * 0.95)
        else:
            assert torch.equal(p.detach(), before[name])


if __name__ == "__main__":
    main()
