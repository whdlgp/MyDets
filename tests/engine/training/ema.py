import torch
from torch import nn

from engine.training.ema import Ema


def main():
    """Show how the average follows the model, and that integer buffers are copied.

    Usage: uv run python -m tests.engine.training.ema
    """
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    nn.init.constant_(model[0].weight, 1.0)
    ema = Ema(model)
    print(f"start: model weight {model[0].weight[0, 0].item():.4f}, average {ema.module[0].weight[0, 0].item():.4f}")

    # the average is a copy that changes only when it is updated
    nn.init.constant_(model[0].weight, 0.0)
    assert ema.module[0].weight[0, 0].item() == 1.0
    nn.init.constant_(model[0].weight, 1.0)

    # early updates copy the model almost entirely, and after 5000 updates the decay is about 0.92
    for _ in range(5000):
        ema.update_parameters(model)

    # the model drops to 0, and the average follows it, by about 8% of the gap per update at this decay
    nn.init.constant_(model[0].weight, 0.0)
    follows, updates = [], 0

    for target in [1, 10, 100, 1000]:
        while updates < target:
            ema.update_parameters(model)
            updates += 1

        follows.append(ema.module[0].weight[0, 0].item())
        print(f"{target:4d} updates after the drop: average {follows[-1]:.4f}")

    assert all(a > b for a, b in zip(follows, follows[1:])) and follows[0] > 0.9 and follows[-1] > 0

    # integer buffers such as num_batches_tracked are copied from the model, not averaged
    model.train()
    model(torch.randn(4, 2))
    model(torch.randn(4, 2))
    ema.update_parameters(model)
    print(f"\nnum_batches_tracked: model {model[1].num_batches_tracked.item()}, average {ema.module[1].num_batches_tracked.item()}")
    assert ema.module[1].num_batches_tracked.item() == model[1].num_batches_tracked.item() == 2

    # a shorter warmup reaches the maximum decay sooner: after 100 updates 0.99 against about 0.05 by default
    short = Ema(model, decay=0.99, warmup_steps=10)
    default = Ema(model)
    nn.init.constant_(model[0].weight, 1.0)

    for _ in range(100):
        short.update_parameters(model)
        default.update_parameters(model)

    nn.init.constant_(model[0].weight, 0.0)
    short.update_parameters(model)
    default.update_parameters(model)
    print(f"\none update after a drop at update 100: decay 0.99 and warmup 10 {short.module[0].weight[0, 0].item():.4f}, defaults {default.module[0].weight[0, 0].item():.4f}")
    assert short.module[0].weight[0, 0].item() > 0.9 and default.module[0].weight[0, 0].item() < 0.1

    # the state saves and loads like a model, which resuming needs
    other = Ema(nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2)))
    print(f"\nnew average before loading: {other.module[0].weight[0, 0].item():.4f}")
    other.load_state_dict(ema.state_dict())
    print(f"after loading the state of the trained one ({ema.module[0].weight[0, 0].item():.6f}): {other.module[0].weight[0, 0].item():.6f}")
    assert torch.equal(other.module[0].weight, ema.module[0].weight)


if __name__ == "__main__":
    main()
