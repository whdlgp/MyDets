import torch
from torch.optim import AdamW

from engine.training.schedule import Schedule


def lr_per_step(schedule: Schedule, optimizer: AdamW, steps: int) -> list[float]:
    """Return the learning rate before each step, stepping the schedule after the optimizer."""
    lrs = []

    for _ in range(steps):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()

    return lrs


def main():
    """Show the learning rate of a warmup followed by a cosine decay, with a flat stretch and a minimum, and that the schedule resumes.

    Usage: uv run python -m tests.engine.training.schedule
    """
    # 10 steps an epoch, 20 epochs, 2 epochs of warmup, so the warmup ends at step 20 of 200
    peak = 1e-3
    optimizer = AdamW([torch.nn.Parameter(torch.zeros(1))], lr=peak)
    schedule = Schedule(optimizer, steps_per_epoch=10, epochs=20, warmup_epochs=2)
    lrs = lr_per_step(schedule, optimizer, 200)

    for step in [0, 1, 10, 19, 20, 60, 110, 199]:
        print(f"step {step:3d}: lr {lrs[step]:.3e}")

    assert abs(lrs[0] - peak / 20) < 1e-12
    assert all(a < b for a, b in zip(lrs[:20], lrs[1:20]))
    assert abs(lrs[20] - peak) < 1e-12
    assert all(a > b for a, b in zip(lrs[20:], lrs[21:]))
    assert lrs[-1] < peak * 1e-3

    # 2 epochs of warmup, 5 flat, 4 at the minimum of half the peak, so the cosine runs from step 70 to 160
    optimizer = AdamW([torch.nn.Parameter(torch.zeros(1))], lr=peak)
    schedule = Schedule(optimizer, steps_per_epoch=10, epochs=20, warmup_epochs=2, flat_epochs=5, min_lr_epochs=4, min_lr_ratio=0.5)
    lrs = lr_per_step(schedule, optimizer, 200)
    print()

    for step in [20, 69, 70, 115, 160, 199]:
        print(f"flat and min lr, step {step:3d}: lr {lrs[step]:.3e}")

    assert all(abs(lr - peak) < 1e-12 for lr in lrs[20:71])
    assert all(a > b for a, b in zip(lrs[70:160], lrs[71:161]))
    assert abs(lrs[115] - 0.75 * peak) < 1e-12
    assert all(abs(lr - 0.5 * peak) < 1e-12 for lr in lrs[160:])

    # a new schedule continues with the same learning rates when the states of the optimizer and the schedule are loaded
    optimizer = AdamW([torch.nn.Parameter(torch.zeros(1))], lr=peak)
    schedule = Schedule(optimizer, steps_per_epoch=10, epochs=20, warmup_epochs=2)
    lr_per_step(schedule, optimizer, 50)
    saved = optimizer.state_dict(), schedule.state_dict()
    expected = lr_per_step(schedule, optimizer, 150)

    optimizer = AdamW([torch.nn.Parameter(torch.zeros(1))], lr=peak)
    resumed = Schedule(optimizer, steps_per_epoch=10, epochs=20, warmup_epochs=2)
    optimizer.load_state_dict(saved[0])
    resumed.load_state_dict(saved[1])
    continued = lr_per_step(resumed, optimizer, 150)
    print(f"\nresumed at step 50: lr {continued[0]:.3e}, the same as the uninterrupted {expected[0]:.3e}")
    assert continued == expected


if __name__ == "__main__":
    main()
