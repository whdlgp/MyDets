from collections.abc import Callable
from pathlib import Path
import csv
import json
import tempfile
import weakref

import psutil
import torch

from engine.common.checkpoint import Checkpoint
from engine.common.device import Device
from engine.common.loader import Loader
from engine.common.output import OutputDirectory
from engine.common.transforms import Compose
from engine.models.builder import Builder
from engine.training.ema import Ema
from engine.training.optimizer import Optimizer
from engine.training.recorder import Recorder
from engine.training.schedule import Schedule
from engine.training.trainer import State, Trainer
from tests.engine.fake_dataset import make_dataset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CONFIG = {
    "model": {"backbone": {"type": "BasicBackbone"}, "neck": {"type": "BasicNeck"}, "head": {"type": "BasicHead"}},
    "epochs": 6,
    "freeze_epochs": 2,
    "close_mosaic_epochs": 2
}


class SpyLoader:
    """Loader that logs a probe at the start of every epoch, and raises in a given epoch after a given batch."""

    def __init__(self, loader: Loader, probe: Callable[[], bool], crash: tuple[int, int] | None = None) -> None:
        self.loader = loader
        self.probe = probe
        self.crash = crash
        self.log = []

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        self.log.append(self.probe())

        for i, batch in enumerate(self.loader):
            if self.crash == (len(self.log) - 1, i):
                raise RuntimeError("crash")

            yield batch


def build(
    root: Path, directory: Path, epochs: int,
    device: Device, crash: tuple[int, int] | None = None, num_workers: int = 0, clip_grad_norm: float = 0.0
) -> tuple[Trainer, dict]:
    """Build every part of a training of the fake dataset, as engine/train.py would.

    Args:
        root: fake dataset.
        directory: output directory.
        epochs: number of epochs to train.
        device: device to train on.
        crash: (epoch, batch) of the train loader where it raises, None to never raise.
        num_workers: number of worker processes of each loader.
        clip_grad_norm: maximum norm of the gradients, no clipping when 0.

    Returns:
        The trainer, and the parts the test looks at: detector, ema and the two train loaders.
    """
    torch.manual_seed(0)
    plain = Compose.build([], (320, 320), MEAN, STD)
    train = Loader(root / "train", plain, 10, True, num_workers, False)
    closed = Loader(root / "train", plain, 10, True, num_workers, False)
    val = Loader(root / "val", plain, 10, False, num_workers, False)
    detector = Builder().build(CONFIG["model"], 3).to(device.torch_device)
    train_spy = SpyLoader(train, lambda: detector.backbone.frozen, crash)
    closed_spy = SpyLoader(closed, lambda: detector.backbone.frozen)
    ema = Ema(detector)
    optimizer = Optimizer(detector, 0.003, 0.0)
    schedule = Schedule(optimizer, len(train), epochs, 1)
    paths = OutputDirectory(directory)
    paths.path.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(paths.path)
    last = Checkpoint(paths.last)
    best_loss = Checkpoint(paths.best_loss)
    best_map = Checkpoint(paths.best_map)
    trainer = Trainer(
        detector, ema, optimizer, schedule,
        train_spy, closed_spy, val,
        recorder, last, best_loss, best_map,
        device, epochs, CONFIG["freeze_epochs"], CONFIG["close_mosaic_epochs"], clip_grad_norm
    )
    return trainer, {"detector": detector, "ema": ema, "train": train_spy, "closed": closed_spy}


def read_log(directory: Path) -> list[dict[str, float]]:
    """Return the rows of log.csv without the time, which differs between runs."""
    with open(directory / "log.csv", newline="") as f:
        return [{name: float(value) for name, value in row.items() if name != "time"} for row in csv.DictReader(f)]


def max_difference(first: list[dict[str, float]], second: list[dict[str, float]]) -> float:
    """Return the largest difference between the values of two logs."""
    return max(abs(a[name] - b[name]) for a, b in zip(first, second) for name in a)


def main():
    """Train the fake dataset: a full run, a run that crashes and resumes, the best weights and the default device.

    Usage: uv run python -m tests.engine.training.trainer
    """
    cpu = Device("cpu")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "fake"
        make_dataset(root)

        # a training of 6 epochs, with the backbone frozen for 2 and the mosaic closed for 2
        print("1. training of 6 epochs, backbone frozen for 2 epochs and mosaic closed for 2\n")
        full_dir = Path(tmp) / "full"
        full, parts = build(root, full_dir, CONFIG["epochs"], cpu)
        print(f"before fit: state {full.state.name}, epoch {full.epoch}\n")
        full.fit()
        full_log = read_log(full_dir)
        print(f"\nafter fit: state {full.state.name}, epoch {full.epoch}")
        print(f"files: {sorted(path.name for path in full_dir.iterdir())}")
        print(f"train loss {full_log[0]['train_loss']:.3f} -> {full_log[-1]['train_loss']:.3f}, val map50 {full_log[0]['map50']:.3f} -> {full_log[-1]['map50']:.3f}")
        print(f"backbone frozen at the start of each epoch: train loader {parts['train'].log}, closed loader {parts['closed'].log}")
        print(f"status.json: {(full_dir / 'status.json').read_text()}")
        assert full.state == State.DONE and full.epoch == 6 and len(full_log) == 6
        assert {"last.pt", "best_loss.pt", "best_map.pt", "log.csv", "curve.png", "result.json", "status.json"} <= {path.name for path in full_dir.iterdir()}
        assert full_log[-1]["train_loss"] < full_log[0]["train_loss"]

        # the first epochs use the mosaic loader, the last ones the closed loader, and only the first epochs freeze the backbone
        assert parts["train"].log == [True, True, False, False] and parts["closed"].log == [False, False]

        # a training that crashes in the middle of the 4th epoch
        print("\n2. training that crashes in the 4th epoch, after its 3rd batch\n")
        crash_dir = Path(tmp) / "crash"
        crashed, _ = build(root, crash_dir, CONFIG["epochs"], cpu, crash=(3, 2))

        try:
            crashed.fit()
            raise AssertionError("the training did not crash")
        except RuntimeError as error:
            print(f"\nRuntimeError: {error}")

        rows = read_log(crash_dir)
        saved = Checkpoint(OutputDirectory(crash_dir).last).load(weights_only=False)
        print(f"epochs in log.csv {[int(row['epoch']) for row in rows]}, epoch in last.pt {saved['epoch']}")
        assert [int(row["epoch"]) for row in rows] == [1, 2, 3] and saved["epoch"] == 3

        # a new trainer with new parts resumes from last.pt, as after a killed process
        print("\n3. new trainer on the same directory\n")
        resumed, _ = build(root, crash_dir, CONFIG["epochs"], cpu)
        resumed.fit()
        rows = read_log(crash_dir)
        difference = max_difference(full_log, rows)
        print(f"\nepochs in log.csv {[int(row['epoch']) for row in rows]}")
        print(f"largest difference of any logged value from the training without a crash: {difference:.2e}")
        assert [int(row["epoch"]) for row in rows] == [1, 2, 3, 4, 5, 6] and difference < 1e-6

        # the best weights are the ones of the average, not of the model
        print("\n4. best weights of a training of 1 epoch\n")
        ema_dir = Path(tmp) / "ema"
        ema_trainer, parts = build(root, ema_dir, 1, cpu)
        ema_trainer.fit()
        best = Checkpoint(OutputDirectory(ema_dir).best_loss).load()
        average, model = parts["ema"].module.state_dict(), parts["detector"].state_dict()
        same_as_average = all(torch.equal(best[name], average[name]) for name in best)
        same_as_model = all(torch.equal(best[name], model[name]) for name in best)
        print(f"\nbest_loss.pt equals the average: {same_as_average}, equals the model: {same_as_model}")
        assert same_as_average and not same_as_model

        # the default device with mixed precision, which is the gpu when there is one
        print("\n5. training of 2 epochs on the default device with mixed precision\n")
        device = Device(None, amp=True)
        smoke_dir = Path(tmp) / "smoke"
        smoke, _ = build(root, smoke_dir, 2, device)
        smoke.fit()
        rows = read_log(smoke_dir)
        result = json.loads((smoke_dir / "result.json").read_text())
        print(f"\nresult.json: {list(result)}")
        assert smoke.state == State.DONE and all(torch.isfinite(torch.tensor(list(row.values()))).all() for row in rows)

        # the trainer frees the mosaic loader and its workers when the mosaic closes
        print("\n6. training of 3 epochs with a worker per loader, mosaic closed for 2\n")
        workers, parts = build(root, Path(tmp) / "workers", 3, cpu, num_workers=1)
        mosaic = weakref.ref(parts["train"].loader)
        del parts
        workers.fit()
        children = psutil.Process().children()
        print(f"\nmosaic loader after fit: {mosaic()}, worker processes of the closed and val loaders: {len(children)}")
        assert mosaic() is None and len(children) == 2

        # the gradients are clipped to clip_grad_norm before the step
        print("\n7. training of 1 epoch with clip_grad_norm 0.01\n")
        clipped, parts = build(root, Path(tmp) / "clip", 1, cpu, clip_grad_norm=0.01)
        clipped.fit()
        grads = [p.grad.flatten() for p in parts["detector"].parameters() if p.grad is not None]
        norm = torch.cat(grads).norm().item()
        print(f"\ngradient norm of the last step: {norm:.6f}")
        assert abs(norm - 0.01) < 1e-6

    print("\nok")


if __name__ == "__main__":
    main()
