from pathlib import Path
import csv
import tempfile

import torch
from torch import nn

from engine.common.checkpoint import Checkpoint
from engine.common.device import Device
from engine.common.loader import Loader, StageLoaders
from engine.common.output import OutputDirectory
from engine.common.transforms import Compose
from engine.models.builder import Builder
from engine.training.ema import Ema
from engine.training.optimizer import Optimizer
from engine.training.recorder import Recorder
from engine.training.schedule import Schedule
from engine.training.trainer import Trainer
from tests.engine.fake_dataset import make_dataset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CONFIG = {
    "backbone": {"type": "CSPDarknet53TinyLike"},
    "neck": {"type": "PAFPNLike"},
    "head": {"type": "RTMDetSepNormLike"}
}
EPOCHS = 20


def check_training() -> None:
    """Check that the trainer trains the detectors on the fake dataset, where the loss falls and the mAP rises."""
    device = Device(None)
    print(f"device: {device.torch_device}")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "fake"
        make_dataset(root)
        plain = Compose.build([], (320, 320), MEAN, STD)

        for backbone in ["CSPDarknet53TinyLike", "CSPDarknet53Tiny"]:
            torch.manual_seed(0)
            train = StageLoaders(root / "train", [(0, EPOCHS, plain)], 10, 0, device.pin_memory)
            val = Loader(root / "val", plain, 10, False, 0, device.pin_memory)
            detector = Builder().build(CONFIG | {"backbone": {"type": backbone}}, 3).to(device.torch_device)
            optimizer = Optimizer(detector, 0.003, 0.0)
            schedule = Schedule(optimizer, len(train), EPOCHS, 1)
            directory = Path(tmp) / backbone
            directory.mkdir()
            paths = OutputDirectory(directory)
            trainer = Trainer(
                detector, Ema(detector), optimizer, schedule, train, val,
                Recorder(directory), Checkpoint(paths.last), Checkpoint(paths.best_loss), Checkpoint(paths.best_map),
                device, EPOCHS, 0
            )
            trainer.fit()

            with open(directory / "log.csv", newline="") as f:
                rows = list(csv.DictReader(f))

            first, last = rows[0], rows[-1]
            print(f"{backbone}: train loss {float(first['train_loss']):.3f} -> {float(last['train_loss']):.3f}, val map50 {float(first['map50']):.3f} -> {float(last['map50']):.3f}")
            assert float(last["train_loss"]) < float(first["train_loss"]) and float(last["map50"]) > float(first["map50"]) and float(last["map50"]) > 0.2


def check_builder() -> None:
    """Check that the builder builds the detector from the config and passes the norm option on."""
    builder = Builder()
    detector = builder.build(CONFIG | {"backbone": {"type": "CSPDarknet53TinyLike", "args": {"norm": "bn", "depthwise_kernel_size": 3}}}, 5)
    print(f"neck in_channels {detector.neck.in_channels}, head in_channels {detector.head.in_channels}, in_strides {detector.head.in_strides}, num_classes {detector.head.num_classes}")
    assert detector.neck.in_channels == [128, 256, 512] and detector.head.in_channels == [128] * 3 and detector.head.in_strides == [8, 16, 32]
    assert detector.head.num_classes == 5 and detector.backbone.stage1.bottleneck.depthwise.kernel_size == (3, 3)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in detector.neck.modules()) and any(isinstance(m, nn.BatchNorm2d) for m in detector.backbone.modules())
    outputs = detector.eval()(torch.randn(1, 3, 128, 192))
    assert list(outputs) == ["cls_0", "reg_0", "cls_1", "reg_1", "cls_2", "reg_2"] and outputs["cls_0"].shape == (1, 5, 16, 24)


def main():
    """Check that the builder builds the CSP detectors and that they learn the fake dataset.

    Usage: uv run python -m tests.engine.models.builder
    """
    for name, check in [("builder", check_builder), ("training", check_training)]:
        print(f"\n[{name}]")
        check()


if __name__ == "__main__":
    main()
