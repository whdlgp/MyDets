from pathlib import Path
import argparse
import random
import shutil

import numpy as np
import torch

from engine.common.checkpoint import Checkpoint
from engine.common.device import Device
from engine.common.loader import Loader
from engine.common.output import OutputDirectory
from engine.common.reader import Reader
from engine.common.settings import CommonSettings, TrainSettings
from engine.common.transforms import Compose
from engine.models.builder import Builder
from engine.training.ema import Ema
from engine.training.optimizer import Optimizer
from engine.training.recorder import Recorder
from engine.training.schedule import Schedule
from engine.training.trainer import Trainer


def create_loaders(common: CommonSettings, settings: TrainSettings, device: Device) -> tuple[Loader, Loader, Loader]:
    """Create the train loader with the mosaic, the train loader without it and the val loader.

    Args:
        common: common settings with the image size and the normalization.
        settings: train settings with the dataset, the transforms and the batch.
        device: device the batches are copied to.

    Returns:
        Train loader, closed train loader and val loader.
    """
    # transforms
    image_size = tuple(common.image_size)
    mean = tuple(common.mean)
    std = tuple(common.std)
    closed_blocks = [block for block in settings.transforms if block["type"] != "Mosaic"]
    train_transform = Compose.build(settings.transforms, image_size, mean, std)
    closed_transform = Compose.build(closed_blocks, image_size, mean, std)
    val_transform = Compose.build(settings.val_transforms, image_size, mean, std)

    # loaders
    dataset_dir = Path(settings.dataset_dir)
    batch_size = settings.batch_size
    num_workers = settings.num_workers
    pin_memory = device.pin_memory
    train_loader = Loader(dataset_dir / "train", train_transform, batch_size, True, num_workers, pin_memory)
    closed_loader = Loader(dataset_dir / "train", closed_transform, batch_size, True, num_workers, pin_memory)
    val_loader = Loader(dataset_dir / "val", val_transform, batch_size, False, num_workers, pin_memory)
    return train_loader, closed_loader, val_loader


def main():
    """Train a detector from a config file.

    The outputs and copies of the config and the class names are saved in <runs dir>/<config name>/, and an existing last.pt there is resumed.

    Usage: uv run python -m engine.train configs/<config>.yaml [--device cuda:1] [--debug] [--runs-dir runs]
    """
    # read the arguments
    parser = argparse.ArgumentParser(description="Train a detector from a config file.")
    parser.add_argument("config", type=Path, help="config file, such as configs/<config>.yaml")
    parser.add_argument("--device", help="torch device such as cuda:1 or cpu, the first gpu when available by default")
    parser.add_argument("--debug", action="store_true", help="show where a NaN first occurs, which is much slower")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="directory to save <config name>/ in, runs by default")
    args = parser.parse_args()

    if args.debug:
        torch.autograd.set_detect_anomaly(True)

    reader = Reader(args.config)
    common = reader.settings(CommonSettings, "common")
    settings = reader.settings(TrainSettings, "train")
    output = OutputDirectory(args.runs_dir / args.config.stem)
    dataset_dir = Path(settings.dataset_dir)
    names = (dataset_dir / "names.txt").read_text().splitlines()

    # keep what inference needs next to the weights
    output.path.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, output.config)
    shutil.copy(dataset_dir / "names.txt", output.names)

    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)

    # the benchmark picks the fastest conv for each of the few input sizes of training
    device = Device(args.device, amp=settings.amp, benchmark=True)
    model = Builder().build(reader.config["model"], len(names)).to(device.torch_device)

    # init_weights is for a new training, a resumed one continues from last.pt
    if settings.init_weights and not output.last.exists():
        Checkpoint(Path(settings.init_weights)).apply(model)

    # parts of the training
    train_loader, closed_loader, val_loader = create_loaders(common, settings, device)
    ema = Ema(model, settings.ema_decay, settings.ema_warmup_steps) if settings.ema else None
    optimizer = Optimizer(model, settings.lr, settings.weight_decay, settings.backbone_lr_ratio)
    schedule = Schedule(
        optimizer, len(train_loader), settings.epochs, settings.warmup_epochs,
        settings.flat_epochs, settings.min_lr_epochs, settings.min_lr_ratio
    )
    recorder = Recorder(output.path)
    last = Checkpoint(output.last)
    best_loss = Checkpoint(output.best_loss)
    best_map = Checkpoint(output.best_map)

    trainer = Trainer(
        model, ema, optimizer, schedule,
        train_loader, closed_loader, val_loader,
        recorder, last, best_loss, best_map,
        device, settings.epochs, settings.freeze_epochs, settings.close_mosaic_epochs, settings.clip_grad_norm
    )

    # only the trainer keeps the loaders
    del train_loader, closed_loader, val_loader
    trainer.fit()
    print(f"\nSaved: {output.path}")


if __name__ == "__main__":
    main()
