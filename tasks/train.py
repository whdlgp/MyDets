from datetime import timedelta
from pathlib import Path
import argparse
import csv
import json
import math
import random
import shutil
import time

import numpy as np
import torch
from matplotlib.figure import Figure
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader
from tqdm import tqdm

from datatools.loader import create_loader
from datatools.transforms import create_transform
from metrics.evaluator import Evaluator
from models.base import Targets
from models.builder import build_model
from shared.device import Device
from shared.output_directory import OutputDirectory
from shared.settings import CommonSettings, TrainSettings, read_config, read_settings


class Trainer:
    """Train a detector from a config and save the weights, logs and curves."""

    def __init__(self, config: dict, output: OutputDirectory, device: Device) -> None:
        """Initialize the trainer, resuming from last.pt in the output directory if it exists.

        Args:
            config: config with the common, model and train sections.
            output: output directory to save the weights, logs and curves.
            device: device to train on, with the mixed precision of the train section.
        """
        self.config = config
        self.common = read_settings(CommonSettings, config, "common")
        self.settings = read_settings(TrainSettings, config, "train")
        self.output = output
        self.device = device
        self.dataset_dir = Path(self.settings.dataset_dir)
        self.names = (self.dataset_dir / "names.txt").read_text().splitlines()
        self.epochs = self.settings.epochs
        self.is_main = True

        random.seed(self.settings.seed)
        np.random.seed(self.settings.seed)
        torch.manual_seed(self.settings.seed)

        # model
        self.model = build_model(config["model"], len(self.names)).to(self.device.torch_device)

        if self.settings.init_weights and not self.output.last.exists():
            self.load_weights()

        self.network = self.prepare_model()
        self.ema = AveragedModel(self.model, multi_avg_fn=self.update_ema, use_buffers=True) if self.settings.ema else None

        # data, where close_mosaic_epochs N closes the last N + 1 epochs like the original YOLOX trainer
        self.close_mosaic_epoch = self.epochs - self.settings.close_mosaic_epochs - 1
        self.mosaic = True
        self.train_loader, self.val_loader = self.create_loaders()

        # no weight decay on 1d parameters such as norms and biases
        decay = [p for p in self.model.parameters() if p.ndim > 1]
        no_decay = [p for p in self.model.parameters() if p.ndim <= 1]
        self.optimizer = AdamW([{"params": decay, "weight_decay": self.settings.weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=self.settings.lr)
        self.scheduler = self.create_scheduler()

        self.history = []
        self.best = {"val_loss": {"value": math.inf, "epoch": 0}, "map50_95": {"value": -math.inf, "epoch": 0}}

        if self.output.last.exists():
            self.load_checkpoint()

    def fit(self) -> None:
        """Train for the remaining epochs, saving the outputs after every epoch."""
        start_epoch = len(self.history)
        epoch_times = []

        if self.is_main:
            amp_dtype = self.device.amp_dtype
            print(f"amp: {str(amp_dtype).removeprefix('torch.') if amp_dtype else 'off'}, device: {self.device.torch_device}")

            if start_epoch:
                print(f"resumed from epoch {start_epoch}: {self.output.path}")

        for epoch in range(start_epoch, self.epochs):
            start = time.time()
            self.set_frozen(epoch < self.settings.freeze_epochs)

            # the last epochs train without the mosaic
            mosaic = epoch < self.close_mosaic_epoch

            if mosaic != self.mosaic:
                self.mosaic = mosaic
                self.train_loader, _ = self.create_loaders()

            record = {"epoch": epoch + 1, **self.train_one_epoch(epoch), **self.evaluate(epoch)}
            record["time"] = time.time() - start
            self.history.append(record)
            epoch_times.append(record["time"])
            improved = self.update_best(record)

            if self.is_main:
                self.save_checkpoint()
                self.save_log()
                self.plot_curve()
                self.print_summary(record, improved, epoch_times)

        if self.is_main:
            self.save_result()

    # ==========================================================
    # One epoch
    # ==========================================================

    def train_one_epoch(self, epoch: int) -> dict[str, float]:
        """Train for one epoch.

        Args:
            epoch: 0-based epoch.

        Returns:
            Mean of each loss over the images, with keys prefixed by train_.
        """
        self.model.train()
        state = {"epoch": epoch, "num_epochs": self.epochs}
        sums, count = {}, 0
        progress = tqdm(self.train_loader, desc=f"epoch {epoch + 1}/{self.epochs} train", disable=not self.is_main, leave=False)

        for step, (images, targets) in enumerate(progress):
            images = images.to(self.device.torch_device, non_blocking=True)
            targets = self.move_targets(targets)

            # only the forward runs in mixed precision, and the losses in float32
            with self.device.autocast():
                outputs = self.network(images, targets)

            outputs = {k: v.float() if v.is_floating_point() else v for k, v in outputs.items()}
            losses = self.model.head.loss(outputs, targets, state)

            self.optimizer.zero_grad(set_to_none=True)
            self.device.scaler.scale(losses["loss"]).backward()
            self.device.scaler.step(self.optimizer)
            self.device.scaler.update()
            self.scheduler.step()

            if self.ema is not None:
                self.ema.update_parameters(self.model)

            # keep the sums on the device, which saves a sync every step
            for name, value in losses.items():
                sums[name] = sums.get(name, 0.0) + value.detach() * len(targets)

            count += len(targets)

            # update the progress bar every 20 steps
            if step % 20 == 0:
                loss = sums["loss"].item() / count
                lr = self.optimizer.param_groups[0]["lr"]
                progress.set_postfix(loss=f"{loss:.3f}", lr=f"{lr:.2e}")

        return {f"train_{name}": value.item() / count for name, value in sums.items()}

    @torch.no_grad()
    def evaluate(self, epoch: int) -> dict[str, float]:
        """Compute the val losses and the mAP, with the EMA weights when EMA is on.

        Args:
            epoch: 0-based epoch.

        Returns:
            Mean of each val loss with keys prefixed by val_, map50 and map50_95.
        """
        # the head of the model computes the losses and the detections from the outputs
        network = self.ema.module if self.ema is not None else self.network
        network.eval()
        self.model.eval()
        state = {"epoch": epoch, "num_epochs": self.epochs}
        evaluator = Evaluator(len(self.names))
        sums, count = {}, 0

        for images, targets in tqdm(self.val_loader, desc=f"epoch {epoch + 1}/{self.epochs} val", disable=not self.is_main, leave=False):
            images = images.to(self.device.torch_device, non_blocking=True)
            targets = self.move_targets(targets)

            with self.device.autocast():
                outputs = network(images)

            outputs = {k: v.float() if v.is_floating_point() else v for k, v in outputs.items()}
            losses = self.model.head.loss(outputs, targets, state)
            evaluator.update(self.model.head.decode(outputs), targets, (images.shape[-1], images.shape[-2]))

            for name, value in losses.items():
                sums[name] = sums.get(name, 0.0) + value * len(targets)

            count += len(targets)

        return {**{f"val_{name}": value.item() / count for name, value in sums.items()}, **evaluator.compute()}

    def update_best(self, record: dict[str, float]) -> list[str]:
        """Update the bests with an epoch and save the new best weights.

        Args:
            record: losses and mAP of one epoch.

        Returns:
            Names of the improved values, val_loss and map50_95.
        """
        improved = []

        if record["val_loss"] < self.best["val_loss"]["value"]:
            improved.append("val_loss")

        if record["map50_95"] > self.best["map50_95"]["value"]:
            improved.append("map50_95")

        weights = (self.ema.module if self.ema is not None else self.model).state_dict()

        for name in improved:
            self.best[name] = {"value": record[name], "epoch": record["epoch"]}

            if self.is_main:
                self.output.save(weights, {"val_loss": self.output.best_loss, "map50_95": self.output.best_map}[name])

        return improved

    # ==========================================================
    # Saving and printing
    # ==========================================================

    def save_checkpoint(self) -> None:
        """Save the state to resume (last.pt)."""
        self.output.save({
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "history": self.history,
            "best": self.best,
            "random": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "device": self.device.state()
        }, self.output.last)

    def load_weights(self) -> None:
        """Load the layers of the init_weights file that fit the model, leaving the others as they are."""
        path = Path(self.settings.init_weights)

        if not path.exists():
            raise ValueError(f"no weights {path}")

        weights = self.output.load(path)
        current = self.model.state_dict()
        fitting = {name: value for name, value in weights.items() if name in current and value.shape == current[name].shape}

        if not fitting:
            raise ValueError(f"no layer of {path} fits the model")

        kept = [name for name in current if name not in fitting]
        self.model.load_state_dict(fitting, strict=False)
        kept_names = f" ({', '.join(kept)})" if kept else ""
        print(f"init weights: {len(fitting)} loaded, {len(kept)} kept{kept_names}")

    def load_checkpoint(self) -> None:
        """Restore the state from last.pt, also one saved on another device."""
        # the numpy random state needs pickle
        state = self.output.load(self.output.last, weights_only=False)
        self.model.load_state_dict(state["model"])

        if self.ema is not None:
            self.ema.load_state_dict(state["ema"])

        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.history = state["history"]
        self.best = state["best"]
        random.setstate(state["random"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        self.device.restore(state["device"])

    def save_log(self) -> None:
        """Save the records of the epochs (log.csv)."""
        with open(self.output.log, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.history[0]))
            writer.writeheader()
            writer.writerows(self.history)

    def plot_curve(self) -> None:
        """Save the loss curves and the mAP curves (curve.png)."""
        epochs = [h["epoch"] for h in self.history]
        fig = Figure(figsize=(10, 4))
        loss_ax, map_ax = fig.subplots(1, 2)

        for name in ["train_loss", "val_loss"]:
            loss_ax.plot(epochs, [h[name] for h in self.history], label=name)

        for name in ["map50", "map50_95"]:
            map_ax.plot(epochs, [h[name] for h in self.history], label=name)

        for ax, label in [(loss_ax, "loss"), (map_ax, "mAP")]:
            ax.set_xlabel("epoch")
            ax.set_ylabel(label)
            ax.legend()

        fig.savefig(self.output.curve, dpi=120, bbox_inches="tight")

    def print_summary(self, record: dict[str, float], improved: list[str], epoch_times: list[float]) -> None:
        """Print the losses, the mAP and the bests of an epoch as a tree.

        Args:
            record: losses and mAP of the epoch.
            improved: names of the values that became the best.
            epoch_times: seconds of the epochs trained in this run, for the remaining time.
        """
        elapsed = sum(h["time"] for h in self.history)
        remaining = (self.epochs - record["epoch"]) * sum(epoch_times) / len(epoch_times)
        lines = []

        for split in ["train", "val"]:
            parts = [f"{name.removeprefix(f'{split}_loss_')} {value:.3f}" for name, value in record.items() if name.startswith(f"{split}_loss_")]
            lines.append((f"{split} loss", f"{record[f'{split}_loss']:.3f}  ({', '.join(parts)})", f"{split}_loss"))

        lines += [("map50", f"{record['map50']:.3f}", "map50"), ("map50_95", f"{record['map50_95']:.3f}", "map50_95")]
        lines += [(f"best {name.replace('_loss', ' loss')}", f"{best['value']:.3f}  (epoch {best['epoch']})", None) for name, best in self.best.items()]

        width = max(len(name) for name, _, _ in lines)
        text = [f"epoch {record['epoch']}/{self.epochs}  {record['time']:.0f}s, elapsed {timedelta(seconds=round(elapsed))}, eta {timedelta(seconds=round(remaining))}"]

        for i, (name, value, key) in enumerate(lines):
            mark = "  new best" if key in improved else ""
            text.append(f"{'└─' if i == len(lines) - 1 else '├─'} {name:<{width}}  {value}{mark}")

        tqdm.write("\n".join(text))

    def save_result(self) -> None:
        """Save the records of the two bests (result.json)."""
        result = {f"best_{name}": self.history[best["epoch"] - 1] for name, best in self.best.items()}

        with open(self.output.result, "w") as f:
            json.dump(result, f, indent=2)

    # ==========================================================
    # Setup
    # ==========================================================

    def prepare_model(self) -> nn.Module:
        """Return the model that runs forward, which multi gpu training would wrap."""
        return self.model

    def create_loaders(self) -> tuple[DataLoader, DataLoader]:
        """Create the train loader, without the mosaic when it is closed, and the val loader."""
        transform_args = (self.common.image_size, self.common.mean, self.common.std)
        batch_size, num_workers, pin_memory = self.settings.batch_size, self.settings.num_workers, self.device.pin_memory
        train_blocks = self.settings.transforms

        if not self.mosaic:
            train_blocks = [b for b in train_blocks if b["type"] != "Mosaic"]

        train_transform = create_transform(train_blocks, *transform_args)
        val_transform = create_transform(self.settings.val_transforms, *transform_args)
        train_loader = create_loader(self.dataset_dir / "train", train_transform, batch_size, True, num_workers, pin_memory)
        val_loader = create_loader(self.dataset_dir / "val", val_transform, batch_size, False, num_workers, pin_memory)
        return train_loader, val_loader

    def create_scheduler(self) -> SequentialLR:
        """Create a linear warmup followed by a cosine decay to 0, stepped every batch."""
        steps_per_epoch = len(self.train_loader)
        warmup_steps = max(self.settings.warmup_epochs * steps_per_epoch, 1)
        cosine_steps = max(self.epochs * steps_per_epoch - warmup_steps, 1)
        warmup = LinearLR(self.optimizer, start_factor=1 / warmup_steps, total_iters=warmup_steps)
        cosine = CosineAnnealingLR(self.optimizer, T_max=cosine_steps)
        return SequentialLR(self.optimizer, [warmup, cosine], milestones=[warmup_steps])

    def set_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze the backbone when the state changes."""
        if self.model.backbone.frozen != frozen:
            self.model.backbone.freeze(frozen)

    # ==========================================================
    # Helpers
    # ==========================================================

    def move_targets(self, targets: list[Targets]) -> list[Targets]:
        """Move the targets of a batch to the device."""
        device = self.device.torch_device
        return [Targets(t.boxes.to(device), t.labels.to(device), {k: v.to(device) for k, v in t.extras.items()}) for t in targets]

    @staticmethod
    def update_ema(averaged: list[Tensor], current: list[Tensor], num_averaged: Tensor) -> None:
        """Move the averaged weights toward the current ones, with a decay growing to 0.9998.

        Args:
            averaged: averaged weights of one device and dtype, updated in place.
            current: current weights of the model.
            num_averaged: number of updates so far.
        """
        # integer buffers such as num_batches_tracked follow the model
        if not averaged[0].is_floating_point():
            for a, c in zip(averaged, current):
                a.copy_(c)

            return

        decay = 0.9998 * (1 - math.exp(-(num_averaged.item() + 1) / 2000))

        for a, c in zip(averaged, current):
            a.lerp_(c, 1 - decay)


def main():
    """Train a detector from a config file.

    The outputs and copies of the config and the class names are saved in runs/<config name>/, and an existing last.pt there is resumed.

    Usage: train configs\\<config>.yaml [--device cuda:1] [--debug]
    """
    # read the arguments
    parser = argparse.ArgumentParser(description="Train a detector from a config file.")
    parser.add_argument("config", type=Path, help="config file, such as configs\\<config>.yaml")
    parser.add_argument("--device", help="torch device such as cuda:1 or cpu, the first gpu when available by default")
    parser.add_argument("--debug", action="store_true", help="show where a NaN first occurs, which is much slower")
    args = parser.parse_args()

    if args.debug:
        torch.autograd.set_detect_anomaly(True)

    config = read_config(args.config)
    settings = read_settings(TrainSettings, config, "train")
    output = OutputDirectory.from_config(args.config)

    # benchmark picks the fastest conv for each of the few input sizes of training
    device = Device(args.device, amp=settings.amp, benchmark=True)

    # keep what inference needs next to the weights
    output.path.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, output.config)
    shutil.copy(Path(settings.dataset_dir) / "names.txt", output.names)

    Trainer(config, output, device).fit()
    print(f"\nSaved: {output.path}")


if __name__ == "__main__":
    main()
