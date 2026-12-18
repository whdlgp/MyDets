from enum import Enum, auto
import random
import time

import numpy as np
import torch

from engine.common.checkpoint import Checkpoint
from engine.common.device import Device
from engine.common.evaluator import Evaluator
from engine.common.loader import Loader
from engine.common.progress import Progress
from engine.common.structures import Targets
from engine.models.base import Detector
from .ema import Ema
from .optimizer import Optimizer
from .recorder import Recorder
from .schedule import Schedule
from .structures import EpochRecord

CONFIG = {
    "publish_seconds": 1
}


class State(Enum):
    """Step of the training that the trainer is in."""

    PREPARE = auto()
    TRAIN = auto()
    EVALUATE = auto()
    RECORD = auto()
    DONE = auto()


class Trainer:
    """Train a detector from the parts it is given, saving the records and the checkpoints after every epoch."""

    def __init__(
        self, model: Detector, ema: Ema | None, optimizer: Optimizer, schedule: Schedule,
        train_loader: Loader, closed_loader: Loader, val_loader: Loader,
        recorder: Recorder, last: Checkpoint, best_loss: Checkpoint, best_map: Checkpoint,
        device: Device, epochs: int, freeze_epochs: int, close_mosaic_epochs: int, clip_grad_norm: float = 0.0
    ) -> None:
        """Initialize the trainer.

        Args:
            model: detector on the device.
            ema: average of the model, which is evaluated and saved in place of the model, None to use the model itself.
            optimizer: optimizer of the model.
            schedule: schedule of the optimizer, stepped every batch.
            train_loader: train loader with the mosaic.
            closed_loader: train loader without the mosaic, used for the last close_mosaic_epochs epochs.
            val_loader: val loader.
            recorder: recorder that saves the log, the curves and the live state.
            last: checkpoint to resume from, which is saved after every epoch and resumed when the file exists.
            best_loss: file for the weights with the lowest val loss.
            best_map: file for the weights with the highest map50_95.
            device: device of the model, with its mixed precision.
            epochs: number of epochs to train.
            freeze_epochs: first epochs with the backbone frozen.
            close_mosaic_epochs: mosaic off for the last N epochs, none when 0.
            clip_grad_norm: maximum norm of the gradients, no clipping when 0. Defaults to 0.0.
        """
        self.model = model
        self.ema = ema
        self.optimizer = optimizer
        self.schedule = schedule
        self.train_loader = train_loader
        self.closed_loader = closed_loader
        self.val_loader = val_loader
        self.recorder = recorder
        self.last = last
        self.best_loss = best_loss
        self.best_map = best_map
        self.device = device
        self.epochs = epochs
        self.freeze_epochs = freeze_epochs
        self.close_mosaic_epochs = close_mosaic_epochs
        self.clip_grad_norm = clip_grad_norm

        # progress of the training, where epoch counts the finished epochs
        self.state = State.PREPARE
        self.epoch = 0

        # progress inside an epoch, where batches is None while no epoch is running
        self.batches = None
        self.evaluator = None
        self.sums = {}
        self.count = 0
        self.step = 0
        self.steps = 0
        self.started = 0.0
        self.published = 0.0
        self.train_means = {}
        self.val_means = {}
        self.metrics = {}

    def fit(self) -> None:
        """Train for the remaining epochs, saving the outputs after every epoch."""
        try:
            while self.state != State.DONE:
                match self.state:
                    case State.PREPARE:
                        self.prepare()
                        self.state = State.TRAIN if self.epoch < self.epochs else State.DONE

                    case State.TRAIN:
                        if self.train():
                            self.state = State.EVALUATE

                    case State.EVALUATE:
                        if self.evaluate():
                            self.state = State.RECORD

                    case State.RECORD:
                        self.record()
                        self.state = State.TRAIN if self.epoch < self.epochs else State.DONE
        finally:
            if self.batches is not None:
                self.batches.close()

        self.recorder.state("DONE", {"epoch": self.epoch, "epochs": self.epochs})
        self.recorder.finish()

    def prepare(self) -> None:
        """Resume from the last checkpoint when it exists."""
        self.recorder.state("PREPARE", {"epochs": self.epochs})
        amp_dtype = self.device.amp_dtype
        print(f"amp: {str(amp_dtype).removeprefix('torch.') if amp_dtype else 'off'}, device: {self.device.torch_device}")

        if not self.last.path.exists():
            return

        # restore every state of the epoch where the training stopped
        state = self.last.load(weights_only=False)
        self.model.load_state_dict(state["model"])

        if self.ema is not None:
            self.ema.load_state_dict(state["ema"])

        self.optimizer.load_state_dict(state["optimizer"])
        self.schedule.load_state_dict(state["schedule"])
        self.epoch = state["epoch"]
        random.setstate(state["random"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        self.device.restore(state["device"])
        print(f"resumed from epoch {self.epoch}: {self.last.path.parent}")

    def train(self) -> bool:
        """Train one batch, starting the epoch with its first batch.

        Returns:
            True when there is no batch left in the epoch.
        """
        # start of an epoch
        if self.batches is None:
            is_frozen = self.epoch < self.freeze_epochs

            if self.model.backbone.frozen != is_frozen:
                self.model.backbone.freeze(is_frozen)

            # mosaic off for the last close_mosaic_epochs epochs
            is_closed = self.epoch >= self.epochs - self.close_mosaic_epochs
            if is_closed:
                self.train_loader = None
                loader = self.closed_loader
            else:
                loader = self.train_loader

            description = f"epoch {self.epoch + 1}/{self.epochs} train"
            self.batches = iter(Progress(loader, description, True))
            self.model.train()
            self.sums = {}
            self.count = 0
            self.step = 0
            self.steps = len(loader)
            self.started = time.time()
            self.published = float("-inf")

        # next batch, or the end of the epoch
        try:
            images, targets = next(self.batches)
        except StopIteration:
            self.batches = None
            self.train_means = {name: value.item() / self.count for name, value in self.sums.items()}
            return True

        # move the batch to the device
        device = self.device.torch_device
        images = images.to(device, non_blocking=True)
        targets = [Targets(t.boxes.to(device), t.labels.to(device), {k: v.to(device) for k, v in t.extras.items()}) for t in targets]

        # forward in mixed precision, losses in float32
        with self.device.autocast():
            outputs = self.model(images, targets)

        outputs = {k: v.float() if v.is_floating_point() else v for k, v in outputs.items()}
        losses = self.model.head.loss(outputs, targets, {"epoch": self.epoch, "num_epochs": self.epochs})

        # update the weights
        self.optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()

        if self.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)

        self.optimizer.step()
        self.schedule.step()

        if self.ema is not None:
            self.ema.update_parameters(self.model)

        # sums of the epoch, kept on the device to save a sync every step
        for name, value in losses.items():
            self.sums[name] = self.sums.get(name, 0.0) + value.detach() * len(targets)

        self.count += len(targets)

        # live state every second
        now = time.monotonic()

        if now - self.published >= CONFIG["publish_seconds"]:
            means = {name: value.item() / self.count for name, value in self.sums.items()}
            progress = {"epoch": self.epoch + 1, "epochs": self.epochs, "step": self.step + 1, "steps": self.steps}
            self.recorder.state("TRAIN", {**progress, "lr": self.optimizer.param_groups[0]["lr"], **means})
            self.published = now

        self.step += 1
        return False

    @torch.no_grad()
    def evaluate(self) -> bool:
        """Evaluate one val batch with the average of the model when there is one, starting with its first batch.

        Returns:
            True when there is no batch left in the val loader.
        """
        network = self.ema.module if self.ema is not None else self.model

        # start of the evaluation
        if self.batches is None:
            network.eval()
            description = f"epoch {self.epoch + 1}/{self.epochs} val"
            self.batches = iter(Progress(self.val_loader, description, True))
            self.evaluator = Evaluator(network.head.num_classes)
            self.sums = {}
            self.count = 0
            self.step = 0
            self.published = float("-inf")

        # next batch, or the end of the evaluation
        try:
            images, targets = next(self.batches)
        except StopIteration:
            self.batches = None
            self.val_means = {name: value.item() / self.count for name, value in self.sums.items()}
            self.metrics = self.evaluator.compute()
            return True

        # move the batch to the device
        device = self.device.torch_device
        images = images.to(device, non_blocking=True)
        targets = [Targets(t.boxes.to(device), t.labels.to(device), {k: v.to(device) for k, v in t.extras.items()}) for t in targets]

        # forward in mixed precision, losses in float32
        with self.device.autocast():
            outputs = network(images)

        outputs = {k: v.float() if v.is_floating_point() else v for k, v in outputs.items()}
        losses = network.head.loss(outputs, targets, {"epoch": self.epoch, "num_epochs": self.epochs})

        # detections for the mAP
        self.evaluator.update(network.head.decode(outputs), targets, (images.shape[-1], images.shape[-2]))

        # sums of the evaluation
        for name, value in losses.items():
            self.sums[name] = self.sums.get(name, 0.0) + value * len(targets)

        self.count += len(targets)

        # live state every second
        now = time.monotonic()

        if now - self.published >= CONFIG["publish_seconds"]:
            progress = {"epoch": self.epoch + 1, "epochs": self.epochs, "step": self.step + 1, "steps": len(self.val_loader)}
            self.recorder.state("EVALUATE", progress)
            self.published = now

        self.step += 1
        return False

    def record(self) -> None:
        """Record the epoch, save the best weights and the checkpoint, and print the summary."""
        self.recorder.state("RECORD", {"epoch": self.epoch + 1, "epochs": self.epochs})

        # record of the epoch, with the parts of the losses apart from the total
        train_parts = {name: value for name, value in self.train_means.items() if name != "loss"}
        val_parts = {name: value for name, value in self.val_means.items() if name != "loss"}
        record = EpochRecord(
            self.epoch + 1, time.time() - self.started,
            self.train_means["loss"], self.val_means["loss"],
            self.metrics["map50"], self.metrics["map50_95"],
            train_parts, val_parts
        )
        improved = self.recorder.epoch(record)

        # weights of the new bests, from the average when there is one
        weights = (self.ema.module if self.ema is not None else self.model).state_dict()
        files = {"val_loss": self.best_loss, "map50_95": self.best_map}

        for name in improved:
            files[name].save(weights)

        # state to resume from, saved after the record so that it never gets ahead of it
        self.epoch += 1
        self.last.save({
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "optimizer": self.optimizer.state_dict(),
            "schedule": self.schedule.state_dict(),
            "epoch": self.epoch,
            "random": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "device": self.device.state()
        })
        self.recorder.summary(self.epochs)
