from enum import Enum

from engine.common.checkpoint import Checkpoint
from engine.common.device import Device
from engine.common.loader import Loader
from engine.models.base import Detector
from .ema import Ema
from .optimizer import Optimizer
from .recorder import Recorder
from .schedule import Schedule


class State(Enum):
    """Step of the training that the trainer is in."""

    PREPARE = ...
    TRAIN = ...
    EVALUATE = ...
    RECORD = ...
    DONE = ...


class Trainer:
    """Train a detector from the parts it is given, saving the records and the checkpoints after every epoch."""

    state: State
    epoch: int

    def __init__(
        self, model: Detector, ema: Ema | None, optimizer: Optimizer, schedule: Schedule,
        train_loader: Loader, closed_loader: Loader, val_loader: Loader,
        recorder: Recorder, last: Checkpoint, best_loss: Checkpoint, best_map: Checkpoint,
        device: Device, epochs: int, freeze_epochs: int, close_mosaic_epochs: int, clip_grad_norm: float = ...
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
        ...

    def fit(self) -> None:
        """Train for the remaining epochs, saving the outputs after every epoch."""
        ...
