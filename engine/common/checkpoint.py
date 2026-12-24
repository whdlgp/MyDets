from collections import Counter
from contextlib import suppress
from pathlib import Path
import time

import torch
from torch import Tensor, nn


class Checkpoint:
    """Weights or a checkpoint file, saved so that it loads on any device."""

    def __init__(self, path: Path) -> None:
        """Initialize the checkpoint.

        Args:
            path: file to save to and load from.
        """
        self.path = Path(path)

    def save(self, value: object) -> None:
        """Save weights or a checkpoint with every tensor moved to the cpu, so that it loads on any device.

        Args:
            value: tensor, or dicts, lists and tuples of tensors and other values.
        """
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        torch.save(move_to_cpu(value), temp)

        # another process may hold the file for a moment, such as one loading it
        for _ in range(9):
            with suppress(PermissionError):
                temp.replace(self.path)
                return
            time.sleep(0.1)

        temp.replace(self.path)

    def load(self, weights_only: bool = True) -> object:
        """Load weights or a checkpoint on the cpu, also files that earlier versions saved with gpu tensors.

        Args:
            weights_only: refuse pickled objects other than tensors and plain containers. Defaults to True.

        Returns:
            Loaded value, with the tensors on the cpu.
        """
        return torch.load(self.path, map_location="cpu", weights_only=weights_only)

    def apply(self, model: nn.Module) -> None:
        """Load the layers of this file that fit the model, leaving the others as they are.

        Args:
            model: model whose matching layers are overwritten in place.
        """
        if not self.path.exists():
            raise ValueError(f"no weights {self.path}")

        weights = self.load()
        current = model.state_dict()
        fitting = {name: value for name, value in weights.items() if name in current and value.shape == current[name].shape}

        if not fitting:
            raise ValueError(f"no layer of {self.path} fits the model")

        skipped = Counter(name.split(".")[0] for name in current if name not in fitting)
        model.load_state_dict(fitting, strict=False)
        skipped_parts = f" ({', '.join(f'{part} {count}' for part, count in skipped.items())})" if skipped else ""
        print(f"init weights: {len(fitting)} loaded, {skipped.total()} skipped{skipped_parts}")


def move_to_cpu(value: object) -> object:
    """Move every tensor in nested dicts, lists and tuples to the cpu."""
    if isinstance(value, Tensor):
        return value.cpu()

    if isinstance(value, dict):
        return {k: move_to_cpu(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return type(value)(move_to_cpu(v) for v in value)

    return value
