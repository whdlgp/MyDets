from pathlib import Path

from torch import nn


class Checkpoint:
    """Weights or a checkpoint file, saved so that it loads on any device."""

    path: Path

    def __init__(self, path: Path) -> None:
        """Initialize the checkpoint.

        Args:
            path: file to save to and load from.
        """
        ...

    def save(self, value: object) -> None:
        """Save weights or a checkpoint with every tensor moved to the cpu, so that it loads on any device.

        Args:
            value: tensor, or dicts, lists and tuples of tensors and other values.
        """
        ...

    def load(self, weights_only: bool = ...) -> object:
        """Load weights or a checkpoint on the cpu, also files that earlier versions saved with gpu tensors.

        Args:
            weights_only: refuse pickled objects other than tensors and plain containers. Defaults to True.

        Returns:
            Loaded value, with the tensors on the cpu.
        """
        ...

    def apply(self, model: nn.Module) -> None:
        """Load the layers of this file that fit the model, leaving the others as they are.

        Args:
            model: model whose matching layers are overwritten in place.
        """
        ...
