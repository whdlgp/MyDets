from torch import nn

from common.models.base import Backbone, Detector, Head, Neck


class Builder:
    """Builds a detector from the model section of a config."""

    backbones: list[type[Backbone]]
    necks: list[type[Neck]]
    heads: list[type[Head]]
    activations: dict[str, type[nn.Module]]

    def __init__(self) -> None:
        """Initialize the builder with the implemented classes and the activations "gelu", "relu" and "silu"."""
        ...

    def build(self, config: dict, num_classes: int) -> Detector:
        """Build a detector from the model section of a config.

        Args:
            config: model section with the backbone, neck and head sections, each with a type and optional args.
            num_classes: number of object classes, from the dataset.

        Returns:
            Detector with the backbone, neck and head connected in order.
        """
        ...
