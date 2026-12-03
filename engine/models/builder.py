from torch import nn

from .base import Backbone, Detector, Head, Neck
from .backbone.basic import BasicBackbone
from .backbone.cspdarknet53tiny import CSPDarknet53Tiny
from .backbone.cspdarknet53tinylike import CSPDarknet53TinyLike
from .neck.basic import BasicNeck
from .neck.pafpnlike import PAFPNLike
from .head.basic import BasicHead
from .head.rtmdetsepnormlike import RTMDetSepNormLike


class Builder:
    """Builds a detector from the model section of a config."""

    def __init__(self) -> None:
        """Initialize the builder with the implemented classes and the activations "gelu", "relu" and "silu"."""
        # implementations, listed by class
        self.backbones: list[type[Backbone]] = [BasicBackbone, CSPDarknet53TinyLike, CSPDarknet53Tiny]
        self.necks: list[type[Neck]] = [BasicNeck, PAFPNLike]
        self.heads: list[type[Head]] = [BasicHead, RTMDetSepNormLike]
        self.activations = {
            "gelu": nn.GELU,
            "relu": nn.ReLU,
            "silu": nn.SiLU
        }

    def build(self, config: dict, num_classes: int) -> Detector:
        """Build a detector from the model section of a config.

        Args:
            config: model section with the backbone, neck and head sections, each with a type and optional args.
            num_classes: number of object classes, from the dataset.

        Returns:
            Detector with the backbone, neck and head connected in order.
        """
        backbone = self.build_module(self.backbones, "backbone", config["backbone"])
        neck = self.build_module(self.necks, "neck", config["neck"], backbone.out_channels, backbone.out_strides)
        head = self.build_module(self.heads, "head", config["head"], neck.out_channels, neck.out_strides, num_classes)
        return Detector(backbone, neck, head)

    def build_module(self, registry: list[type], section: str, config: dict, *connecting_args: list[int] | int) -> nn.Module:
        """Build a backbone, neck or head from its config section.

        Args:
            registry: registered classes of the section.
            section: name of the config section, for the error messages.
            config: config section with the type and optional args.
            connecting_args: connecting args from the previous module, in the constructor order.

        Returns:
            Module of the type, built with the connecting args and the converted args.
        """
        # find the class of the type
        name = config["type"]
        classes = {cls.__name__: cls for cls in registry}

        if name not in classes:
            raise ValueError(f"unknown {section} type {name}, expected one of {list(classes)}")

        # convert the args to the constructor arguments
        args = {}

        for key, value in (config.get("args") or {}).items():
            # yaml has no tuple, and the sequence options of the implementations are tuples
            if isinstance(value, list):
                value = tuple(value)

            if key.endswith("activation"):
                if value not in self.activations:
                    raise ValueError(f"unknown {section} {key} {value}, expected one of {list(self.activations)}")

                value = self.activations[value]

            args[key] = value

        return classes[name](*connecting_args, **args)
