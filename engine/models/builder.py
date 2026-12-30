from collections.abc import Callable
from functools import partial

from torch import nn

from .base import Backbone, Detector, Head, Neck
from .backbone.basic import BasicBackbone
from .backbone.convnextlike import ConvNeXtLike
from .backbone.cspdarknet53tiny import CSPDarknet53Tiny
from .backbone.cspdarknet53tinylike import CSPDarknet53TinyLike
from .backbone.cspnextlike import CSPNeXtLike
from .neck.basic import BasicNeck
from .neck.cspnextpafpn import CSPNeXtPAFPN
from .neck.hybridencoder import HybridEncoder
from .neck.mytinyneck import MyTinyNeck
from .neck.pafpnlike import PAFPNLike
from .head.basic import BasicHead
from .head.dfinedecoderlike import DFINEDecoderLike
from .head.mytinyhead import MyTinyHead
from .head.rtmdetsepnormlike import RTMDetSepNormLike


class Builder:
    """Builds a detector from the model section of a config."""

    def __init__(self) -> None:
        """Initialize the builder with the implemented classes and the activations."""
        # implementations and activations, listed by class
        self.backbones: list[type[Backbone]] = [BasicBackbone, CSPDarknet53TinyLike, CSPDarknet53Tiny, CSPNeXtLike, ConvNeXtLike]
        self.necks: list[type[Neck]] = [BasicNeck, PAFPNLike, CSPNeXtPAFPN, HybridEncoder, MyTinyNeck]
        self.heads: list[type[Head]] = [BasicHead, RTMDetSepNormLike, DFINEDecoderLike, MyTinyHead]
        self.activations: list[type[nn.Module]] = [nn.GELU, nn.LeakyReLU, nn.ReLU, nn.SiLU]

    def build(self, config: dict, num_classes: int) -> Detector:
        """Build a detector from the model section of a config.

        Args:
            config: model section with the backbone, neck and head blocks, each with a type and optional args.
            num_classes: number of object classes, from the dataset.

        Returns:
            Detector with the backbone, neck and head connected in order.
        """
        backbone = self.bind(self.backbones, config["backbone"])()
        neck = self.bind(self.necks, config["neck"])(backbone.out_channels, backbone.out_strides)
        head = self.bind(self.heads, config["head"])(neck.out_channels, neck.out_strides, num_classes)
        return Detector(backbone, neck, head)

    def bind(self, registry: list[type], block: dict) -> Callable[..., nn.Module]:
        """Find the class of a config block and bind its args, without creating the module.

        Args:
            registry: classes that the type of the block may name.
            block: config block with the type and optional args.

        Returns:
            Class of the type with the args bound, called with the connecting args if it has any.
        """
        classes = {cls.__name__: cls for cls in registry}

        if block["type"] not in classes:
            raise ValueError(f"unknown type {block['type']}, expected one of {list(classes)}")

        args = {}

        for key, value in (block.get("args") or {}).items():
            # yaml has no tuple, and the sequence options of the implementations are tuples
            if isinstance(value, list):
                value = tuple(value)

            # an activation is a block of its own, created again by each layer
            if key.endswith("activation"):
                value = self.bind(self.activations, value)

            args[key] = value

        return partial(classes[block["type"]], **args)
