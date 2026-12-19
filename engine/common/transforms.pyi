from collections.abc import Callable
from dataclasses import dataclass
from typing import Self

import numpy as np
from torch import Tensor

from .structures import Targets


# basic
@dataclass
class Batch:
    """BGR images, pixel boxes as (x1, y1, x2, y2, class, ignore) and the output (width, height)."""

    images: list[np.ndarray]
    boxes: list[np.ndarray]
    size: tuple[int, int]


class ToBatch:
    """Convert dataset samples to a batch."""

    image_size: tuple[int, int]

    def __init__(self, image_size: tuple[int, int]) -> None:
        """Initialize the transform.

        Args:
            image_size: (width, height) of the output images, multiples of the model strides.
        """
        ...

    def __call__(self, samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Batch:
        """Convert (BGR image, labels, ignored boxes) samples."""
        ...


class Letterbox:
    """Resize each image keeping the aspect ratio and pad it to the output size."""

    fill: int

    def __init__(self, fill: int = ...) -> None:
        """Initialize the transform.

        Args:
            fill: gray level of the padding. Defaults to 128.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Letterbox every image of the batch."""
        ...


class KeepRatioResize:
    """Resize each image keeping the aspect ratio, with sides rounded to multiples of step and no padding."""

    step: int

    def __init__(self, step: int = ...) -> None:
        """Initialize the transform.

        Args:
            step: output sides are multiples of this. Defaults to 32.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Resize every image of the batch and take the new size as the output size."""
        ...


class Normalize:
    """Stack the batch into a normalized RGB tensor and convert the boxes to targets."""

    mean: Tensor
    std: Tensor

    def __init__(self, mean: tuple[float, float, float], std: tuple[float, float, float]) -> None:
        """Initialize the transform.

        Args:
            mean: mean of each RGB channel, for pixel values in [0, 1].
            std: standard deviation of each RGB channel, for pixel values in [0, 1].
        """
        ...

    def __call__(self, batch: Batch) -> tuple[Tensor, list[Targets]]:
        """Convert the batch to the model input.

        Args:
            batch: batch whose images all have the same size.

        Returns:
            Images of shape (B, 3, H, W), and the targets of each image with the ignored boxes in extras.
        """
        ...


class Compose:
    """Run the transforms in order, each on the output of the previous one."""

    transforms: list[Callable]

    def __init__(self, transforms: list[Callable]) -> None:
        """Initialize the chain.

        Args:
            transforms: transforms from the dataset samples to the model input.
        """
        ...

    def __call__(self, samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[Tensor, list[Targets]]:
        """Convert dataset samples to the model input and the targets."""
        ...

    @classmethod
    def build(
        cls, blocks: list[dict], image_size: tuple[int, int],
        mean: tuple[float, float, float], std: tuple[float, float, float]
    ) -> Self:
        """Create a chain from config blocks, between ToBatch and Normalize, used as the collate function.

        Args:
            blocks: transforms in order, each as {"type": class name, "args": constructor arguments}.
            image_size: (width, height) of the output images, multiples of the model strides.
            mean: mean of each RGB channel, for pixel values in [0, 1].
            std: standard deviation of each RGB channel, for pixel values in [0, 1].

        Returns:
            Chain from dataset samples to the model input and the targets.
        """
        ...


# augmentation
class RandomScale:
    """Scale the output size of each batch randomly."""

    max_scale: float
    step: int

    def __init__(self, max_scale: float = ..., step: int = ...) -> None:
        """Initialize the transform.

        Args:
            max_scale: maximum scale, also used inverted as the minimum. Defaults to 1.4.
            step: output sides are multiples of this. Defaults to 32.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Pick the output size of the batch."""
        ...


class RandomCrop:
    """Crop each image randomly and resize it to the output size."""

    jitter: float

    def __init__(self, jitter: float = ...) -> None:
        """Initialize the transform.

        Args:
            jitter: maximum crop or padding of each side, as a ratio of the image side. Defaults to 0.3.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Crop and resize every image of the batch."""
        ...


class RandomFlip:
    """Flip each image horizontally with a probability."""

    probability: float

    def __init__(self, probability: float = ...) -> None:
        """Initialize the transform.

        Args:
            probability: probability to flip each image. Defaults to 0.5.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Flip the images of the batch randomly."""
        ...


class RandomHSV:
    """Shift the hue and scale the saturation and the value of each image randomly."""

    hue: float
    saturation: float
    exposure: float

    def __init__(self, hue: float = ..., saturation: float = ..., exposure: float = ...) -> None:
        """Initialize the transform.

        Args:
            hue: maximum hue shift, as a ratio of the hue circle. Defaults to 0.1.
            saturation: maximum saturation scale, also used inverted as the minimum. Defaults to 1.5.
            exposure: maximum value scale, also used inverted as the minimum. Defaults to 1.5.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Change the colors of every image of the batch."""
        ...


class Mosaic:
    """Replace the batch by YOLOv4-style mosaics of 4 images, with a probability."""

    probability: float

    def __init__(self, probability: float = ...) -> None:
        """Initialize the transform.

        Args:
            probability: probability to apply the mosaic to each batch. Defaults to 0.5.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Make a mosaic for each image of the batch."""
        ...


class RandomPhotometricDistort:
    """Change the brightness, contrast, saturation, hue and channel order of each image randomly, as torchvision v2 does."""

    brightness: float
    contrast: float
    saturation: float
    hue: float
    probability: float

    def __init__(self, brightness: float = ..., contrast: float = ..., saturation: float = ..., hue: float = ..., probability: float = ...) -> None:
        """Initialize the transform.

        Args:
            brightness: maximum change of the brightness factor from 1. Defaults to 0.125.
            contrast: maximum change of the contrast factor from 1. Defaults to 0.5.
            saturation: maximum change of the saturation factor from 1. Defaults to 0.5.
            hue: maximum hue shift, as a ratio of the hue circle. Defaults to 0.05.
            probability: probability of each change. Defaults to 0.5.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Change the colors of every image of the batch, with the contrast before or after the saturation and the hue."""
        ...


class RandomZoomOut:
    """Place each image on a larger canvas at a random position with a probability, as torchvision v2 does."""

    max_scale: float
    fill: int
    probability: float

    def __init__(self, max_scale: float = ..., fill: int = ..., probability: float = ...) -> None:
        """Initialize the transform.

        Args:
            max_scale: maximum canvas side as a ratio of the image side, the minimum being 1. Defaults to 4.0.
            fill: gray level of the canvas. Defaults to 0.
            probability: probability to zoom out each image. Defaults to 0.5.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Zoom out the images of the batch randomly."""
        ...


class RandomIoUCrop:
    """Crop each image to a region overlapping its boxes enough with a probability, as the SSD crop of torchvision v2 does."""

    min_scale: float
    max_aspect_ratio: float
    trials: int
    probability: float

    def __init__(self, min_scale: float = ..., max_aspect_ratio: float = ..., trials: int = ..., probability: float = ...) -> None:
        """Initialize the transform.

        Args:
            min_scale: minimum crop side as a ratio of the image side, the maximum being 1. Defaults to 0.3.
            max_aspect_ratio: maximum ratio of the crop width to its height, also used inverted as the minimum. Defaults to 2.0.
            trials: number of crops tried for each minimum IoU. Defaults to 40.
            probability: probability to crop each image. Defaults to 0.8.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Crop the images of the batch randomly, dropping the boxes whose centers fall outside the crop."""
        ...


class DEIMMosaicLike:
    """Replace each image by a DEIM-style mosaic of 4 images, with the 3 others from the batch and tiles of half the output size."""

    max_rotation: float
    max_translation: float
    min_scale: float
    max_scale: float
    fill: int

    def __init__(self, max_rotation: float = ..., max_translation: float = ..., min_scale: float = ..., max_scale: float = ..., fill: int = ...) -> None:
        """Initialize the transform.

        Args:
            max_rotation: maximum rotation of the mosaic in degrees. Defaults to 10.0.
            max_translation: maximum shift of the mosaic, as a ratio of its side. Defaults to 0.1.
            min_scale: minimum scale of the mosaic. Defaults to 0.5.
            max_scale: maximum scale of the mosaic. Defaults to 1.5.
            fill: gray level of the empty areas. Defaults to 0.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Make a mosaic for each image of the batch, of a size that a later resize brings to the output size."""
        ...


class MixUp:
    """Blend each image with the previous one of the batch and keep the boxes of both, with a probability."""

    probability: float
    min_ratio: float
    max_ratio: float

    def __init__(self, probability: float = ..., min_ratio: float = ..., max_ratio: float = ...) -> None:
        """Initialize the transform.

        Args:
            probability: probability to blend each batch. Defaults to 0.5.
            min_ratio: minimum weight of each image itself. Defaults to 0.45.
            max_ratio: maximum weight of each image itself. Defaults to 0.55.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Blend the images of the batch with one weight, the first image with the last one."""
        ...


class OneOf:
    """Apply one of several transform chains to each image, picked at random with the same probability."""

    choices: list[list[dict]]

    def __init__(self, choices: list[list[dict]]) -> None:
        """Initialize the transform.

        Args:
            choices: transform chains, each as config blocks in the form of Compose.build.
        """
        ...

    def __call__(self, batch: Batch) -> Batch:
        """Give each image of the batch the output of its chain."""
        ...
