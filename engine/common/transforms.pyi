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
