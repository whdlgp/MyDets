from collections.abc import Callable
from dataclasses import dataclass
from typing import Self
import math
import random

import cv2
import numpy as np
import torch
from torch import Tensor
from torchvision.ops import box_convert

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

    def __init__(self, image_size: tuple[int, int]) -> None:
        """Initialize the transform.

        Args:
            image_size: (width, height) of the output images, multiples of the model strides.
        """
        self.image_size = image_size

    def __call__(self, samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Batch:
        """Convert (BGR image, labels, ignored boxes) samples."""
        images, boxes = [], []

        for image, labels, ignores in samples:
            height, width = image.shape[:2]
            rows = np.concatenate([np.pad(labels, ((0, 0), (0, 1))), np.pad(ignores, ((0, 0), (0, 1)), constant_values=1)])
            cx = rows[:, 1] * width
            cy = rows[:, 2] * height
            w = rows[:, 3] * width
            h = rows[:, 4] * height
            images.append(image)
            boxes.append(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, rows[:, 0], rows[:, 5]], axis=1).astype(np.float32))

        return Batch(images, boxes, self.image_size)


class Letterbox:
    """Resize each image keeping the aspect ratio and pad it to the output size."""

    def __init__(self, fill: int = 128) -> None:
        """Initialize the transform.

        Args:
            fill: gray level of the padding. Defaults to 128.
        """
        self.fill = fill

    def __call__(self, batch: Batch) -> Batch:
        """Letterbox every image of the batch."""
        width, height = batch.size

        for i, (image, boxes) in enumerate(zip(batch.images, batch.boxes)):
            image_height, image_width = image.shape[:2]

            if width * image_height < height * image_width:
                new_width, new_height = width, image_height * width // image_width
            else:
                new_width, new_height = image_width * height // image_height, height

            left, top = (width - new_width) // 2, (height - new_height) // 2
            boxed = np.full((height, width, 3), self.fill, np.uint8)
            boxed[top:top + new_height, left:left + new_width] = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            batch.images[i] = boxed

            moved = boxes.copy()
            moved[:, :4] = boxes[:, :4] * ([new_width / image_width, new_height / image_height] * 2) + [left, top, left, top]
            batch.boxes[i] = moved

        return batch


class KeepRatioResize:
    """Resize each image keeping the aspect ratio, with sides rounded to multiples of step and no padding."""

    def __init__(self, step: int = 32) -> None:
        """Initialize the transform.

        Args:
            step: output sides are multiples of this. Defaults to 32.
        """
        self.step = step

    def __call__(self, batch: Batch) -> Batch:
        """Resize every image of the batch and take the new size as the output size."""
        width, height = batch.size

        for i, (image, boxes) in enumerate(zip(batch.images, batch.boxes)):
            image_height, image_width = image.shape[:2]
            scale = min(width / image_width, height / image_height)

            # round half up, at least one step
            new_width, new_height = [max(math.floor(scale * side / self.step + 0.5) * self.step, self.step) for side in (image_width, image_height)]
            batch.images[i] = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

            moved = boxes.copy()
            moved[:, :4] = boxes[:, :4] * ([new_width / image_width, new_height / image_height] * 2)
            batch.boxes[i] = moved

        sizes = {image.shape[1::-1] for image in batch.images}

        if len(sizes) > 1:
            raise ValueError("KeepRatioResize gives each image its own size, use batches of one image")

        batch.size = sizes.pop()
        return batch


class Normalize:
    """Stack the batch into a normalized RGB tensor and convert the boxes to targets."""

    def __init__(self, mean: tuple[float, float, float], std: tuple[float, float, float]) -> None:
        """Initialize the transform.

        Args:
            mean: mean of each RGB channel, for pixel values in [0, 1].
            std: standard deviation of each RGB channel, for pixel values in [0, 1].
        """
        self.mean = torch.tensor(mean).reshape(1, 3, 1, 1)
        self.std = torch.tensor(std).reshape(1, 3, 1, 1)

        # normalized value of each pixel value, for each RGB channel
        values = torch.arange(256).reshape(-1, 1) / 255
        self.table = ((values - self.mean.flatten()) / self.std.flatten()).unsqueeze(0).numpy()

    def __call__(self, batch: Batch) -> tuple[Tensor, list[Targets]]:
        """Convert the batch to the model input.

        Args:
            batch: batch whose images all have the same size.

        Returns:
            Images of shape (B, 3, H, W), and the targets of each image with the ignored boxes in extras.
        """
        check_sizes(batch, "Normalize")

        # bgr to rgb, normalized by the table
        width, height = batch.size
        images = np.empty((len(batch.images), height, width, 3), np.float32)

        for image, output in zip(batch.images, images):
            cv2.LUT(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), self.table, output)

        images = torch.from_numpy(images).permute(0, 3, 1, 2)
        scale = torch.tensor([width, height, width, height])
        targets = []

        for boxes in batch.boxes:
            boxes = torch.from_numpy(boxes)
            normalized = box_convert(boxes[:, :4], "xyxy", "cxcywh") / scale
            labels = boxes[:, 4].long()
            ignore = boxes[:, 5] > 0
            targets.append(Targets(normalized[~ignore], labels[~ignore], {"ignore_boxes": normalized[ignore], "ignore_labels": labels[ignore]}))

        return images, targets


class Compose:
    """Run the transforms in order, each on the output of the previous one."""

    def __init__(self, transforms: list[Callable]) -> None:
        """Initialize the chain.

        Args:
            transforms: transforms from the dataset samples to the model input.
        """
        self.transforms = transforms

    def __call__(self, samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[Tensor, list[Targets]]:
        """Convert dataset samples to the model input and the targets."""
        output = samples

        for transform in self.transforms:
            output = transform(output)

        return output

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
        transforms = build_transforms(blocks)
        return cls([ToBatch(image_size), *transforms, Normalize(mean, std)])



# augmentation
class RandomScale:
    """Scale the output size of each batch randomly."""

    def __init__(self, max_scale: float = 1.4, step: int = 32) -> None:
        """Initialize the transform.

        Args:
            max_scale: maximum scale, also used inverted as the minimum. Defaults to 1.4.
            step: output sides are multiples of this. Defaults to 32.
        """
        self.max_scale = max_scale
        self.step = step

    def __call__(self, batch: Batch) -> Batch:
        """Pick the output size of the batch."""
        scale = random.uniform(1, self.max_scale)

        if random.random() < 0.5:
            scale = 1 / scale

        # round half up, at least one step
        batch.size = tuple(max(math.floor(scale * side / self.step + 0.5) * self.step, self.step) for side in batch.size)
        return batch


class RandomCrop:
    """Crop each image randomly and resize it to the output size."""

    def __init__(self, jitter: float = 0.3) -> None:
        """Initialize the transform.

        Args:
            jitter: maximum crop or padding of each side, as a ratio of the image side. Defaults to 0.3.
        """
        self.jitter = jitter

    def __call__(self, batch: Batch) -> Batch:
        """Crop and resize every image of the batch."""
        width, height = batch.size

        for i, (image, boxes) in enumerate(zip(batch.images, batch.boxes)):
            image_height, image_width = image.shape[:2]
            max_x, max_y = int(image_width * self.jitter), int(image_height * self.jitter)
            left, right = random.randint(-max_x, max_x), random.randint(-max_x, max_x)
            top, bottom = random.randint(-max_y, max_y), random.randint(-max_y, max_y)
            crop_width, crop_height = image_width - left - right, image_height - top - bottom

            # an empty crop keeps the whole image
            if crop_width <= 0 or crop_height <= 0 or left >= image_width or top >= image_height:
                left = 0
                right = 0
                top = 0
                bottom = 0
                crop_width, crop_height = image_width, image_height

            # negative sides pad with the mean color
            mean = [round(value) for value in cv2.mean(image)[:3]]
            padded = cv2.copyMakeBorder(
                image, max(-top, 0), max(-bottom, 0), max(-left, 0), max(-right, 0),
                cv2.BORDER_CONSTANT, value=mean
            )
            cropped = padded[max(top, 0):max(top, 0) + crop_height, max(left, 0):max(left, 0) + crop_width]
            batch.images[i] = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)

            moved = boxes.copy()
            moved[:, :4] = (boxes[:, :4] - [left, top, left, top]) * ([width / crop_width, height / crop_height] * 2)
            batch.boxes[i] = clip_boxes(moved, (0, 0, width, height))

        return batch


class RandomFlip:
    """Flip each image horizontally with a probability."""

    def __init__(self, probability: float = 0.5) -> None:
        """Initialize the transform.

        Args:
            probability: probability to flip each image. Defaults to 0.5.
        """
        self.probability = probability

    def __call__(self, batch: Batch) -> Batch:
        """Flip the images of the batch randomly."""
        for i, (image, boxes) in enumerate(zip(batch.images, batch.boxes)):
            if random.random() >= self.probability:
                continue

            width = image.shape[1]
            flipped = boxes.copy()
            flipped[:, 0], flipped[:, 2] = width - boxes[:, 2], width - boxes[:, 0]
            batch.images[i] = cv2.flip(image, 1)
            batch.boxes[i] = flipped

        return batch


class RandomHSV:
    """Shift the hue and scale the saturation and the value of each image randomly."""

    def __init__(self, hue: float = 0.1, saturation: float = 1.5, exposure: float = 1.5) -> None:
        """Initialize the transform.

        Args:
            hue: maximum hue shift, as a ratio of the hue circle. Defaults to 0.1.
            saturation: maximum saturation scale, also used inverted as the minimum. Defaults to 1.5.
            exposure: maximum value scale, also used inverted as the minimum. Defaults to 1.5.
        """
        self.hue = hue
        self.saturation = saturation
        self.exposure = exposure

    def __call__(self, batch: Batch) -> Batch:
        """Change the colors of every image of the batch."""
        values = np.arange(256)

        for i, image in enumerate(batch.images):
            hue_shift = random.uniform(-self.hue, self.hue)
            scales = [random.uniform(1, maximum) for maximum in (self.saturation, self.exposure)]
            saturation, exposure = [scale if random.random() < 0.5 else 1 / scale for scale in scales]

            # the 8-bit hue is a circle of 180
            lut = np.stack([np.round(values + 179 * hue_shift) % 180, np.round(values * saturation).clip(0, 255), np.round(values * exposure).clip(0, 255)], axis=1)
            hsv = cv2.LUT(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), lut.astype(np.uint8).reshape(256, 1, 3))
            batch.images[i] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        return batch


class Mosaic:
    """Replace the batch by YOLOv4-style mosaics of 4 images, with a probability."""

    def __init__(self, probability: float = 0.5) -> None:
        """Initialize the transform.

        Args:
            probability: probability to apply the mosaic to each batch. Defaults to 0.5.
        """
        self.probability = probability

    def __call__(self, batch: Batch) -> Batch:
        """Make a mosaic for each image of the batch."""
        if random.random() >= self.probability:
            return batch

        check_sizes(batch, "Mosaic")
        width, height = batch.size
        count = len(batch.images)
        images, boxes = [], []

        for _ in range(count):
            sources = random.sample(range(count), 4) if count >= 4 else random.choices(range(count), k=4)
            cut_x = random.randint(int(width * 0.2), int(width * 0.8))
            cut_y = random.randint(int(height * 0.2), int(height * 0.8))
            mosaic = np.empty((height, width, 3), np.uint8)
            pieces = []

            # each quarter takes the opposite corner of its source
            quarters = [(0, 0, cut_x, cut_y), (cut_x, 0, width, cut_y), (0, cut_y, cut_x, height), (cut_x, cut_y, width, height)]

            for (left, top, right, bottom), index in zip(quarters, sources):
                shift_x = cut_x - width if left == 0 else cut_x
                shift_y = cut_y - height if top == 0 else cut_y
                mosaic[top:bottom, left:right] = batch.images[index][top - shift_y:bottom - shift_y, left - shift_x:right - shift_x]
                moved = batch.boxes[index].copy()
                moved[:, :4] += [shift_x, shift_y, shift_x, shift_y]
                pieces.append(clip_boxes(moved, (left, top, right, bottom)))

            images.append(mosaic)
            boxes.append(np.concatenate(pieces))

        return Batch(images, boxes, batch.size)


class RandomPhotometricDistort:
    """Change the brightness, contrast, saturation, hue and channel order of each image randomly, as torchvision v2 does."""

    def __init__(self, brightness: float = 0.125, contrast: float = 0.5, saturation: float = 0.5, hue: float = 0.05, probability: float = 0.5) -> None:
        """Initialize the transform.

        Args:
            brightness: maximum change of the brightness factor from 1. Defaults to 0.125.
            contrast: maximum change of the contrast factor from 1. Defaults to 0.5.
            saturation: maximum change of the saturation factor from 1. Defaults to 0.5.
            hue: maximum hue shift, as a ratio of the hue circle. Defaults to 0.05.
            probability: probability of each change. Defaults to 0.5.
        """
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.probability = probability

    def __call__(self, batch: Batch) -> Batch:
        """Change the colors of every image of the batch, with the contrast before or after the saturation and the hue."""
        values = np.arange(256)

        for i, image in enumerate(batch.images):
            limits = [self.brightness, self.contrast, self.saturation]
            brightness, contrast, saturation = [random.uniform(1 - limit, 1 + limit) if random.random() < self.probability else None for limit in limits]
            hue_shift = random.uniform(-self.hue, self.hue) if random.random() < self.probability else None
            steps = ["contrast", "saturation", "hue"] if random.random() < 0.5 else ["saturation", "hue", "contrast"]
            order = random.sample(range(3), 3) if random.random() < self.probability else None
            output = image

            if brightness is not None:
                output = cv2.LUT(output, np.clip(values * brightness, 0, 255).astype(np.uint8))

            for step in steps:
                if step == "contrast" and contrast is not None:
                    # blend with the mean gray level of the image
                    blue, green, red = cv2.mean(output)[:3]
                    mean = 0.2989 * red + 0.587 * green + 0.114 * blue
                    output = cv2.LUT(output, np.clip(values * contrast + mean * (1 - contrast), 0, 255).astype(np.uint8))
                elif step == "saturation" and saturation is not None:
                    gray = cv2.cvtColor(cv2.cvtColor(output, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                    output = cv2.addWeighted(output, saturation, gray, 1 - saturation, 0)
                elif step == "hue" and hue_shift is not None:
                    # the 8-bit hue is a circle of 180
                    lut = np.stack([np.round(values + 180 * hue_shift) % 180, values, values], axis=1)
                    hsv = cv2.LUT(cv2.cvtColor(output, cv2.COLOR_BGR2HSV), lut.astype(np.uint8).reshape(256, 1, 3))
                    output = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

            if order is not None:
                channels = cv2.split(output)
                output = cv2.merge([channels[k] for k in order])

            batch.images[i] = output

        return batch


class RandomZoomOut:
    """Shrink each image into a canvas of its size, with a probability."""

    def __init__(self, max_scale: float = 4.0, fill: int = 0, probability: float = 0.5) -> None:
        """Initialize the transform.

        Args:
            max_scale: maximum shrink of the image sides, the minimum being 1. Defaults to 4.0.
            fill: gray level of the canvas. Defaults to 0.
            probability: probability to zoom out each image. Defaults to 0.5.
        """
        self.max_scale = max_scale
        self.fill = fill
        self.probability = probability

    def __call__(self, batch: Batch) -> Batch:
        """Zoom out the images of the batch randomly."""
        for i, (image, boxes) in enumerate(zip(batch.images, batch.boxes)):
            if random.random() >= self.probability:
                continue

            height, width = image.shape[:2]
            scale = random.uniform(1, self.max_scale)
            shrunk_width, shrunk_height = max(round(width / scale), 1), max(round(height / scale), 1)
            left = int((width - shrunk_width) * random.random())
            top = int((height - shrunk_height) * random.random())

            # the canvas keeps the image size, so the memory does not grow with the scale
            shrunk = cv2.resize(image, (shrunk_width, shrunk_height), interpolation=cv2.INTER_AREA)
            batch.images[i] = cv2.copyMakeBorder(
                shrunk, top, height - shrunk_height - top, left, width - shrunk_width - left,
                cv2.BORDER_CONSTANT, value=[self.fill] * 3
            )
            moved = boxes.copy()
            moved[:, :4] = boxes[:, :4] * ([shrunk_width / width, shrunk_height / height] * 2) + [left, top, left, top]
            batch.boxes[i] = moved

        return batch


class RandomIoUCrop:
    """Crop each image to a region overlapping its boxes enough with a probability, as the SSD crop of torchvision v2 does."""

    def __init__(self, min_scale: float = 0.3, max_aspect_ratio: float = 2.0, trials: int = 40, probability: float = 0.8) -> None:
        """Initialize the transform.

        Args:
            min_scale: minimum crop side as a ratio of the image side, the maximum being 1. Defaults to 0.3.
            max_aspect_ratio: maximum ratio of the crop width to its height, also used inverted as the minimum. Defaults to 2.0.
            trials: number of crops tried for each minimum IoU. Defaults to 40.
            probability: probability to crop each image. Defaults to 0.8.
        """
        self.min_scale = min_scale
        self.max_aspect_ratio = max_aspect_ratio
        self.trials = trials
        self.probability = probability

    def __call__(self, batch: Batch) -> Batch:
        """Crop the images of the batch randomly, dropping the boxes whose centers fall outside the crop."""
        for i, (image, boxes) in enumerate(zip(batch.images, batch.boxes)):
            if random.random() >= self.probability:
                continue

            height, width = image.shape[:2]
            centers = (boxes[:, :2] + boxes[:, 2:4]) / 2
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            ignored = boxes[:, 5] > 0
            region = None

            # a crop needs a box, not an ignored one, centered in it with enough IoU, and a minimum IoU of 1 keeps the image, which ends the search
            while region is None:
                min_iou = random.choice([0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])

                if min_iou >= 1:
                    break

                for _ in range(self.trials):
                    crop_width = int(width * random.uniform(self.min_scale, 1))
                    crop_height = int(height * random.uniform(self.min_scale, 1))

                    if crop_width == 0 or crop_height == 0 or not 1 / self.max_aspect_ratio <= crop_width / crop_height <= self.max_aspect_ratio:
                        continue

                    left = int((width - crop_width) * random.random())
                    top = int((height - crop_height) * random.random())
                    right, bottom = left + crop_width, top + crop_height
                    inside = (left < centers[:, 0]) & (centers[:, 0] < right) & (top < centers[:, 1]) & (centers[:, 1] < bottom)
                    candidates = inside & ~ignored

                    if not candidates.any():
                        continue

                    overlap_width = (np.minimum(boxes[candidates, 2], right) - np.maximum(boxes[candidates, 0], left)).clip(0)
                    overlap_height = (np.minimum(boxes[candidates, 3], bottom) - np.maximum(boxes[candidates, 1], top)).clip(0)
                    overlaps = overlap_width * overlap_height
                    ious = overlaps / (areas[candidates] + crop_width * crop_height - overlaps)

                    if ious.max() >= min_iou:
                        region = (left, top, right, bottom)
                        break

            if region is None:
                continue

            left, top, right, bottom = region
            batch.images[i] = image[top:bottom, left:right].copy()
            moved = boxes[inside].copy()
            moved[:, :4] -= [left, top, left, top]
            batch.boxes[i] = clip_boxes(moved, (0, 0, right - left, bottom - top))

        return batch


class DEIMMosaicLike:
    """Replace each image by a DEIM-style mosaic of 4 images, with the 3 others from the batch and tiles of half the output size."""

    def __init__(self, max_rotation: float = 10.0, max_translation: float = 0.1, min_scale: float = 0.5, max_scale: float = 1.5, fill: int = 0) -> None:
        """Initialize the transform.

        Args:
            max_rotation: maximum rotation of the mosaic in degrees. Defaults to 10.0.
            max_translation: maximum shift of the mosaic, as a ratio of its side. Defaults to 0.1.
            min_scale: minimum scale of the mosaic. Defaults to 0.5.
            max_scale: maximum scale of the mosaic. Defaults to 1.5.
            fill: gray level of the empty areas. Defaults to 0.
        """
        self.max_rotation = max_rotation
        self.max_translation = max_translation
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.fill = fill

    def __call__(self, batch: Batch) -> Batch:
        """Make a mosaic for each image of the batch, of a size that a later resize brings to the output size."""
        tile = min(batch.size) // 2
        count = len(batch.images)
        images, boxes = [], []

        for i in range(count):
            sources = [i] + random.choices(range(count), k=3)
            tiles, pieces = [], []

            # the shorter side of each image becomes the tile size
            for index in sources:
                image = batch.images[index]
                image_height, image_width = image.shape[:2]

                if image_width <= image_height:
                    new_width, new_height = tile, int(tile * image_height / image_width)
                else:
                    new_width, new_height = int(tile * image_width / image_height), tile

                tiles.append(cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR))
                scaled = batch.boxes[index].copy()
                scaled[:, :4] *= [new_width / image_width, new_height / image_height] * 2
                pieces.append(scaled)

            # a 2x2 grid of cells as large as the largest tile, each tile at the top left of its cell
            cell_width = max(t.shape[1] for t in tiles)
            cell_height = max(t.shape[0] for t in tiles)
            mosaic = np.full((2 * cell_height, 2 * cell_width, 3), self.fill, np.uint8)
            offsets = [(0, 0), (cell_width, 0), (0, cell_height), (cell_width, cell_height)]

            for (left, top), image, piece in zip(offsets, tiles, pieces):
                mosaic[top:top + image.shape[0], left:left + image.shape[1]] = image
                piece[:, :4] += [left, top, left, top]

            # rotation, scale and shift around the center, with the random draws of torchvision v2 RandomAffine
            mosaic_height, mosaic_width = mosaic.shape[:2]
            angle = math.radians(random.uniform(-self.max_rotation, self.max_rotation))
            shift_x = round(random.uniform(-1, 1) * self.max_translation * mosaic_width)
            shift_y = round(random.uniform(-1, 1) * self.max_translation * mosaic_height)
            scale = random.uniform(self.min_scale, self.max_scale)
            cos, sin = scale * math.cos(angle), scale * math.sin(angle)
            center_x, center_y = mosaic_width / 2, mosaic_height / 2
            matrix = np.array([
                [cos, -sin, center_x + shift_x - cos * center_x + sin * center_y],
                [sin,  cos, center_y + shift_y - sin * center_x - cos * center_y]
            ])

            # the boxes take pixel edges as coordinates, cv2 takes pixel centers
            pixel_matrix = matrix.copy()
            pixel_matrix[:, 2] += matrix[:, :2] @ [0.5, 0.5] - 0.5
            images.append(cv2.warpAffine(mosaic, pixel_matrix, (mosaic_width, mosaic_height), flags=cv2.INTER_NEAREST, borderValue=[self.fill] * 3))

            # the box around the 4 moved corners of each box
            joined = np.concatenate(pieces)
            corners = joined[:, [[0, 1], [2, 1], [2, 3], [0, 3]]] @ matrix[:, :2].T + matrix[:, 2]
            moved = joined.copy()
            moved[:, :2] = corners.min(axis=1)
            moved[:, 2:4] = corners.max(axis=1)
            boxes.append(clip_boxes(moved, (0, 0, mosaic_width, mosaic_height)))

        return Batch(images, boxes, batch.size)


class MixUp:
    """Blend each image with the previous one of the batch and keep the boxes of both, with a probability."""

    def __init__(self, probability: float = 0.5, min_ratio: float = 0.45, max_ratio: float = 0.55) -> None:
        """Initialize the transform.

        Args:
            probability: probability to blend each batch. Defaults to 0.5.
            min_ratio: minimum weight of each image itself. Defaults to 0.45.
            max_ratio: maximum weight of each image itself. Defaults to 0.55.
        """
        self.probability = probability
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio

    def __call__(self, batch: Batch) -> Batch:
        """Blend the images of the batch with one weight, the first image with the last one."""
        check_sizes(batch, "MixUp")

        # a single image would blend with itself
        if len(batch.images) < 2 or random.random() >= self.probability:
            return batch

        ratio = random.uniform(self.min_ratio, self.max_ratio)
        images = [cv2.addWeighted(image, ratio, batch.images[i - 1], 1 - ratio, 0) for i, image in enumerate(batch.images)]
        boxes = [np.concatenate([own, batch.boxes[i - 1]]) for i, own in enumerate(batch.boxes)]
        return Batch(images, boxes, batch.size)


class OneOf:
    """Apply one of several transform chains to each image, picked at random with the same probability."""

    def __init__(self, choices: list[list[dict]]) -> None:
        """Initialize the transform.

        Args:
            choices: transform chains, each as config blocks in the form of Compose.build.
        """
        self.choices = choices
        self.chains = [build_transforms(blocks) for blocks in choices]

    def __call__(self, batch: Batch) -> Batch:
        """Give each image of the batch the output of its chain."""
        picks = [random.randrange(len(self.chains)) for _ in batch.images]
        images = list(batch.images)
        boxes = list(batch.boxes)

        # each chain runs on the whole batch, so that batch transforms such as DEIMMosaicLike take images from all of it
        for choice, chain in enumerate(self.chains):
            if choice not in picks:
                continue

            output = Batch(list(batch.images), list(batch.boxes), batch.size)

            for transform in chain:
                output = transform(output)

            if output.size != batch.size:
                raise ValueError(f"OneOf needs chains that keep the output size {batch.size}, got {output.size}")

            for i, pick in enumerate(picks):
                if pick == choice:
                    images[i] = output.images[i]
                    boxes[i] = output.boxes[i]

        return Batch(images, boxes, batch.size)


# helpers
def build_transforms(blocks: list[dict]) -> list[Callable]:
    """Create the transforms of config blocks.

    Args:
        blocks: transforms in order, each as {"type": class name, "args": constructor arguments}.

    Returns:
        Transforms in order.
    """
    classes = {cls.__name__: cls for cls in TRANSFORMS}
    transforms = []

    for block in blocks:
        if block["type"] not in classes:
            raise ValueError(f"unknown transform {block['type']}, expected one of {sorted(classes)}")

        transform_class = classes[block["type"]]
        transforms.append(transform_class(**(block.get("args") or {})))

    return transforms


def clip_boxes(boxes: np.ndarray, region: tuple[int, int, int, int]) -> np.ndarray:
    """Clip the boxes to a region and drop those under one pixel.

    Args:
        boxes: boxes of shape (N, 6) as (x1, y1, x2, y2, class, ignore) in pixels.
        region: (left, top, right, bottom) in pixels.

    Returns:
        Clipped boxes that remain.
    """
    left, top, right, bottom = region
    boxes = boxes.copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(left, right)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(top, bottom)
    keep = (boxes[:, 2] - boxes[:, 0] >= 1) & (boxes[:, 3] - boxes[:, 1] >= 1)
    return boxes[keep]


def check_sizes(batch: Batch, name: str) -> None:
    """Raise an error unless every image of the batch has the output size.

    Args:
        batch: batch to check.
        name: transform that needs the sizes, for the message.
    """
    sizes = {image.shape[1::-1] for image in batch.images}

    if sizes != {tuple(batch.size)}:
        raise ValueError(f"{name} needs images of the output size {tuple(batch.size)}, got {sorted(sizes)}, check the order of the transforms")


TRANSFORMS = [
    DEIMMosaicLike,
    KeepRatioResize,
    Letterbox,
    MixUp,
    Mosaic,
    OneOf,
    RandomCrop,
    RandomFlip,
    RandomHSV,
    RandomIoUCrop,
    RandomPhotometricDistort,
    RandomScale,
    RandomZoomOut
]
