from copy import deepcopy
from pathlib import Path
import random
import tempfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from engine.common.dataset import DetectionDataset
from engine.common.transforms import Batch, Compose, DEIMMosaicLike, KeepRatioResize, Letterbox, MixUp, Mosaic, Normalize, OneOf, RandomCrop, RandomFlip, RandomHSV, RandomIoUCrop, RandomPhotometricDistort, RandomScale, RandomZoomOut, ToBatch
from tests.engine.fake_dataset import make_dataset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def draw(image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Return an RGB copy of a BGR image with its pixel boxes drawn, blue for the ignored ones."""
    canvas = image.copy()

    for x1, y1, x2, y2, label, ignore in boxes:
        color = (255, 0, 0) if ignore else (0, 0, 255)
        cv2.rectangle(canvas, (round(x1), round(y1)), (round(x2), round(y2)), color, 2)
        cv2.putText(canvas, str(int(label)), (round(x1) + 3, round(y1) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return canvas[:, :, ::-1]


def inside(batch: Batch) -> bool:
    """Return whether every box of the batch lies in its image."""
    return all((b[:, [0, 2]] >= 0).all() and (b[:, [1, 3]] >= 0).all() and (b[:, 0] <= im.shape[1]).all() and (b[:, 1] <= im.shape[0]).all() and (b[:, 2] <= im.shape[1] + 1e-3).all() and (b[:, 3] <= im.shape[0] + 1e-3).all() for im, b in zip(batch.images, batch.boxes))


def main():
    """Show what each transform does to the same four images and their boxes, and check the boxes follow the images.

    Usage: uv run python -m tests.engine.common.transforms
    """
    random.seed(0)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "fake"
        make_dataset(root)

        # one ignored box on the first image, which the transforms must carry along
        (root / "train" / "ignores").mkdir()
        (root / "train" / "ignores" / "0000.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        dataset = DetectionDataset(root / "train")
        samples = [dataset[i] for i in range(4)]

    # ToBatch turns the normalized boxes into pixel boxes (x1, y1, x2, y2, class, ignore)
    base = ToBatch((320, 320))(samples)
    labels = samples[0][1]
    print(f"ToBatch: {len(base.images)} images {base.images[0].shape}, output size {base.size}")
    print(f"image 0 labels (class, cx, cy, w, h)\n{labels.round(3)}")
    print(f"image 0 boxes (x1, y1, x2, y2, class, ignore)\n{base.boxes[0].round(1)}")
    assert np.allclose((base.boxes[0][:3, 0] + base.boxes[0][:3, 2]) / 2, labels[:, 1] * 320, atol=1e-3) and base.boxes[0][-1, 5] == 1 and (base.boxes[0][:3, 5] == 0).all()

    stages = [("ToBatch", base)]

    # Letterbox keeps the ratio: a 320x320 image in 400x200 becomes 200x200 with 100 pixels of gray on each side
    batch = deepcopy(base)
    batch.size = (400, 200)
    Letterbox()(batch)
    print(f"\nLetterbox to 400x200: image {batch.images[0].shape}, box 0 x {base.boxes[0][0, 0]:.1f} -> {batch.boxes[0][0, 0]:.1f}")
    assert batch.images[0].shape == (200, 400, 3) and (batch.images[0][:, :100] == 128).all() and (batch.images[0][:, 300:] == 128).all()
    assert np.allclose(batch.boxes[0][:, :4], base.boxes[0][:, :4] * 0.625 + [100, 0, 100, 0], atol=1e-3)
    stages.append(("Letterbox 400x200", batch))

    # KeepRatioResize rounds the sides to multiples of 32 and takes the new size as the output size
    batch = deepcopy(base)
    batch.size = (200, 200)
    KeepRatioResize()(batch)
    print(f"KeepRatioResize to 200x200: image {batch.images[0].shape}, output size {batch.size}")
    assert batch.images[0].shape == (192, 192, 3) and batch.size == (192, 192)
    assert np.allclose(batch.boxes[0][:, :4], base.boxes[0][:, :4] * 0.6, atol=1e-3)
    stages.append(("KeepRatioResize", batch))

    # RandomFlip with probability 1 mirrors the images and the boxes
    batch = RandomFlip(1.0)(deepcopy(base))
    print(f"\nRandomFlip(1.0): box 0 x1, x2 {base.boxes[0][0, [0, 2]].round(1)} -> {batch.boxes[0][0, [0, 2]].round(1)}")
    assert np.array_equal(batch.images[0], cv2.flip(base.images[0], 1)) and np.allclose(batch.boxes[0][:, 0], 320 - base.boxes[0][:, 2])
    stages.append(("RandomFlip(1.0)", batch))

    # RandomHSV changes the colors only, and the boxes stay
    batch = RandomHSV()(deepcopy(base))
    print(f"RandomHSV: mean color {base.images[0].mean():.1f} -> {batch.images[0].mean():.1f}")
    assert not np.array_equal(batch.images[0], base.images[0]) and all(np.array_equal(a, b) for a, b in zip(batch.boxes, base.boxes))
    stages.append(("RandomHSV", batch))

    # RandomScale picks the output size of the batch, and RandomCrop resizes the images to it
    batch = RandomScale()(deepcopy(base))
    print(f"RandomScale: output size {base.size} -> {batch.size}")
    assert all(side % 32 == 0 for side in batch.size)
    batch = RandomCrop()(batch)
    print(f"RandomCrop: images {batch.images[0].shape}, boxes per image {[len(b) for b in batch.boxes]}")
    assert all(image.shape[1::-1] == tuple(batch.size) for image in batch.images) and inside(batch)
    stages.append((f"RandomScale + RandomCrop {batch.size}", batch))

    # Mosaic with probability 1 makes each image of four, whose boxes are cut to their quarters
    batch = Mosaic(1.0)(deepcopy(base))
    print(f"Mosaic(1.0): images {batch.images[0].shape}, boxes per image {[len(b) for b in batch.boxes]}")
    assert len(batch.images) == 4 and all(image.shape == (320, 320, 3) for image in batch.images) and inside(batch)
    stages.append(("Mosaic(1.0)", batch))

    # Mosaic needs the images at the output size, which Letterbox or RandomCrop give it
    wrong = deepcopy(base)
    wrong.size = (400, 200)

    try:
        Mosaic(1.0)(wrong)
    except ValueError as error:
        print(f"Mosaic on 320x320 images with output size 400x200 -> ValueError: {error}")
    else:
        raise AssertionError("Mosaic must reject images of another size")

    # RandomPhotometricDistort changes the colors only, and the boxes stay
    batch = RandomPhotometricDistort(probability=1.0)(deepcopy(base))
    print(f"\nRandomPhotometricDistort(probability=1.0): mean color {base.images[0].mean():.1f} -> {batch.images[0].mean():.1f}")
    assert not np.array_equal(batch.images[0], base.images[0]) and all(np.array_equal(a, b) for a, b in zip(batch.boxes, base.boxes))
    stages.append(("RandomPhotometricDistort", batch))

    # RandomZoomOut shrinks each image 1 to 4 times into a canvas of its size, and the boxes shrink with it
    batch = RandomZoomOut(probability=1.0)(deepcopy(base))
    ratios = [float(np.median((a[:, 2] - a[:, 0]) / (b[:, 2] - b[:, 0]))) for a, b in zip(batch.boxes, base.boxes)]
    print(f"RandomZoomOut(probability=1.0): images {[image.shape[:2] for image in batch.images]}, box width ratios {[round(r, 3) for r in ratios]}")
    assert all(image.shape == (320, 320, 3) for image in batch.images) and inside(batch)
    assert all(0.25 - 1e-3 <= r <= 1 + 1e-3 for r in ratios)
    stages.append(("RandomZoomOut", batch))

    # RandomIoUCrop cuts each image around its boxes, dropping those whose centers fall outside
    batch = RandomIoUCrop(probability=1.0)(deepcopy(base))
    print(f"RandomIoUCrop(probability=1.0): images {[image.shape[:2] for image in batch.images]}, boxes per image {[len(b) for b in base.boxes]} -> {[len(b) for b in batch.boxes]}")
    assert all(side <= 320 for image in batch.images for side in image.shape[:2]) and inside(batch)
    stages.append(("RandomIoUCrop", batch))

    # DEIMMosaicLike makes each image of 4 tiles of half the output size, moved by a random affine, for a later resize
    batch = DEIMMosaicLike()(deepcopy(base))
    print(f"DEIMMosaicLike: images {[image.shape[:2] for image in batch.images]}, boxes per image {[len(b) for b in batch.boxes]}")
    assert all(image.shape == (320, 320, 3) for image in batch.images) and inside(batch)
    assert all(len(b) <= 4 * max(len(source) for source in base.boxes) for b in batch.boxes)
    stages.append(("DEIMMosaicLike", batch))

    # MixUp with probability 1 blends each image with the previous one, the first with the last, and keeps the boxes of both
    batch = MixUp(1.0)(deepcopy(base))
    print(f"MixUp(1.0): boxes per image {[len(b) for b in base.boxes]} -> {[len(b) for b in batch.boxes]}")
    assert np.array_equal(batch.boxes[0], np.concatenate([base.boxes[0], base.boxes[3]]))
    assert np.abs(batch.images[0].astype(int) - (base.images[0].astype(int) + base.images[3]) / 2).max() <= 0.05 * 255 + 1
    stages.append(("MixUp(1.0)", batch))

    # OneOf gives each image the output of one chain: flipped, or with the colors changed and the boxes kept
    batch = OneOf([[{"type": "RandomFlip", "args": {"probability": 1.0}}], [{"type": "RandomHSV"}]])(deepcopy(base))
    flipped = [np.array_equal(image, cv2.flip(source, 1)) for image, source in zip(batch.images, base.images)]
    print(f"OneOf(flip, hsv): flipped {flipped}")
    assert all(f or np.array_equal(b, source) for f, b, source in zip(flipped, batch.boxes, base.boxes))
    stages.append(("OneOf(flip, hsv)", batch))

    # Normalize makes the RGB tensor and the targets, with the ignored boxes in the extras
    images, targets = Normalize(MEAN, STD)(deepcopy(base))
    restored = ((images * torch.tensor(STD).reshape(1, 3, 1, 1) + torch.tensor(MEAN).reshape(1, 3, 1, 1)) * 255).flip(1).permute(0, 2, 3, 1).numpy()
    print(f"\nNormalize: images {tuple(images.shape)} {images.dtype}, targets {len(targets)}")
    print(f"targets[0]: boxes {tuple(targets[0].boxes.shape)}, labels {targets[0].labels.tolist()}, ignore_boxes {targets[0].extras['ignore_boxes'].numpy().astype(float).round(3).tolist()}")
    assert images.shape == (4, 3, 320, 320) and np.abs(restored - np.stack(base.images)).max() < 1e-2
    assert np.allclose(targets[0].boxes.numpy(), labels[:, 1:], atol=1e-5) and targets[0].labels.tolist() == labels[:, 0].astype(int).tolist()
    assert np.allclose(targets[0].extras["ignore_boxes"].numpy(), [[0.5, 0.5, 0.2, 0.2]], atol=1e-5)

    # Normalize needs the images at the output size too
    try:
        Normalize(MEAN, STD)(wrong)
    except ValueError as error:
        print(f"Normalize on 320x320 images with output size 400x200 -> ValueError: {error}")
    else:
        raise AssertionError("Normalize must reject images of another size")

    # Compose.build makes the chain from config blocks, and the chain runs from the samples to the model input
    chain = Compose.build([{"type": "RandomFlip", "args": {"probability": 1.0}}, {"type": "RandomHSV"}], (320, 320), MEAN, STD)
    images, targets = chain(samples)
    print(f"\nCompose.build: {[type(t).__name__ for t in chain.transforms]} -> images {tuple(images.shape)}, targets {len(targets)}")
    assert [type(t).__name__ for t in chain.transforms] == ["ToBatch", "RandomFlip", "RandomHSV", "Normalize"] and images.shape == (4, 3, 320, 320)

    try:
        Compose.build([{"type": "Blur"}], (320, 320), MEAN, STD)
    except ValueError as error:
        print(f"Compose.build with an unknown type -> ValueError: {error}")
    else:
        raise AssertionError("an unknown transform must raise ValueError")

    # the images of every stage with their boxes, red for the labels and blue for the ignored one
    figure, axes = plt.subplots(len(stages), 4, figsize=(10, 2.6 * len(stages)))

    for row, (title, batch) in zip(axes, stages):
        for i, axis in enumerate(row):
            axis.imshow(draw(batch.images[i], batch.boxes[i]))
            axis.axis("off")

        row[0].set_title(title, loc="left", fontsize=9)

    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
