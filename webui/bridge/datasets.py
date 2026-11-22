from pathlib import Path
import random

import cv2

from datatools.manager import DatasetInfo
from shared.image_suffixes import IMAGE_SUFFIXES

SAMPLE_SIDE = 640


def read_boxes(path: Path) -> list[tuple[int, float, float, float, float]]:
    """Read a darknet label file, one (class id, cx, cy, w, h) per line, empty when the file is missing."""
    if not path.exists():
        return []

    boxes = []

    for i, line in enumerate(path.read_text().splitlines()):
        values = line.split()

        if not values:
            continue

        if len(values) != 5:
            raise ValueError(f"{path} line {i + 1}: expected 5 values, got {len(values)}")

        boxes.append((int(values[0]), *map(float, values[1:])))

    return boxes


def draw_sample(info: DatasetInfo, split: str, seed: int) -> tuple[bytes, str] | None:
    """Draw the labels of one random image of a split, with the ignored boxes thin and gray.

    Args:
        info: dataset to draw from.
        split: train or val.
        seed: seed of the random image.

    Returns:
        JPEG bytes of the drawn image and the image file name, None when the split has no images.
    """
    split_dir = info.path / split
    image_paths = sorted(p for p in (split_dir / "images").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if (split_dir / "images").is_dir() else []

    if not image_paths:
        return None

    image_path = random.Random(seed).choice(image_paths)
    image = cv2.imread(str(image_path))
    scale = SAMPLE_SIDE / max(image.shape[:2])
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = image.shape[:2]
    classes = info.classes or []
    colors = random.Random(0)
    palette = [tuple(colors.randint(40, 230) for _ in range(3)) for _ in range(max(len(classes), 1))]

    for folder in ["labels", "ignores"]:
        for class_id, cx, cy, w, h in read_boxes(split_dir / folder / f"{image_path.stem}.txt"):
            x1, y1 = round((cx - w / 2) * width), round((cy - h / 2) * height)
            x2, y2 = round((cx + w / 2) * width), round((cy + h / 2) * height)
            ignored = folder == "ignores"
            color = (150, 150, 150) if ignored else palette[class_id % len(palette)]
            name = classes[class_id] if 0 <= class_id < len(classes) else f"? {class_id}"
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 1 if ignored else 2)
            (text_width, text_height), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image, (x1, max(y1 - text_height - 6, 0)), (x1 + text_width + 6, max(y1, text_height + 6)), color, -1)
            cv2.putText(image, name, (x1 + 3, max(y1 - 4, text_height + 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), image_path.name
