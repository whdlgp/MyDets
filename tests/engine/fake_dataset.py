from pathlib import Path
import sys

import cv2
import numpy as np

CONFIG = {
    "out_dir": "data/fake",
    "images": {"train": 50, "val": 50},
    "image_size": 320,
    "objects": (1, 4),
    "box_size": (40, 120),
    "seed": 0,
    "classes": ["rectangle", "ellipse", "triangle"],
    "colors": [(40, 40, 220), (40, 200, 40), (220, 60, 40)]
}


def draw_object(image: np.ndarray, class_id: int, box: tuple[int, int, int, int]) -> None:
    """Draw a filled shape of a class in a box.

    Args:
        image: BGR image, drawn in place.
        class_id: index in the classes of CONFIG.
        box: (x1, y1, x2, y2) in pixels.
    """
    x1, y1, x2, y2 = box
    color = CONFIG["colors"][class_id]

    if class_id == 0:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
    elif class_id == 1:
        cv2.ellipse(image, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, color, -1)
    else:
        cv2.fillPoly(image, [np.array([[(x1 + x2) // 2, y1], [x1, y2], [x2, y2]])], color)


def make_split(split_dir: Path, count: int, rng: np.random.Generator) -> None:
    """Write the images and the darknet labels of one split.

    Args:
        split_dir: split directory to create.
        count: number of images.
        rng: random generator.
    """
    (split_dir / "images").mkdir(parents=True)
    (split_dir / "labels").mkdir()
    size = CONFIG["image_size"]
    low, high = CONFIG["box_size"]

    for i in range(count):
        # noisy gray background
        image = np.full((size, size, 3), rng.integers(60, 200), np.float32) + rng.normal(0, 12, (size, size, 3))
        image = image.clip(0, 255).astype(np.uint8)
        lines = []

        # random shapes
        for _ in range(rng.integers(CONFIG["objects"][0], CONFIG["objects"][1] + 1)):
            class_id = int(rng.integers(len(CONFIG["classes"])))
            w, h = rng.integers(low, high + 1, 2)
            x1, y1 = rng.integers(0, size - w), rng.integers(0, size - h)
            draw_object(image, class_id, (x1, y1, x1 + w, y1 + h))
            lines.append(f"{class_id} {(x1 + w / 2) / size:.6f} {(y1 + h / 2) / size:.6f} {w / size:.6f} {h / size:.6f}")

        cv2.imwrite(str(split_dir / "images" / f"{i:04d}.jpg"), image)
        (split_dir / "labels" / f"{i:04d}.txt").write_text("\n".join(lines) + "\n")


def make_dataset(out_dir: Path) -> None:
    """Write names.txt and the train and val splits of colored shapes in a new directory.

    Args:
        out_dir: directory to create, which must not exist.
    """
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists")

    rng = np.random.default_rng(CONFIG["seed"])
    out_dir.mkdir(parents=True)
    (out_dir / "names.txt").write_text("\n".join(CONFIG["classes"]) + "\n")

    for split, count in CONFIG["images"].items():
        make_split(out_dir / split, count, rng)


def main():
    """Make a small fake dataset of colored shapes to test the data and the training.

    Usage: uv run python -m tests.engine.fake_dataset [out_dir]
    """
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(CONFIG["out_dir"])
    make_dataset(out_dir)
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
