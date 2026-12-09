from pathlib import Path
import tempfile

import numpy as np

from engine.common.image import ImageFile
from engine.dataset import shrink_images


def main():
    """Shrink the images of a dataset, and check their sizes, their labels and a second run.

    Usage: uv run python -m tests.engine.dataset
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sizes = {"wide": (1024, 683), "tall": (576, 1024), "small": (400, 300)}

        for split in ["train", "val"]:
            for name, (width, height) in sizes.items():
                ImageFile(root / split / "images" / f"{name}.jpg").save(np.zeros((height, width, 3), np.uint8))
                (root / split / "labels").mkdir(parents=True, exist_ok=True)
                (root / split / "labels" / f"{name}.txt").write_text("0 0.5 0.5 0.2 0.2\n")

        # the images longer than 640 are shrunk with their aspect ratio, the others and the labels are kept
        shrink_images(root, 640)
        shapes = {path.relative_to(root).as_posix(): ImageFile(path).read().shape[:2] for path in sorted(root.glob("*/images/*"))}
        print(f"\n{shapes}")
        assert all(shapes[f"{split}/images/{name}.jpg"] == shape for split in ["train", "val"] for name, shape in [("wide", (427, 640)), ("tall", (640, 360)), ("small", (300, 400))])
        assert (root / "train" / "labels" / "wide.txt").read_text() == "0 0.5 0.5 0.2 0.2\n"
        assert sorted(path.name for path in root.iterdir()) == ["train", "val"]

        # a second run changes nothing
        times = {path: path.stat().st_mtime_ns for path in root.glob("*/images/*")}
        shrink_images(root, 640)
        assert times == {path: path.stat().st_mtime_ns for path in root.glob("*/images/*")}

    print("\nok")


if __name__ == "__main__":
    main()
