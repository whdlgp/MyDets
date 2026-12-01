from pathlib import Path
import shutil
import tempfile

import numpy as np

from engine.common.dataset import DetectionDataset, IMAGE_SUFFIXES
from tests.engine.fake_dataset import make_dataset


def main():
    """Show how a dataset directory is read: the names, the images, the labels and the ignored boxes.

    Usage: uv run python -m tests.engine.common.dataset
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "fake"
        make_dataset(root)
        train, val = DetectionDataset(root / "train"), DetectionDataset(root / "val")

        # the structure that was read
        print(f"names: {train.names}")
        print(f"train {len(train)} images, val {len(val)} images, suffixes {sorted(IMAGE_SUFFIXES)}")
        print(f"first images: {[path.name for path in train.image_paths[:3]]}")
        assert train.names == ["rectangle", "ellipse", "triangle"] and len(train) == len(val) == 50

        # a sample is the BGR image, the labels and the ignored boxes
        image, labels, ignores = train[0]
        print(f"\nsample 0: image {image.shape} {image.dtype}, labels {labels.shape}, ignores {ignores.shape}")
        print(f"labels (class, cx, cy, w, h)\n{labels}")
        assert image.shape == (320, 320, 3) and labels.shape[1] == 5 and ignores.shape == (0, 5)
        assert ((labels[:, 1:] >= 0) & (labels[:, 1:] <= 1)).all()

        # the label file of the sample, which the boxes were read from
        print(f"\nlabels/0000.txt\n{(root / 'train' / 'labels' / '0000.txt').read_text()}")

        # an ignores file is read when it exists, and the other images have none
        (root / "train" / "ignores").mkdir()
        (root / "train" / "ignores" / "0000.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        print(f"ignores of sample 0:\n{train[0][2]}\nignores of sample 1: {train[1][2].shape}")
        assert np.allclose(train[0][2], [[0, 0.5, 0.5, 0.2, 0.2]]) and train[1][2].shape == (0, 5)

        # an image without a label file has no boxes
        (root / "train" / "labels" / "0001.txt").unlink()
        print(f"labels of sample 1 without a label file: {train[1][1].shape}")
        assert train[1][1].shape == (0, 5)

        # files with other suffixes are not images, and an image with a non-ascii name is read
        images = root / "train" / "images"
        (images / "notes.txt").write_text("not an image")
        shutil.copy(images / "0000.jpg", images / "한글.jpg")
        shutil.copy(root / "train" / "labels" / "0000.txt", root / "train" / "labels" / "한글.txt")
        more = DetectionDataset(root / "train")
        index = more.image_paths.index(images / "한글.jpg")
        print(f"\nafter adding notes.txt and 한글.jpg: {len(more)} images, 한글.jpg is sample {index}, image {more[index][0].shape}, labels {more[index][1].shape}")
        assert len(more) == 51 and more[index][0].shape == (320, 320, 3) and more[index][1].shape == train[0][1].shape

        # an image that cannot be decoded raises an error that names the file
        (images / "broken.jpg").write_bytes(b"not an image")
        broken = DetectionDataset(root / "train")

        try:
            broken[broken.image_paths.index(images / "broken.jpg")]
        except ValueError as error:
            print(f"broken.jpg -> ValueError: {Path(str(error)).name}")
            assert "broken.jpg" in str(error)
        else:
            raise AssertionError("a broken image must raise ValueError")


if __name__ == "__main__":
    main()
