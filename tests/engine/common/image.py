from pathlib import Path
import tempfile

import numpy as np

from engine.common.image import ImageFile


def main():
    """Save and read images at an ascii and a non-ascii path, in a missing directory, and fail on a file that is not an image or missing.

    Usage: uv run python -m tests.engine.common.image
    """
    image = np.zeros((40, 60, 3), np.uint8)
    image[:, :30] = (255, 0, 0)
    image[:, 30:] = (0, 0, 255)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # a png is lossless, in a directory that does not exist yet
        for name in ["new/folder/image.png", "한글/그림.png"]:
            file = ImageFile(root / name)
            file.save(image)
            loaded = file.read()
            print(f"{name}: saved {file.path.stat().st_size} bytes, read {loaded.shape} {loaded.dtype}, same pixels {np.array_equal(loaded, image)}")
            assert np.array_equal(loaded, image)

        # a jpg is lossy, mostly at the edge between the two colors
        file = ImageFile(root / "image.jpg")
        file.save(image)
        loaded = file.read()
        difference = np.abs(loaded.astype(int) - image).mean()
        print(f"\nimage.jpg: read {loaded.shape}, mean pixel difference {difference:.2f}")
        assert loaded.shape == image.shape and difference < 10

        # a file that is not an image, and a missing file
        (root / "broken.jpg").write_bytes(b"not an image")

        for action in [lambda: ImageFile(root / "broken.jpg").read(), lambda: ImageFile(root / "missing.jpg").read()]:
            try:
                action()
                raise AssertionError("no error")
            except (ValueError, FileNotFoundError) as error:
                print(f"\n{type(error).__name__}: {error}")

    print("\nok")


if __name__ == "__main__":
    main()
