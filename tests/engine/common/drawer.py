import numpy as np
import torch

from engine.common.drawer import Drawer
from engine.common.structures import Detections


def main():
    """Draw two detections on a blank image and tile images of different shapes in a grid.

    Usage: uv run python -m tests.engine.common.drawer
    """
    drawer = Drawer(["cat", "dog"], 0.3)

    # one box above the threshold, one below
    image = np.zeros((100, 200, 3), np.uint8)
    detections = Detections(torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.2, 0.2, 0.1, 0.1]]), torch.tensor([0.9, 0.1]), torch.tensor([0, 1]))
    drawn = drawer.draw(image, detections)
    changed = (drawn != 0).any(axis=2)
    ys, xs = np.nonzero(changed)
    print(f"image {image.shape}, drawn {drawn.shape}, changed pixels {changed.sum()} in x {xs.min()}..{xs.max()}, y {ys.min()}..{ys.max()}")
    print(f"colour of the box edge at (x=60, y=50): {drawn[50, 60].tolist()}")
    assert not image.any() and drawn.shape == image.shape
    assert drawn[50, 60].any() and drawn[50, 140].any()

    # the box below the threshold, around x=40, y=20, is not drawn
    assert not drawn[10:30, 30:50].any()

    # a grid of 4 tiles with a wide image, a tall image and an empty tile
    wide, tall = np.full((100, 300, 3), 10, np.uint8), np.full((300, 100, 3), 20, np.uint8)
    grid = drawer.grid([wide, tall, wide], 4)
    print(f"\ngrid of 4 tiles: {grid.shape}")
    print(f"tile 0, gray padding above the wide image {grid[5, 5].tolist()}, the image {grid[256, 256].tolist()}")
    print(f"tile 1, gray padding left of the tall image {grid[256, 514 + 5].tolist()}, the image {grid[256, 514 + 256].tolist()}")
    print(f"tile 3, empty {grid[514 + 256, 514 + 256].tolist()}")
    assert grid.shape == (2 * 512 + 2, 2 * 512 + 2, 3)
    assert grid[5, 5].tolist() == [128] * 3 and grid[256, 256].tolist() == [10] * 3
    assert grid[256, 514 + 5].tolist() == [128] * 3 and grid[256, 514 + 256].tolist() == [20] * 3
    assert grid[514 + 256, 514 + 256].tolist() == [255] * 3

    print("\nok")


if __name__ == "__main__":
    main()
