from pathlib import Path
import json
import socket
import tempfile
import zlib

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import distributed as dist
from torch.multiprocessing import spawn

from engine.common.dataset import DetectionDataset
from engine.common.loader import Loader, StageLoaders
from engine.common.transforms import Compose
from tests.engine.fake_dataset import make_dataset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def image_ids(samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> list[int]:
    """Return an id of each image of a batch, to tell which images a loader gave."""
    return [zlib.crc32(image.tobytes()) for image, _, _ in samples]


def read_ids(loader: Loader) -> list[int]:
    """Return the ids of the images of one epoch, in the order the loader gave them."""
    return [i for ids in loader for i in ids]


def read_split(rank: int, world_size: int, port: int, split_dir: Path, out_dir: Path) -> None:
    """Run in a process of a distributed training: read an epoch of the split in the evaluation and training ways."""
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    evaluation = read_ids(Loader(split_dir, image_ids, 8, False, 0, False))
    training = read_ids(Loader(split_dir, image_ids, 8, True, 0, False))
    (out_dir / f"rank{rank}.json").write_text(json.dumps({"evaluation": evaluation, "training": training}))
    dist.destroy_process_group()


def free_port() -> int:
    """Return a free local port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def draw(image: torch.Tensor, boxes: torch.Tensor) -> np.ndarray:
    """Return an RGB image from a normalized tensor with its (cx, cy, w, h) normalized boxes drawn."""
    rgb = ((image * torch.tensor(STD).reshape(3, 1, 1) + torch.tensor(MEAN).reshape(3, 1, 1)) * 255).clamp(0, 255).byte().permute(1, 2, 0).numpy().copy()
    height, width = rgb.shape[:2]

    for cx, cy, w, h in boxes.tolist():
        top_left = (round((cx - w / 2) * width), round((cy - h / 2) * height))
        bottom_right = (round((cx + w / 2) * width), round((cy + h / 2) * height))
        cv2.rectangle(rgb, top_left, bottom_right, (255, 0, 0), 2)

    return rgb


def main():
    """Show what a loader gives: the batches, the workers, the shuffling and the split over processes.

    Usage: uv run python -m tests.engine.common.loader
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "fake"
        make_dataset(root)
        split_dir = root / "train"
        dataset = DetectionDataset(split_dir)

        # without augmentation the batches are the dataset samples in order
        plain = Compose.build([], (320, 320), MEAN, STD)
        loader = Loader(split_dir, plain, 8, False, 0, False)
        sizes = [len(targets) for _, targets in loader]
        images, targets = next(iter(loader))
        print(f"{len(dataset)} images in batches of 8: {len(loader)} batches, sizes {sizes}")
        print(f"first batch: images {tuple(images.shape)} {images.dtype}, targets {len(targets)}, boxes of each image {[len(t.boxes) for t in targets]}")
        assert len(loader) == 7 and sizes == [8] * 6 + [2] and images.shape == (8, 3, 320, 320)

        for i, target in enumerate(targets):
            assert np.allclose(target.boxes.numpy(), dataset[i][1][:, 1:], atol=1e-5) and target.labels.tolist() == dataset[i][1][:, 0].astype(int).tolist()

        # the workers give the same batches
        workers = Loader(split_dir, plain, 8, False, 2, False)

        for epoch in range(2):
            worker_images, worker_targets = next(iter(workers))
            print(f"2 workers, epoch {epoch + 1}: first batch {tuple(worker_images.shape)}, same as without workers: {torch.equal(worker_images, images)}")
            assert torch.equal(worker_images, images) and all(torch.equal(a.boxes, b.boxes) for a, b in zip(worker_targets, targets))

        # shuffling changes the order of every epoch and gives each image once
        all_ids = image_ids([dataset[i] for i in range(len(dataset))])
        shuffled = Loader(split_dir, image_ids, 8, True, 0, False)
        first, second = read_ids(shuffled), read_ids(shuffled)
        print(f"\nshuffle: first ids of epoch 1 {first[:3]}, of epoch 2 {second[:3]}, of the dataset order {all_ids[:3]}")
        assert first != second and sorted(first) == sorted(second) == sorted(all_ids)

        # the train loaders of the stages, each made when its stage starts
        stages = StageLoaders(split_dir, [(0, 2, image_ids), (2, 5, image_ids)], 8, 0, False)
        early = stages.loader(0)
        late = stages.loader(2)
        print(f"\nstages [0, 2) and [2, 5): {len(stages)} batches per epoch, a new loader at epoch 2 {late is not early}, the same one at epoch 4 {stages.loader(4) is late}")
        assert late is not early and stages.loader(4) is late and len(stages) == 7

        try:
            StageLoaders(split_dir, [(0, 2, image_ids), (3, 5, image_ids)], 8, 0, False)
            raise AssertionError("stages with a gap were accepted")
        except ValueError as error:
            print(f"stages [0, 2) and [3, 5) -> ValueError: {error}")

        # in a distributed training, the evaluation gives each image to one process exactly once, and the training pads to an even split
        (split_dir / "images" / "0049.jpg").unlink()
        odd = all_ids[:49]
        out_dir = Path(tmp) / "ranks"
        out_dir.mkdir()
        spawn(read_split, args=(2, free_port(), split_dir, out_dir), nprocs=2)
        ranks = [json.loads((out_dir / f"rank{r}.json").read_text()) for r in range(2)]
        evaluation = [r["evaluation"] for r in ranks]
        training = [r["training"] for r in ranks]
        print(f"\n49 images over 2 processes: evaluation {len(evaluation[0])} + {len(evaluation[1])}, training {len(training[0])} + {len(training[1])}")
        print(f"evaluation gives each image exactly once: {sorted(evaluation[0] + evaluation[1]) == sorted(odd)}")
        assert sorted(evaluation[0] + evaluation[1]) == sorted(odd) and len(evaluation[0]) == 25 and len(evaluation[1]) == 24
        assert len(training[0]) == len(training[1]) == 25 and set(training[0] + training[1]) == set(odd)

    # a batch with colors and flips, the boxes drawn on the images the loader gave
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "fake"
        make_dataset(root)
        chain = Compose.build([{"type": "RandomFlip"}, {"type": "RandomHSV"}], (320, 320), MEAN, STD)
        images, targets = next(iter(Loader(root / "train", chain, 8, True, 0, False)))

    figure, axes = plt.subplots(2, 4, figsize=(10, 5.4))

    for axis, image, target in zip(axes.flat, images, targets):
        axis.imshow(draw(image, target.boxes))
        axis.axis("off")

    figure.suptitle("A shuffled batch of 8 with RandomFlip and RandomHSV")
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
