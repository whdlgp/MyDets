from pathlib import Path
from typing import NoReturn
import argparse
import random

import cv2
import torch

from engine.common.dataset import DetectionDataset, IMAGE_SUFFIXES
from engine.common.drawer import Drawer
from engine.common.image import ImageFile
from engine.common.progress import Progress
from engine.common.structures import Detections
from engine.datasets.openimages import OpenImages
from engine.datasets.summary import summarize_dataset

CONFIG = {
    "data_dir": "data",
    "sources": {"openimages": OpenImages},
    "num_images": 16,
    "seed": 0
}


def exit_with_usage(error: str | None = None) -> NoReturn:
    """Exit with the usage, the dataset names and the expected directory structure.

    Args:
        error: error message printed first, None for no message. Defaults to None.
    """
    lines = [error, ""] if error else []
    lines += [
        "usage: uv run python -m engine.dataset download <name> [--data-dir data] [--long-side N]",
        "       uv run python -m engine.dataset summary <dataset_dir>",
        "       uv run python -m engine.dataset draw <dataset_dir> <split> <out_file> [--image <stem>] [--num-images N] [--seed S]",
        "",
        f"names: {', '.join(CONFIG['sources'])}, saved in <data_dir>/<name>",
        "",
        "dataset_dir",
        "├─ names.txt",
        "├─ train",
        "│  ├─ images",
        "│  ├─ labels",
        "│  └─ ignores (optional)",
        "└─ val",
        "   ├─ images",
        "   ├─ labels",
        "   └─ ignores (optional)"
    ]
    raise SystemExit("\n".join(lines))


def shrink_images(dataset_dir: Path, long_side: int) -> None:
    """Shrink the images of every split whose long side is longer than a length, keeping their aspect ratio.

    Args:
        dataset_dir: dataset directory with the split directories.
        long_side: longest side of an image in pixels.
    """
    paths = sorted(path for path in dataset_dir.glob("*/images/*") if path.suffix.lower() in IMAGE_SUFFIXES)
    shrunk = 0

    for path in Progress(paths, f"shrink to {long_side}"):
        image = ImageFile(path).read()
        height, width = image.shape[:2]

        if max(height, width) <= long_side:
            continue

        # saved outside the splits first, so that a stop leaves no broken image
        scale = long_side / max(height, width)
        temp = dataset_dir / f"shrinking{path.suffix}"
        ImageFile(temp).save(cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA))
        temp.replace(path)
        shrunk += 1

    print(f"shrunk {shrunk} of {len(paths)} images to a long side of {long_side}")


def draw_dataset(split_dir: Path, out_file: Path, stem: str | None, num_images: int, seed: int) -> None:
    """Draw the labeled boxes of one image of a split, or of random images in a grid, and save the drawing.

    Args:
        split_dir: split directory with images and labels, next to names.txt.
        out_file: image file to write.
        stem: file name of the image without the suffix, None for random images.
        num_images: number of random images in the grid.
        seed: seed of the random images, the same seed picks the same images.
    """
    dataset = DetectionDataset(split_dir)
    drawer = Drawer(dataset.names, 0.0)
    stems = [path.stem for path in dataset.image_paths]

    if stem is None:
        indices = random.Random(seed).sample(range(len(dataset)), min(num_images, len(dataset)))
    elif stem in stems:
        indices = [stems.index(stem)]
    else:
        exit_with_usage(f"no image {stem} in {split_dir}")

    drawn = []

    # the labels drawn as detections with a score of 1
    for index in indices:
        image, labels, _ = dataset[index]
        boxes = torch.from_numpy(labels[:, 1:])
        classes = torch.from_numpy(labels[:, 0]).long()
        detections = Detections(boxes, torch.ones(len(labels)), classes)
        drawn.append(drawer.draw(image, detections))

    ImageFile(out_file).save(drawer.grid(drawn, num_images) if stem is None else drawn[0])
    print(f"\nSaved: {out_file}")


def main():
    """Download a dataset, summarize one, or draw its images with their boxes.

    Usage: uv run python -m engine.dataset download <name> [--data-dir data] [--long-side N] | summary <dataset_dir> | draw <dataset_dir> <split> <out_file> [--image <stem>] [--num-images 16] [--seed 0]
    Saved in <data_dir>/<name>/ by download, in out_file by draw.
    """
    # read the arguments, which differ for each command
    parser = argparse.ArgumentParser(description="Download a dataset, summarize one, or draw its images with their boxes.")
    commands = parser.add_subparsers(dest="command", required=True)
    dataset_help = "dataset directory with names.txt and the split directories"

    download = commands.add_parser("download", help="download a dataset as <data_dir>/<name>")
    download.add_argument("name", choices=list(CONFIG["sources"]), help="dataset name")
    download.add_argument("--data-dir", type=Path, default=Path(CONFIG["data_dir"]), help=f"directory to save <name>/ in, {CONFIG['data_dir']} by default")
    download.add_argument("--long-side", type=int, help="shrink the images whose long side is longer than this, in pixels, also of an earlier download")

    summary = commands.add_parser("summary", help="print the classes and the image and label files of every split")
    summary.add_argument("dataset_dir", type=Path, help=dataset_help)

    draw = commands.add_parser("draw", help="draw one image with its boxes, or random images in a grid")
    draw.add_argument("dataset_dir", type=Path, help=dataset_help)
    draw.add_argument("split", help="split directory name, such as train")
    draw.add_argument("out_file", type=Path, help="image file to write, such as grid.jpg")
    draw.add_argument("--image", help="file name of the image without the suffix, random images when not given")
    draw.add_argument("--num-images", type=int, default=CONFIG["num_images"], help="number of random images in the grid")
    draw.add_argument("--seed", type=int, default=CONFIG["seed"], help="seed of the random images, the same seed picks the same images")
    args = parser.parse_args()

    if args.command == "download":
        if args.long_side is not None and args.long_side < 1:
            exit_with_usage(f"--long-side must be at least 1, got {args.long_side}")

        source = CONFIG["sources"][args.name]()
        out_dir = args.data_dir / args.name
        source.download(out_dir)

        if args.long_side is not None:
            shrink_images(out_dir, args.long_side)
    elif args.command == "summary":
        try:
            print(summarize_dataset(args.dataset_dir))
        except ValueError as error:
            exit_with_usage(str(error))
    elif args.command == "draw":
        split_dir = args.dataset_dir / args.split

        if not (args.dataset_dir / "names.txt").is_file() or not (split_dir / "images").is_dir():
            exit_with_usage(f"no names.txt in {args.dataset_dir} or no images in {split_dir}")

        if args.num_images < 1:
            exit_with_usage(f"--num-images must be at least 1, got {args.num_images}")

        if args.out_file.suffix.lower() not in IMAGE_SUFFIXES:
            exit_with_usage(f"out_file must end with one of {sorted(IMAGE_SUFFIXES)}, got {args.out_file}")

        draw_dataset(split_dir, args.out_file, args.image, args.num_images, args.seed)
    else:
        raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
