from pathlib import Path
from typing import NoReturn
import argparse
import random

from engine.common.checkpoint import Checkpoint
from engine.common.dataset import IMAGE_SUFFIXES
from engine.common.device import Device
from engine.common.drawer import Drawer
from engine.common.image import ImageFile
from engine.common.output import OutputDirectory
from engine.common.reader import Reader
from engine.common.settings import CommonSettings, PredictSettings
from engine.common.transforms import Compose
from engine.infer.predictor import Predictor
from engine.models.builder import Builder

CONFIG = {
    "weights": ["best_loss.pt", "best_map.pt"],
    "num_images": 16,
    "seed": 0
}


def exit_with_usage(error: str | None = None) -> NoReturn:
    """Exit with the usage and the expected directory structure.

    Args:
        error: error message printed first, None for no message. Defaults to None.
    """
    lines = [error, ""] if error else []
    lines += [
        "usage: uv run python -m engine.predict <output_dir> <image or image_dir> [--weights ...] [--num-images N] [--seed S] [--score-threshold T] [--device D]",
        "",
        "output_dir",
        *[f"├─ {name}" for name in CONFIG["weights"]],
        "├─ config.yaml",
        "└─ names.txt"
    ]
    raise SystemExit("\n".join(lines))


def main():
    """Draw the detections of the best models of a training on one image, or on random images of a folder as a grid.

    Usage: uv run python -m engine.predict <output_dir> <image or image_dir> [--weights best_map.pt] [--num-images 16] [--seed 0] [--score-threshold 0.3] [--device cuda:1]
    Saved in <output_dir>/predict/ with the weights name at the end.
    """
    # read the arguments
    parser = argparse.ArgumentParser(description="Draw the detections of the best models of a training.")
    parser.add_argument("output_dir", type=Path, help="output directory of engine.train, such as runs/<config name>")
    parser.add_argument("input", type=Path, help="image, or folder to pick random images from")
    parser.add_argument(
        "--weights", nargs="+", choices=CONFIG["weights"], default=CONFIG["weights"],
        help="weights to draw with"
    )
    parser.add_argument("--num-images", type=int, default=CONFIG["num_images"], help="number of random images in the grid")
    parser.add_argument("--seed", type=int, default=CONFIG["seed"], help="seed of the random images, the same seed picks the same images")
    parser.add_argument("--score-threshold", type=float, help="minimum score of the drawn boxes, the predict score_threshold of the training config by default")
    parser.add_argument("--device", help="torch device such as cuda:1 or cpu, the first gpu when available by default")
    args = parser.parse_args()

    output = OutputDirectory(args.output_dir)
    input_path = args.input
    missing = [name for name in args.weights if not (output.path / name).exists()]

    if missing:
        exit_with_usage(f"no {', '.join(missing)} in {output.path}")

    if not input_path.exists():
        exit_with_usage(f"no such image or directory: {input_path}")

    if args.num_images < 1:
        exit_with_usage(f"--num-images must be at least 1, got {args.num_images}")

    # read the training
    reader = Reader(output.config)
    names = output.names.read_text().splitlines()
    common = reader.settings(CommonSettings, "common")
    settings = reader.settings(PredictSettings, "predict")
    if args.score_threshold is not None:
        settings.score_threshold = args.score_threshold
    transform = Compose.build(settings.transforms, tuple(common.image_size), tuple(common.mean), tuple(common.std))
    device = Device(args.device).torch_device

    # read the images
    if input_path.is_file():
        paths = [input_path]
    else:
        paths = sorted(p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)

        if not paths:
            exit_with_usage(f"no images in {input_path}")

        # the same seed picks the same images
        paths = random.Random(args.seed).sample(paths, min(args.num_images, len(paths)))

    images = [ImageFile(path).read() for path in paths]
    drawer = Drawer(names, settings.score_threshold)
    output.predict.mkdir(exist_ok=True)
    saved = []

    # draw with each best model
    for weights_name in args.weights:
        model = Builder().build(reader.config["model"], len(names))
        model.load_state_dict(Checkpoint(output.path / weights_name).load())
        predictor = Predictor(model.to(device), transform, device)
        drawn = [drawer.draw(image, predictor.predict(image)) for image in images]
        stem = input_path.stem if input_path.is_file() else "grid"
        out_path = output.predict / f"{stem}_{Path(weights_name).stem}.jpg"
        ImageFile(out_path).save(drawn[0] if input_path.is_file() else drawer.grid(drawn, args.num_images))
        saved.append(out_path.name)

    print(f"\nSaved: {output.predict} ({', '.join(saved)})")


if __name__ == "__main__":
    main()
