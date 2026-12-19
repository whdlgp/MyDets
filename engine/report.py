from datetime import timedelta
from pathlib import Path
from typing import NoReturn
import argparse
import csv
import json
import statistics
import time

import torch
from torch import Tensor
from torch.utils.flop_counter import FlopCounterMode

from engine.common.dataset import IMAGE_SUFFIXES
from engine.common.device import Device
from engine.common.output import OutputDirectory
from engine.common.reader import Reader
from engine.common.settings import CommonSettings, TrainSettings
from engine.common.tree import Tree
from engine.models.base import Detector
from engine.models.builder import Builder

CONFIG = {
    "warmup_runs": 10,
    "timed_runs": 50
}


def exit_with_usage(error: str | None = None) -> NoReturn:
    """Exit with the usage and the expected directory structure.

    Args:
        error: error message printed first, None for no message. Defaults to None.
    """
    lines = [error, ""] if error else []
    lines += [
        "usage: uv run python -m engine.report <output_dir> [--device D]",
        "",
        "output_dir",
        "├─ config.yaml",
        "├─ names.txt",
        "├─ log.csv",
        "└─ result.json"
    ]
    raise SystemExit("\n".join(lines))


def count_images(dataset_dir: Path) -> str | None:
    """Count the train and val images of a dataset, or None when the dataset is not there anymore."""
    image_dirs = [dataset_dir / split / "images" for split in ["train", "val"]]

    if not all(d.is_dir() for d in image_dirs):
        return None

    train, val = [sum(p.suffix.lower() in IMAGE_SUFFIXES for p in d.iterdir()) for d in image_dirs]
    return f"train {train}, val {val}"


def describe_module(module_config: dict) -> str:
    """Name a module by its type, with the model name for a backbone."""
    name = (module_config.get("args") or {}).get("name")
    return f"{module_config['type']} ({name})" if name else module_config["type"]


def measure_inference(detector: Detector, images: Tensor) -> float:
    """Measure the median time of the forward pass of a batch, after a warmup.

    Args:
        detector: detector in eval mode on the device of the images.
        images: input batch.

    Returns:
        Median time in milliseconds.
    """
    times = []

    with torch.no_grad():
        for i in range(CONFIG["warmup_runs"] + CONFIG["timed_runs"]):
            start = time.perf_counter()
            detector(images)

            # the gpu runs asynchronously
            if images.is_cuda:
                torch.cuda.synchronize(images.device)

            if i >= CONFIG["warmup_runs"]:
                times.append(time.perf_counter() - start)

    return statistics.median(times) * 1000


def main():
    """Summarize a training in a report, from the files engine.train saved.

    Usage: uv run python -m engine.report <output_dir> [--device cuda:1]
    Saved as <output_dir>/report.txt.
    """
    # read the arguments
    parser = argparse.ArgumentParser(description="Summarize a training in a report.")
    parser.add_argument("output_dir", type=Path, help="output directory of engine.train, such as runs/<config name>")
    parser.add_argument("--device", help="torch device such as cuda:1 or cpu to measure the inference on, the first gpu when available by default")
    args = parser.parse_args()

    output = OutputDirectory(args.output_dir)
    log_path = output.log
    result_path = output.result
    report_path = output.report
    missing = [path.name for path in [output.config, output.names, log_path, result_path] if not path.exists()]

    if missing:
        exit_with_usage(f"no {', '.join(missing)} in {output.path}")

    # read the training
    reader = Reader(output.config)
    names = output.names.read_text().splitlines()
    result = json.loads(result_path.read_text())

    with open(log_path) as f:
        log = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

    model = reader.config["model"]
    train = reader.settings(TrainSettings, "train")
    common = reader.settings(CommonSettings, "common")
    best_map = result["best_map50_95"]
    best_loss = result["best_val_loss"]
    last = log[-1]
    width, height = common.image_size

    # size, computation and speed of the model for one image of the input size
    device = Device(args.device).torch_device
    detector = Builder().build(model, len(names)).to(device).eval()
    images = torch.zeros(1, 3, height, width, device=device)
    parameters = sum(p.numel() for p in detector.parameters()) / 1e6

    with FlopCounterMode(display=False) as counter, torch.no_grad():
        detector(images)

    # a multiply-accumulate counts as two flops
    macs = counter.get_total_flops() / 2e9
    milliseconds = measure_inference(detector, images)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    # the image counts of the dataset folder now, only when it is still there
    data_rows = [("dataset", f"{train.dataset_dir}, {len(names)} classes")]
    images = count_images(Path(train.dataset_dir))

    if images:
        data_rows.append(("images", images))

    ema = f"decay {train.ema_decay}, warmup {train.ema_warmup_steps}" if train.ema else "off"
    stages = []

    for stage in train.transforms:
        start, end = stage["epochs"]
        types = ", ".join(block["type"] for block in stage["transforms"]) or "none"
        stages.append(f"epochs {start}-{end} {types}")

    sections = [
        ("model", [
            ("backbone", describe_module(model["backbone"])),
            ("neck", describe_module(model["neck"])),
            ("head", describe_module(model["head"])),
            ("parameters", f"{parameters:.1f}M"),
            ("computation", f"{macs:.1f} GMACs at {width}x{height}"),
            ("inference", f"{milliseconds:.1f} ms on {device_name}, batch 1, without decode and NMS")
        ]),
        ("data", data_rows),
        ("training", [
            ("epochs", f"{len(log)} of {train.epochs}, batch {train.batch_size}, input {width}x{height}"),
            ("schedule", f"warmup {train.warmup_epochs}, flat {train.flat_epochs}, min lr {train.min_lr_epochs}, freeze {train.freeze_epochs}"),
            ("transforms", " · ".join(stages)),
            ("optimizer", f"AdamW, lr {train.lr}, min lr {train.min_lr_ratio} of lr, weight decay {train.weight_decay}"),
            ("backbone lr", f"{train.backbone_lr_ratio} of lr"),
            ("grad clip", f"max norm {train.clip_grad_norm}" if train.clip_grad_norm > 0 else "off"),
            ("ema / amp", f"{ema} / {'on' if train.amp else 'off'}"),
            ("time", str(timedelta(seconds=round(sum(row["time"] for row in log)))))
        ]),
        ("results", [
            ("best map50_95", f"{best_map['map50_95']:.3f}  (epoch {int(best_map['epoch'])}, map50 {best_map['map50']:.3f}, best_map.pt)"),
            ("best val loss", f"{best_loss['val_loss']:.3f}  (epoch {int(best_loss['epoch'])}, best_loss.pt)"),
            ("last epoch", f"map50 {last['map50']:.3f}, map50_95 {last['map50_95']:.3f}")
        ])
    ]

    report = str(Tree(f"MyDets report: {output.path.name}", sections))
    report_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nSaved: {report_path}")


if __name__ == "__main__":
    main()
