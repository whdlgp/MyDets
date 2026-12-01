from pathlib import Path
from typing import NoReturn
import argparse
import random
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from engine.common.checkpoint import Checkpoint
from engine.common.dataset import IMAGE_SUFFIXES
from engine.common.drawer import Drawer
from engine.common.image import ImageFile
from engine.common.output import OutputDirectory
from engine.common.progress import Progress
from engine.common.reader import Reader
from engine.common.settings import CommonSettings, PredictSettings, TrainSettings
from engine.common.structures import Detections
from engine.common.transforms import Compose
from engine.common.tree import Tree
from engine.export.exporter import Exporter
from engine.export.inference import Inference
from engine.export.quantizer import Quantizer
from engine.export.verifier import VerifyOutput, Verifier
from engine.export.wrapper import ExportWrapper
from engine.models.builder import Builder

CONFIG = {
    "weights": ["best_loss.pt", "best_map.pt"],
    "opset": 19,
    "mode": "int8_static",
    "calibration_samples": 500,
    "calibration_seed": 0,
    "modes": {
        "fp16": ("FP16", "Float16 conversion"),
        "int8_static": ("INT8", "Static quantization (QDQ)"),
        "int8_dynamic": ("INT8", "Dynamic quantization (QOperator)")
    },
    "usage": {
        "export": ["<output_dir> [--weights ...] [--image-size W H | --dynamic] [--opset N] [--simplify]", "output_dir", "├─ best_loss.pt", "├─ best_map.pt", "├─ config.yaml", "└─ names.txt"],
        "verify": ["<output_dir> <onnx_path> <image_path> [--visualize]", "output_dir", "├─ export", "│  └─ <weights name>_<size>.onnx", "├─ <weights name>.pt", "├─ config.yaml", "└─ names.txt"],
        "quantize": ["<output_dir> <onnx_path> [--mode fp16 | int8_static | int8_dynamic] [--per-channel] [--reduce-range]", "output_dir", "├─ export", "│  └─ <weights name>_<size>.onnx", "├─ config.yaml", "└─ names.txt"],
        "inference": ["<output_dir> <onnx_path> <image_path>", "output_dir", "├─ export", "│  └─ <weights name>_<size>.onnx", "├─ config.yaml", "└─ names.txt"]
    }
}


class CalibrationImages:
    """Validation images prepared as the input of an onnx model, read again at every pass."""

    def __init__(self, paths: list[Path], reader: Reader, image_size: tuple[int, int] | None) -> None:
        """Initialize the images.

        Args:
            paths: image files.
            reader: config of the training.
            image_size: (width, height) of a fixed size onnx, None for a dynamic onnx.
        """
        self.paths = paths
        self.reader = reader
        self.image_size = image_size

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.paths)

    def __iter__(self):
        """Yield the onnx input of each image."""
        for path in self.paths:
            yield prepare_input(ImageFile(path).read(), self.reader, self.image_size)[1]


def exit_with_usage(command: str, error: str | None = None) -> NoReturn:
    """Exit with the usage and the expected directory structure.

    Args:
        command: subcommand whose usage is printed.
        error: error message printed first, None for no message. Defaults to None.
    """
    usage, *tree = CONFIG["usage"][command]
    lines = [error, ""] if error else []
    lines += [f"usage: uv run python -m engine.onnx {command} {usage}", "", *tree]
    raise SystemExit("\n".join(lines))


def check_files(command: str, paths: list[Path]) -> None:
    """Exit with the usage when a file is missing.

    Args:
        command: subcommand whose usage is printed.
        paths: files that must exist.
    """
    missing = [path for path in paths if not path.exists()]

    if missing:
        exit_with_usage(command, f"no such file: {', '.join(str(path) for path in missing)}")


def prepare_input(image: np.ndarray, reader: Reader, image_size: tuple[int, int] | None) -> tuple[np.ndarray, np.ndarray]:
    """Resize a BGR image like the training does and convert it to the onnx input.

    Args:
        image: BGR image.
        reader: config of the training.
        image_size: (width, height) of a fixed size onnx, None for a dynamic onnx.

    Returns:
        Resized BGR image, and its RGB pixel values in [0, 255] as float32 of shape (1, 3, height, width).
    """
    common = reader.settings(CommonSettings, "common")

    # the fixed size takes the letterbox of the validation, the dynamic size the resize of predict
    if image_size is None:
        blocks = reader.settings(PredictSettings, "predict").transforms
        transform_size = tuple(common.image_size)
    else:
        blocks = reader.settings(TrainSettings, "train").val_transforms
        transform_size = image_size

    # the transforms of the config without the last Normalize, which is inside the onnx
    transform = Compose.build(blocks, transform_size, tuple(common.mean), tuple(common.std))
    resize = Compose(transform.transforms[:-1])
    empty = np.zeros((0, 5), np.float32)
    resized = resize([(image, empty, empty)]).images[0]

    # bgr to rgb, (1, 3, height, width)
    rgb = resized[:, :, ::-1].transpose(2, 0, 1)
    images = np.ascontiguousarray(rgb[None], dtype=np.float32)
    return resized, images


def load_wrapper(reader: Reader, num_classes: int, weights_path: Path) -> ExportWrapper:
    """Build the model of a config with its trained weights, wrapped for the export.

    Args:
        reader: config of the training.
        num_classes: number of object classes.
        weights_path: weights saved by engine.train.

    Returns:
        Wrapper with the normalization of the config inside.
    """
    common = reader.settings(CommonSettings, "common")
    detector = Builder().build(reader.config["model"], num_classes)
    detector.load_state_dict(Checkpoint(weights_path).load())
    return ExportWrapper(detector, tuple(common.mean), tuple(common.std))


def find_weights(output: OutputDirectory, onnx_path: Path, command: str) -> Path:
    """Find the weights an onnx file was exported from, by its name <weights name>_<size>.onnx.

    Args:
        output: output directory of the training.
        onnx_path: onnx file of the export.
        command: subcommand whose usage is printed on an error.

    Returns:
        Weights file in the output directory.
    """
    name = next((name for name in CONFIG["weights"] if onnx_path.stem.startswith(Path(name).stem)), None)

    if name is None or not (output.path / name).is_file():
        exit_with_usage(command, f"the weights of {onnx_path.name} are not in {output.path}, the file name must start with one of {', '.join(CONFIG['weights'])}")

    return output.path / name


def export_onnx(args: argparse.Namespace) -> None:
    """Export the best models of a training to onnx with the raw head outputs, saved in <output_dir>/export/."""
    output = OutputDirectory(args.output_dir)

    if args.image_size and args.dynamic:
        exit_with_usage("export", "--image-size is the fixed input size, it cannot go with --dynamic")

    if args.image_size and min(args.image_size) < 1:
        exit_with_usage("export", f"--image-size must be positive, got {args.image_size}")

    check_files("export", [output.config, output.names, *[output.path / name for name in args.weights]])

    # read the training
    reader = Reader(output.config)
    names = output.names.read_text().splitlines()
    image_size = tuple(args.image_size or reader.settings(CommonSettings, "common").image_size)
    width, height = image_size
    size_name = "dynamic" if args.dynamic else f"{width}x{height}"
    saved = []

    # export each best model
    for weights_name in args.weights:
        wrapper = load_wrapper(reader, len(names), output.path / weights_name)
        path = output.export / f"{Path(weights_name).stem}_{size_name}.onnx"
        Exporter(wrapper).export(path, image_size, args.dynamic, args.opset, args.simplify)
        saved.append(path.name)

    # print the summary
    with torch.no_grad():
        output_names = list(wrapper.outputs(torch.zeros(1, 3, height, width)))

    input_shape = "(batch, 3, height, width)" if args.dynamic else f"(1, 3, {height}, {width})"
    simplified = ", simplified" if args.simplify else ""
    rows = [("input", f"images  RGB [0, 255]  {input_shape}"), ("outputs", ", ".join(output_names)), ("opset", f"{args.opset}{simplified}")]
    print(Tree(f"MyDets onnx export: {output.path.name}", [("onnx", rows)]))
    print(f"\nSaved: {output.export} ({', '.join(saved)})")


def format_outputs(comparison: dict[str, VerifyOutput]) -> list[tuple[str, str]]:
    """Format the diff, the failed values and allclose of each output as rows of a tree."""
    rows = []

    for name, c in comparison.items():
        if c.max_diff == float("inf"):
            rows.append((name, f"FAIL  onnx shape {list(c.shape)} differs from torch"))
            continue

        status = "ok  " if not c.failures and c.allclose else "FAIL"
        ratio = len(c.failures) / max(c.total, 1)
        diffs = f"max diff {c.max_diff:.2e}  mean diff {c.mean_diff:.2e}"
        failed = f"failed {len(c.failures)}/{c.total} ({ratio:.2%})"
        rows.append((name, f"{status}  {diffs}  {failed}  allclose {c.allclose}  {list(c.shape)}"))

    return rows


def draw_comparison(drawer: Drawer, image: np.ndarray, torch_detections: Detections, onnx_detections: Detections) -> np.ndarray:
    """Draw the torch and the onnx detections side by side, each labeled."""
    panels = []

    for label, detections in [("PyTorch", torch_detections), ("ONNX", onnx_detections)]:
        panel = drawer.draw(image, detections)
        cv2.putText(panel, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(panel)

    return np.hstack(panels)


def verify_onnx(args: argparse.Namespace) -> None:
    """Compare an onnx export with its torch model on an image, the raw outputs and the decoded boxes."""
    output = OutputDirectory(args.output_dir)
    check_files("verify", [output.config, output.names, args.onnx_path, args.image_path])

    # read the training
    reader = Reader(output.config)
    names = output.names.read_text().splitlines()
    score_threshold = reader.settings(PredictSettings, "predict").score_threshold

    # load both models
    onnx_model = Inference(args.onnx_path)
    weights_path = find_weights(output, args.onnx_path, "verify")
    wrapper = load_wrapper(reader, len(names), weights_path)

    # run both on the same input and compare the raw outputs
    resized, images = prepare_input(ImageFile(args.image_path).read(), reader, onnx_model.image_size)
    comparison = Verifier(wrapper, onnx_model).compare(images)

    with torch.no_grad():
        torch_outputs = wrapper.outputs(torch.from_numpy(images))

    onnx_outputs = onnx_model.run(images)

    # decode both with the head and draw them side by side
    head = wrapper.detector.head
    torch_detections, onnx_detections = head.decode(torch_outputs)[0], head.decode(onnx_outputs)[0]
    drawn = draw_comparison(Drawer(names, score_threshold), resized, torch_detections, onnx_detections)
    out_path = output.export / f"{args.image_path.stem}_{args.onnx_path.stem}_verify.jpg"
    ImageFile(out_path).save(drawn)

    # print the comparison
    size_kind = "dynamic" if onnx_model.image_size is None else "fixed"
    torch_boxes = int((torch_detections.scores >= score_threshold).sum())
    onnx_boxes = int((onnx_detections.scores >= score_threshold).sum())
    box_rows = [
        ("input", f"{images.shape[3]}x{images.shape[2]}, {size_kind} onnx"),
        ("PyTorch", f"{torch_boxes} above {score_threshold}"),
        ("ONNX", f"{onnx_boxes} above {score_threshold}")
    ]
    title = f"MyDets onnx verify: {args.onnx_path.name}, {weights_path.name}"
    print(Tree(title, [("raw outputs", format_outputs(comparison)), ("boxes", box_rows)]))
    failures = [f"{name}{list(index)}: torch={a:.8f}, onnx={b:.8f}, diff={diff:.8f}, tolerance={tolerance:.8f}" for name, c in comparison.items() for index, a, b, diff, tolerance in c.failures]

    if failures:
        print("\nvalues outside the tolerance")
        print("\n".join(failures))

    # opencv-python-headless has no window, so matplotlib shows it
    if args.visualize:
        plt.figure(args.onnx_path.name)
        plt.imshow(drawn[:, :, ::-1])
        plt.axis("off")
        plt.show()

    if any(c.failures or not c.allclose for c in comparison.values()):
        raise SystemExit(f"\nSaved, but onnx does not match torch: {out_path}")

    print(f"\nSaved: {out_path}")


def find_calibration_images(reader: Reader) -> list[Path]:
    """Pick the random validation images of the dataset in the config.

    Args:
        reader: config of the training.

    Returns:
        Sorted paths of at most CONFIG["calibration_samples"] images.
    """
    image_dir = Path(reader.settings(TrainSettings, "train").dataset_dir) / "val" / "images"

    if not image_dir.is_dir():
        exit_with_usage("quantize", f"no such directory: {image_dir}")

    paths = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)

    if not paths:
        exit_with_usage("quantize", f"no supported images in {image_dir}")

    return sorted(random.Random(CONFIG["calibration_seed"]).sample(paths, min(CONFIG["calibration_samples"], len(paths))))


def quantize_onnx(args: argparse.Namespace) -> None:
    """Convert an onnx export to fp16 or int8 and save it in the export directory."""
    output = OutputDirectory(args.output_dir)
    check_files("quantize", [output.config, output.names, args.onnx_path])
    precision, method = CONFIG["modes"][args.mode]
    output_path = output.export / f"{args.onnx_path.stem}_{args.mode}.onnx"
    quantizer = Quantizer(args.per_channel, args.reduce_range)

    # convert
    start = time.perf_counter()

    if args.mode == "fp16":
        quantizer.fp16(args.onnx_path, output_path)
    elif args.mode == "int8_dynamic":
        quantizer.int8_dynamic(args.onnx_path, output_path)
    else:
        reader = Reader(output.config)
        paths = find_calibration_images(reader)
        images = CalibrationImages(paths, reader, Inference(args.onnx_path).image_size)
        quantizer.int8_static(args.onnx_path, output_path, Progress(images, "calibration"))

    elapsed = time.perf_counter() - start

    # print the summary
    before, after = args.onnx_path.stat().st_size, output_path.stat().st_size
    rows = [("mode", method), ("precision", precision), ("size", f"{before / 2 ** 20:.2f} MB -> {after / 2 ** 20:.2f} MB ({after / before:.2%})")]

    if args.mode == "int8_static":
        rows.append(("calibration", f"{len(paths)} validation images, minmax"))

    if args.mode != "fp16":
        rows += [("per-channel", str(args.per_channel)), ("reduce-range", str(args.reduce_range))]

    print(Tree(f"MyDets ONNX conversion: {args.onnx_path.name}", [("conversion", rows)]))
    print(f"\nElapsed: {elapsed:.1f}s")
    print(f"\nSaved: {output_path}")


def inference_onnx(args: argparse.Namespace) -> None:
    """Detect the objects of an image with an onnx export on onnxruntime, decoded by the head of the config."""
    output = OutputDirectory(args.output_dir)
    check_files("inference", [output.config, output.names, args.onnx_path, args.image_path])

    # read the training
    reader = Reader(output.config)
    names = output.names.read_text().splitlines()
    score_threshold = reader.settings(PredictSettings, "predict").score_threshold

    # run the onnx and decode its raw outputs, with a head that takes no weights
    onnx_model = Inference(args.onnx_path)
    head = Builder().build(reader.config["model"], len(names)).head.eval()
    resized, images = prepare_input(ImageFile(args.image_path).read(), reader, onnx_model.image_size)
    detections = head.decode(onnx_model.run(images))[0]

    # draw and save
    drawn = Drawer(names, score_threshold).draw(resized, detections)
    out_path = output.export / f"{args.image_path.stem}_{args.onnx_path.stem}_inference.jpg"
    ImageFile(out_path).save(drawn)

    # print the summary
    size_kind = "dynamic" if onnx_model.image_size is None else "fixed"
    boxes = int((detections.scores >= score_threshold).sum())
    rows = [("input", f"{images.shape[3]}x{images.shape[2]}, {size_kind} onnx"), ("boxes", f"{boxes} above {score_threshold}")]
    print(Tree(f"MyDets onnx inference: {args.onnx_path.name}", [(args.image_path.name, rows)]))
    print(f"\nSaved: {out_path}")


def main():
    """Export a trained model to onnx, verify it against torch, quantize it or run it.

    Usage: uv run python -m engine.onnx export | verify | quantize | inference <arguments>
    Saved in <output_dir>/export/.
    """
    # read the arguments, which differ for each subcommand
    parser = argparse.ArgumentParser(description="Export a trained model to onnx, verify it against torch, quantize it or run it.")
    commands = parser.add_subparsers(dest="command", required=True)
    output_help = "output directory of engine.train, such as runs/<config name>"
    onnx_help = "onnx file of the export command"

    export = commands.add_parser("export", help="save the best models as onnx")
    export.add_argument("output_dir", type=Path, help=output_help)
    export.add_argument(
        "--weights", nargs="+", choices=CONFIG["weights"], default=CONFIG["weights"],
        help="weights to export"
    )
    export.add_argument(
        "--image-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
        help="fixed input size, the image_size of the config by default"
    )
    export.add_argument("--dynamic", action="store_true", help="dynamic batch size and input size instead of a fixed input size")
    export.add_argument("--opset", type=int, default=CONFIG["opset"], help="onnx opset version")
    export.add_argument("--simplify", action="store_true", help="simplify the graph with onnxsim")

    verify = commands.add_parser("verify", help="compare an onnx with its torch model on an image")
    verify.add_argument("output_dir", type=Path, help=output_help)
    verify.add_argument("onnx_path", type=Path, help=onnx_help)
    verify.add_argument("image_path", type=Path, help="image to compare on")
    verify.add_argument("--visualize", action="store_true", help="show the drawn comparison in a window")

    quantize = commands.add_parser("quantize", help="convert an onnx to fp16 or int8")
    quantize.add_argument("output_dir", type=Path, help=output_help)
    quantize.add_argument("onnx_path", type=Path, help=onnx_help)
    quantize.add_argument("--mode", choices=list(CONFIG["modes"]), default=CONFIG["mode"], help="fp16, int8_static or int8_dynamic")
    quantize.add_argument("--per-channel", action="store_true", help="quantize weights per channel")
    quantize.add_argument("--reduce-range", action="store_true", help="use the reduced quantization range")

    inference = commands.add_parser("inference", help="detect the objects of an image with an onnx")
    inference.add_argument("output_dir", type=Path, help=output_help)
    inference.add_argument("onnx_path", type=Path, help=onnx_help)
    inference.add_argument("image_path", type=Path, help="image to detect the objects of")

    args = parser.parse_args()
    {"export": export_onnx, "verify": verify_onnx, "quantize": quantize_onnx, "inference": inference_onnx}[args.command](args)


if __name__ == "__main__":
    main()
