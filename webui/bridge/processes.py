from functools import cache
from pathlib import Path
import os
import re
import subprocess
import sys

from shared.output_directory import OutputDirectory


@cache
def list_devices() -> list[tuple[str, str]]:
    """List the devices as (name, description), asked once in a short process so that the server never opens a gpu."""
    completed = subprocess.run([sys.executable, "-m", "runtools.devices"], capture_output=True, text=True, check=True)
    return [tuple(line.split("\t")) for line in completed.stdout.strip().splitlines()]


def read_console(console_path: Path, num_lines: int) -> list[str]:
    """Read the last lines of a console file as a terminal shows them, each line after its last carriage return."""
    if not console_path.exists():
        return []

    with console_path.open(encoding="utf-8", errors="replace", newline="") as f:
        text = f.read()

    # windows ends printed lines with \r\n, which must not be taken for the carriage return of a progress bar
    lines = [line.split("\r")[-1] for line in text.replace("\r\n", "\n").split("\n")]

    return [line for line in lines if line.strip()][-num_lines:]


def parse_step(lines: list[str]) -> tuple[int, int] | None:
    """Find the step and the steps of the last train progress bar in the console lines."""
    for line in reversed(lines):
        match = re.search(r"train:.*?(\d+)/(\d+) \[", line)

        if match:
            return int(match[1]), int(match[2])

    return None


def parse_progress(lines: list[str]) -> float:
    """Find the epochs done, with the part of the running epoch, from the last progress bar in the console lines, 0 when there is none."""
    for line in reversed(lines):
        match = re.search(r"epoch (\d+)/\d+ (train|val):.*?(\d+)/(\d+) \[", line)

        if match:
            part = int(match[3]) / int(match[4]) if match[2] == "train" else 1.0
            return int(match[1]) - 1 + part

    return 0.0


def predict_images(output_dir: Path, input_path: Path, weights: list[str], num_images: int, seed: int, device: str) -> list[Path]:
    """Run predict.py on an image or a folder and wait for it.

    Args:
        output_dir: output directory with the best weights.
        input_path: image, or folder to pick random images from.
        weights: weights files to draw with.
        num_images: number of random images in the grid.
        seed: seed of the random images.
        device: device to run on, refused when a running training uses it.

    Returns:
        Images saved in the predict folder, one per weights file.
    """
    arguments = ["-m", "tasks.predict", str(output_dir), str(input_path), "--weights", *weights, "--num-images", str(num_images), "--seed", str(seed), "--device", device]
    completed = subprocess.run([sys.executable, *arguments], capture_output=True, text=True, encoding="utf-8", errors="replace")

    if completed.returncode != 0:
        lines = (completed.stderr or completed.stdout).strip().splitlines()
        raise RuntimeError(lines[-1] if lines else f"predict.py exited with {completed.returncode}")

    stem = input_path.stem if input_path.is_file() else "grid"
    return [OutputDirectory(output_dir).predict / f"{stem}_{Path(name).stem}.jpg" for name in weights]


def make_report(output_dir: Path) -> Path:
    """Run report.py and wait for it, returning report.txt."""
    completed = subprocess.run([sys.executable, "-m", "tasks.report", str(output_dir)], capture_output=True, text=True, encoding="utf-8", errors="replace")

    if completed.returncode != 0:
        lines = (completed.stderr or completed.stdout).strip().splitlines()
        raise RuntimeError(lines[-1] if lines else f"report.py exited with {completed.returncode}")

    return OutputDirectory(output_dir).report


def run_script(arguments: list[str]) -> tuple[bool, str]:
    """Run a python script of the project and wait for it.

    Args:
        arguments: script and its arguments.

    Returns:
        Whether it exited without an error, and its output.
    """
    environment = {**os.environ, "PYTHONWARNINGS": "ignore", "PYTHONIOENCODING": "utf-8"}
    completed = subprocess.run([sys.executable, *arguments], capture_output=True, text=True, encoding="utf-8", errors="replace", env=environment)
    output = (completed.stdout + completed.stderr).strip()
    return completed.returncode == 0, output


def export_onnx(output_dir: Path, weights: str, image_size: tuple[int, int] | None, opset: int, simplify: bool) -> tuple[bool, str]:
    """Run onnxtools/export.py on one weights file and wait for it.

    Args:
        output_dir: output directory with the best weights.
        weights: weights file to export.
        image_size: (width, height) of a fixed input size, None for a dynamic one.
        opset: onnx opset version.
        simplify: simplify the graph with onnxsim.

    Returns:
        Whether it exited without an error, and its output.
    """
    size = ["--image-size", *map(str, image_size)] if image_size else ["--dynamic"]
    arguments = ["-m", "onnxtools.export", str(output_dir), "--weights", weights, *size, "--opset", str(opset)]
    return run_script(arguments + (["--simplify"] if simplify else []))


def quantize_onnx(output_dir: Path, onnx_path: Path, mode: str) -> tuple[bool, str]:
    """Run onnxtools/quantize.py on an exported file and wait for it.

    Args:
        output_dir: output directory of the training.
        onnx_path: onnx file in the export folder.
        mode: fp16, int8_static or int8_dynamic.

    Returns:
        Whether it exited without an error, and its output.
    """
    return run_script(["-m", "onnxtools.quantize", str(output_dir), str(onnx_path), "--mode", mode])


def run_onnx_tool(tool: str, output_dir: Path, onnx_path: Path, image_path: Path) -> tuple[bool, str, Path]:
    """Run onnxtools/verify.py or onnxtools/inference.py on an image and wait for it.

    Args:
        tool: verify or inference.
        output_dir: output directory of the training.
        onnx_path: onnx file in the export folder.
        image_path: image to run on.

    Returns:
        Whether it exited without an error, its output, and the image it saved.
    """
    succeeded, output = run_script(["-m", f"onnxtools.{tool}", str(output_dir), str(onnx_path), str(image_path)])
    saved = OutputDirectory(output_dir).export / f"{image_path.stem}_{onnx_path.stem}_{tool}.jpg"
    return succeeded, output, saved
