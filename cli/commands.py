from datetime import timedelta
from pathlib import Path
import codecs
import csv
import json
import time

from engine.common.output import OutputDirectory
from engine.common.tree import Tree
from supervisor.process import CONFIG as PROCESS_CONFIG, Datasets, Devices, Exports, Predictions, Processes, Reports, Trainings
from supervisor.schedule import Schedules

CONFIG = {
    "log_interval": 0.5,
    "log_lines": 30
}


def start_training(name: str, device: str | None = None) -> None:
    """Start the training of a config in the background.

    Args:
        name: config name.
        device: device to train on. None for the default of the engine.
    """
    Trainings().start(name, device)
    print(f"Started: {name}")


def stop_training(name: str) -> None:
    """Stop a training, which resumes from its last.pt when it starts again.

    Args:
        name: config name.
    """
    Trainings().stop(name)
    print(f"Stopped: {name}")


def delete_training(name: str) -> None:
    """Delete the output of a training, which can not be undone.

    Args:
        name: config name.
    """
    Trainings().delete(name)
    print(f"Deleted: {name}")


def list_trainings() -> None:
    """Print every training with its state, device, finished epochs, progress, best mAP and time."""
    infos = Trainings().list()

    if not infos:
        print("No trainings.")
        return

    sections = []

    for info in infos:
        output = OutputDirectory(Path(PROCESS_CONFIG["runs_dir"]) / info.name)
        status = json.loads(output.status.read_text(encoding="utf-8")) if output.status.exists() else None

        history = []

        if output.log.exists():
            with output.log.open(encoding="utf-8", newline="") as file:
                history = list(csv.DictReader(file))

        rows = [("state", info.state), ("device", info.device or "-")]

        if status and "epochs" in status["values"]:
            rows.append(("finished", f"{len(history)}/{status['values']['epochs']} epochs"))

        if info.state == "training" and status and "epoch" in status["values"]:
            values = status["values"]
            step = f", step {values['step']}/{values['steps']}" if "step" in values else ""
            rows.append(("progress", f"{status['state']} epoch {values['epoch']}/{values['epochs']}{step}"))

        if history:
            best = max(history, key=lambda row: float(row["map50_95"]))
            seconds = sum(float(row["time"]) for row in history)
            rows += [("best map50_95", f"{float(best['map50_95']):.3f} (epoch {best['epoch']})"), ("time", str(timedelta(seconds=round(seconds))))]

        sections.append((info.name, rows))

    print(Tree("Trainings", sections))


def show_log(name: str) -> None:
    """Print the last output of a process, and keep printing what it writes until it ends or Ctrl+C closes the view.

    Args:
        name: process name, such as a config name for a training, schedule.<name> for a schedule or predict.<name> for a prediction.
    """
    path = Path(PROCESS_CONFIG["processes_dir"]) / f"{name}.log"

    if Path(name).name != name or not path.exists():
        raise ValueError(f"no output of {name}")

    # start from the last lines
    lines = path.read_bytes().removesuffix(b"\n").rsplit(b"\n", CONFIG["log_lines"])
    position = len(lines[0]) + 1 if len(lines) > CONFIG["log_lines"] else 0
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    try:
        while True:
            # the state is read before the file, so that the last output is not missed
            running = any(info.name == name and info.running for info in Processes().list())

            with path.open("rb") as file:
                file.seek(position)
                data = file.read()

            position += len(data)
            print(decoder.decode(data, final=not running), end="", flush=True)

            if not running:
                return

            time.sleep(CONFIG["log_interval"])
    except KeyboardInterrupt:
        print(f"\nClosed the view, {name} goes on.")


def save_schedule(name: str, devices: list[str], configs: list[str]) -> None:
    """Create or change a schedule, also while it runs.

    Args:
        name: schedule name.
        devices: devices to train on, one training on each.
        configs: config names in the order they are trained.
    """
    Schedules().save(name, devices, configs)
    print(f"Saved: {name}")


def start_schedule(name: str) -> None:
    """Start a schedule in the background.

    Args:
        name: schedule name.
    """
    Schedules().start(name)
    print(f"Started: {name}")


def stop_schedule(name: str) -> None:
    """Stop a schedule and the trainings it started.

    Args:
        name: schedule name.
    """
    Schedules().stop(name)
    print(f"Stopped: {name}")


def delete_schedule(name: str) -> None:
    """Delete a schedule, whose trainings stay.

    Args:
        name: schedule name.
    """
    Schedules().delete(name)
    print(f"Deleted: {name}")


def list_schedules() -> None:
    """Print every schedule with its devices and the state of each training."""
    infos = Schedules().list()

    if not infos:
        print("No schedules.")
        return

    sections = [(f"{info.name} ({'running' if info.running else 'stopped'})", [("devices", ", ".join(info.devices)), *zip(info.configs, info.states)]) for info in infos]
    print(Tree("Schedules", sections))


def list_devices() -> None:
    """Print the devices of this machine and the process that uses each."""
    devices = Devices()
    busy = devices.busy()
    rows = [(device, "free") for device in devices.available()] + [(device, f"used by {name}") for device, name in busy.items()]
    print(Tree("Devices", [("devices", rows)]))


def predict(name: str, input_path: str, weights: list[str] | None = None, num_images: int | None = None, seed: int | None = None, score_threshold: float | None = None, device: str | None = None) -> None:
    """Draw the detections of a finished training with engine.predict, and print its output until it ends.

    Args:
        name: config name of the training.
        input_path: image, or folder to pick random images from.
        weights: weights to draw with. None for the default of the engine.
        num_images: number of random images in the grid. None for the default of the engine.
        seed: seed of the random images. None for the default of the engine.
        score_threshold: minimum score of the drawn boxes. None for the default of the engine.
        device: device to run on, refused while another process uses it. None for the default of the engine.
    """
    Predictions().start(name, input_path, weights, num_images, seed, score_threshold, device)
    show_log(f"predict.{name}")


def report(name: str, device: str | None = None) -> None:
    """Summarize a training with engine.report, and print its output until it ends.

    Args:
        name: config name of the training.
        device: device to measure the inference on, refused while another process uses it. None for the default of the engine.
    """
    Reports().start(name, device)
    show_log(f"report.{name}")


def export_onnx(name: str, weights: list[str] | None = None, image_size: list[int] | None = None, dynamic: bool = False, opset: int | None = None, simplify: bool = False) -> None:
    """Export the best models of a training to onnx with engine.onnx export, and print its output until it ends.

    Args:
        name: config name of the training.
        weights: weights to export. None for the default of the engine.
        image_size: fixed input size as (width, height). None for the image_size of the config.
        dynamic: whether the batch size and the input size are dynamic. Defaults to False.
        opset: onnx opset version. None for the default of the engine.
        simplify: whether to simplify the graph with onnxsim. Defaults to False.
    """
    Exports().export(name, weights, image_size, dynamic, opset, simplify)
    show_log(f"onnx.{name}")


def verify_onnx(name: str, onnx_name: str, image_path: str, visualize: bool = False) -> None:
    """Compare an onnx model with its torch model with engine.onnx verify, and print its output until it ends.

    Args:
        name: config name of the training.
        onnx_name: onnx file in the export folder of the training, such as best_map_320x320.onnx.
        image_path: image to compare on.
        visualize: whether to show the drawn comparison in a window. Defaults to False.
    """
    Exports().verify(name, onnx_name, image_path, visualize)
    show_log(f"onnx.{name}")


def quantize_onnx(name: str, onnx_name: str, mode: str | None = None, per_channel: bool = False, reduce_range: bool = False) -> None:
    """Quantize an onnx model with engine.onnx quantize, and print its output until it ends.

    Args:
        name: config name of the training.
        onnx_name: onnx file in the export folder of the training, such as best_map_320x320.onnx.
        mode: fp16, int8_static or int8_dynamic. None for the default of the engine.
        per_channel: whether to quantize the weights per channel. Defaults to False.
        reduce_range: whether to use the reduced quantization range. Defaults to False.
    """
    Exports().quantize(name, onnx_name, mode, per_channel, reduce_range)
    show_log(f"onnx.{name}")


def run_onnx(name: str, onnx_name: str, image_path: str) -> None:
    """Detect the objects of an image with an onnx model with engine.onnx inference, and print its output until it ends.

    Args:
        name: config name of the training.
        onnx_name: onnx file in the export folder of the training, such as best_map_320x320.onnx.
        image_path: image to detect the objects of.
    """
    Exports().run(name, onnx_name, image_path)
    show_log(f"onnx.{name}")


def list_datasets() -> None:
    """Print every dataset in the data directory and every one that can be downloaded, with its state."""
    sections = []

    for info in Datasets().list():
        sections.append((info.name, [("state", info.state), ("source", "yes" if info.downloadable else "no"), ("path", info.path.as_posix())]))

    print(Tree("Datasets", sections))


def download_dataset(name: str, long_side: int | None = None) -> None:
    """Start downloading a dataset with engine.dataset in the background.

    Args:
        name: dataset name of engine.dataset, saved as <data_dir>/<name>.
        long_side: shrink the images whose long side is longer than this, in pixels. None to keep them as they are.
    """
    Datasets().download(name, long_side)
    print(f"Started: dataset.download.{name}")


def show_download(name: str) -> None:
    """Print the last output of the download of a dataset, and keep printing what it writes until it ends or Ctrl+C closes the view.

    Args:
        name: dataset name.
    """
    show_log(f"dataset.download.{name}")


def stop_download(name: str) -> None:
    """Stop the download of a dataset, which skips what it already saved when it starts again.

    Args:
        name: dataset name.
    """
    Datasets().stop(name)
    print(f"Stopped: dataset.download.{name}")


def summarize_dataset(name: str) -> None:
    """Summarize a dataset with engine.dataset, and print its output until it ends.

    Args:
        name: dataset name, its directory in the data directory.
    """
    Datasets().summarize(name)
    show_log(f"dataset.summary.{name}")


def draw_dataset(name: str, split: str, out_file: str, image: str | None = None, num_images: int | None = None, seed: int | None = None) -> None:
    """Draw one image of a dataset with its boxes, or random images in a grid, with engine.dataset, and print its output until it ends.

    Args:
        name: dataset name, its directory in the data directory.
        split: split directory name, such as train.
        out_file: image file to write.
        image: file name of the image without the suffix. None for random images.
        num_images: number of random images in the grid. None for the default of the engine.
        seed: seed of the random images. None for the default of the engine.
    """
    Datasets().draw(name, split, out_file, image, num_images, seed)
    show_log(f"dataset.draw.{name}")
