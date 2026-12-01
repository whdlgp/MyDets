from pathlib import Path
import codecs
import json
import time

from engine.common.tree import Tree
from supervisor.process import CONFIG as PROCESS_CONFIG, Devices, Processes, Trainings
from supervisor.schedule import Schedules

CONFIG = {
    "log_interval": 0.5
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


def list_trainings() -> None:
    """Print every training with its state, device and progress."""
    infos = Trainings().list()

    if not infos:
        print("No trainings.")
        return

    sections = []

    for info in infos:
        status_path = Path(PROCESS_CONFIG["runs_dir"]) / info.name / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else None
        rows = [("state", info.state), ("device", info.device or "-")]

        # the engine publishes the epoch while it trains
        if info.state == "training" and status and "epoch" in status["values"]:
            rows.append(("progress", f"{status['state']} epoch {status['values']['epoch']}/{status['values']['epochs']}"))

        sections.append((info.name, rows))

    print(Tree("Trainings", sections))


def show_log(name: str) -> None:
    """Print the output of a process, and keep printing what it writes until it ends.

    Args:
        name: process name, such as a config name for a training, schedule.<name> for a schedule or predict.<name> for a prediction.
    """
    path = Path(PROCESS_CONFIG["processes_dir"]) / f"{name}.log"

    if Path(name).name != name or not path.exists():
        raise ValueError(f"no output of {name}")

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    position = 0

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


def predict(name: str, input_path: str, weights: list[str] | None = None, num_images: int | None = None, seed: int | None = None, device: str | None = None) -> None:
    """Draw the detections of a finished training with engine.predict, and print its output until it ends.

    Args:
        name: config name of the training.
        input_path: image, or folder to pick random images from.
        weights: weights to draw with. None for the default of the engine.
        num_images: number of random images in the grid. None for the default of the engine.
        seed: seed of the random images. None for the default of the engine.
        device: device to run on, refused while another process uses it. None for the default of the engine.
    """
    options = [*option("--weights", weights), *option("--num-images", num_images), *option("--seed", seed)]
    Processes().start(f"predict.{name}", ["-m", "engine.predict", run_dir(name), input_path, *options], device)
    show_log(f"predict.{name}")


def report(name: str) -> None:
    """Summarize a training with engine.report, and print its output until it ends.

    Args:
        name: config name of the training.
    """
    Processes().start(f"report.{name}", ["-m", "engine.report", run_dir(name)])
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
    options = [*option("--weights", weights), *option("--image-size", image_size), *option("--dynamic", dynamic), *option("--opset", opset), *option("--simplify", simplify)]
    Processes().start(f"onnx.{name}", ["-m", "engine.onnx", "export", run_dir(name), *options])
    show_log(f"onnx.{name}")


def verify_onnx(name: str, onnx_path: str, image_path: str, visualize: bool = False) -> None:
    """Compare an onnx model with its torch model with engine.onnx verify, and print its output until it ends.

    Args:
        name: config name of the training.
        onnx_path: onnx file of export_onnx.
        image_path: image to compare on.
        visualize: whether to show the drawn comparison in a window. Defaults to False.
    """
    Processes().start(f"onnx.{name}", ["-m", "engine.onnx", "verify", run_dir(name), onnx_path, image_path, *option("--visualize", visualize)])
    show_log(f"onnx.{name}")


def quantize_onnx(name: str, onnx_path: str, mode: str | None = None, per_channel: bool = False, reduce_range: bool = False) -> None:
    """Quantize an onnx model with engine.onnx quantize, and print its output until it ends.

    Args:
        name: config name of the training.
        onnx_path: onnx file of export_onnx.
        mode: fp16, int8_static or int8_dynamic. None for the default of the engine.
        per_channel: whether to quantize the weights per channel. Defaults to False.
        reduce_range: whether to use the reduced quantization range. Defaults to False.
    """
    options = [*option("--mode", mode), *option("--per-channel", per_channel), *option("--reduce-range", reduce_range)]
    Processes().start(f"onnx.{name}", ["-m", "engine.onnx", "quantize", run_dir(name), onnx_path, *options])
    show_log(f"onnx.{name}")


def run_onnx(name: str, onnx_path: str, image_path: str) -> None:
    """Detect the objects of an image with an onnx model with engine.onnx inference, and print its output until it ends.

    Args:
        name: config name of the training.
        onnx_path: onnx file of export_onnx.
        image_path: image to detect the objects of.
    """
    Processes().start(f"onnx.{name}", ["-m", "engine.onnx", "inference", run_dir(name), onnx_path, image_path])
    show_log(f"onnx.{name}")


def run_dir(name: str) -> str:
    """Return the output directory of a training, refusing a training without one."""
    path = Path(PROCESS_CONFIG["runs_dir"]) / name

    if Path(name).name != name or not path.is_dir():
        raise ValueError(f"no training {name} in {PROCESS_CONFIG['runs_dir']}")

    return str(path)


def option(flag: str, value: object) -> list[str]:
    """Return a command line option, empty when the value is not given or False, only the flag when it is True."""
    if value is None or value is False:
        return []

    if value is True:
        return [flag]

    return [flag, *map(str, value)] if isinstance(value, list) else [flag, str(value)]

