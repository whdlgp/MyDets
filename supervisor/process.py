from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json
import subprocess
import sys

import psutil

from engine.common.output import OutputDirectory

CONFIG = {
    "processes_dir": "processes",
    "configs_dir": "configs",
    "user_configs_dir": "configs/user",
    "runs_dir": "runs",
    "schedules_dir": "schedules",
    "create_time_tolerance": 1,
    "stop_timeout": 10
}


@dataclass
class ProcessInfo:
    """Process with a state file."""
    name: str
    running: bool
    command: list[str]
    device: str | None
    owner: str | None
    started: str
    console: Path


@dataclass
class TrainInfo:
    """Training with its state."""
    name: str
    state: str
    device: str | None


def is_running(record: dict) -> bool:
    """Tell whether the process of a state file still runs, which it does not when another process has taken its id."""
    try:
        process = psutil.Process(record["pid"])

        # on linux an ended child stays as a zombie until its parent ends
        return abs(process.create_time() - record["create_time"]) < CONFIG["create_time_tolerance"] and process.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


class Processes:
    """Python commands started in the background, with a state file of each."""

    def __init__(self) -> None:
        """Set the directory of <name>.json and <name>.log of each process, created by the first start."""
        self.root = Path(CONFIG["processes_dir"])

    def start(self, name: str, command: list[str], device: str | None = None, owner: str | None = None) -> None:
        """Start a python command detached from the terminal, and write its state file.

        Args:
            name: process name, which names its files.
            command: arguments of python, such as ["-m", "engine.train", "configs/a.yaml"].
            device: device that the command runs on, appended as --device. None for a command that needs no device.
            owner: name of the process that starts this one, such as schedule.night. None when a person starts it.
        """
        if name in ("", ".", "..") or Path(name).name != name:
            raise ValueError(f"invalid name {name!r}, expected a name without a path")

        infos = {info.name: info for info in self.list()}

        if name in infos and infos[name].running:
            raise ValueError(f"{name} is already running")

        users = [info.name for info in infos.values() if info.running and device and info.device == device]

        if users:
            raise ValueError(f"{device} is in use by {users[0]}")

        # the child writes at once, and in utf-8 also on windows
        arguments = [sys.executable, "-u", "-X", "utf8", *command, *(["--device", device] if device else [])]
        detach = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
        self.root.mkdir(parents=True, exist_ok=True)

        with (self.root / f"{name}.log").open("a+b") as console:
            # a run that ended in the middle of a line, such as a progress bar, gets a line break
            console.seek(max(console.seek(0, 2) - 1, 0))

            if console.read(1) not in (b"", b"\n"):
                console.write(b"\n")

            process = subprocess.Popen(arguments, stdin=subprocess.DEVNULL, stdout=console, stderr=subprocess.STDOUT, **detach)

        record = {
            "command": command,
            "device": device,
            "owner": owner,
            "pid": process.pid,
            "create_time": psutil.Process(process.pid).create_time(),
            "started": datetime.now().astimezone().isoformat(timespec="seconds")
        }

        # written in one step, so that a reader never sees half of it
        temp = self.root / f"{name}.tmp"
        temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temp.replace(self.root / f"{name}.json")

    def stop(self, name: str) -> None:
        """Stop a process if it runs, with its child processes such as data loader workers, and delete its state file.

        Args:
            name: process name.
        """
        path = self.root / f"{name}.json"

        if Path(name).name != name or not path.exists():
            raise ValueError(f"no process {name}")

        record = json.loads(path.read_text(encoding="utf-8"))

        if is_running(record):
            # list the children before they lose their parent
            processes = []

            with suppress(psutil.NoSuchProcess):
                parent = psutil.Process(record["pid"])
                processes = [parent, *parent.children(recursive=True)]

            for process in processes:
                with suppress(psutil.NoSuchProcess):
                    process.terminate()

            _, alive = psutil.wait_procs(processes, timeout=CONFIG["stop_timeout"])

            for process in alive:
                with suppress(psutil.NoSuchProcess):
                    process.kill()

        path.unlink()

    def list(self) -> list[ProcessInfo]:
        """List the processes with a state file, by name."""
        if not self.root.exists():
            return []

        infos = []

        for path in sorted(self.root.glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            infos.append(ProcessInfo(path.stem, is_running(record), record["command"], record["device"], record["owner"], record["started"], path.with_suffix(".log")))

        return infos


class Devices:
    """Devices and the processes that use them."""

    def __init__(self) -> None:
        """Set the processes whose devices are in use while they run."""
        self.processes = Processes()

    def busy(self) -> dict[str, str]:
        """Map the devices that running processes use to the name of the process."""
        return {info.device: info.name for info in self.processes.list() if info.running and info.device}

    def available(self) -> list[str]:
        """List the devices of this machine that no running process uses, such as cuda:0 or cpu."""
        busy = self.busy()
        return [name for name in self.list() if name not in busy]

    def list(self) -> list[str]:
        """List the devices of this machine, such as cuda:0 or cpu, the cuda devices first."""
        # torch is imported only here, since it is slow to import
        from engine.common.device import Device

        return [name for name, _ in Device.list_devices()]


class Trainings:
    """Trainings of the configs, as processes named after them."""

    def __init__(self) -> None:
        """Set the processes that the trainings run as and the directory of their outputs."""
        self.processes = Processes()
        self.runs_dir = Path(CONFIG["runs_dir"])

    def start(self, name: str, device: str | None = None, owner: str | None = None) -> None:
        """Start the training of a config, which resumes from its last.pt when there is one.

        Args:
            name: config name.
            device: device to train on. None for the default of the engine.
            owner: name of the process that starts the training, such as schedule.night. None when a person starts it.
        """
        config = find_config(name)

        # a trained config is not changed, so a new training needs a new config
        if self.state(name) == "done":
            raise ValueError(f"{name} is already done")

        self.processes.start(name, ["-m", "engine.train", str(config), "--runs-dir", str(self.runs_dir)], device, owner)

    def stop(self, name: str) -> None:
        """Stop a training, which keeps its last.pt to resume from, refusing one that a running schedule started.

        Args:
            name: config name.
        """
        infos = {info.name: info for info in self.processes.list()}
        info = infos.get(name)

        if info and info.running and info.owner in infos and infos[info.owner].running:
            raise ValueError(f"{name} belongs to {info.owner}, stop the schedule instead")

        self.processes.stop(name)

    def state(self, name: str) -> str:
        """Judge the state of a training from its state file and its output.

        Args:
            name: config name.

        Returns:
            training, done, failed when it ended by itself without a result, stopped when it has a last.pt, or new.
        """
        info = next((i for i in self.processes.list() if i.name == name), None)
        output = OutputDirectory(self.runs_dir / name)

        if info and info.running:
            return "training"

        if output.result.exists():
            return "done"

        # only stop deletes a state file, so one left behind means the training ended by itself
        if info:
            return "failed"

        return "stopped" if output.last.exists() else "new"

    def list(self) -> list[TrainInfo]:
        """List the trainings with their state, by name: the ones in the runs directory and the ones started that have no output yet."""
        infos = [info for info in self.processes.list() if info.command[:2] == ["-m", "engine.train"]]
        run_names = [path.name for path in self.runs_dir.iterdir() if path.is_dir()] if self.runs_dir.exists() else []
        names = sorted(set(run_names) | {info.name for info in infos})
        devices = {info.name: info.device for info in infos}

        return [TrainInfo(name, self.state(name), devices.get(name)) for name in names]


class Predictions:
    """Predictions of finished trainings with engine.predict, as processes named predict.<name>."""

    def start(self, name: str, input_path: str, weights: list[str] | None = None, num_images: int | None = None, seed: int | None = None, device: str | None = None) -> None:
        """Start drawing the detections of a training in the background.

        Args:
            name: config name of the training.
            input_path: image, or folder to pick random images from.
            weights: weights files of the training to draw with, such as best_map.pt. None for the default of the engine.
            num_images: number of random images in the grid. None for the default of the engine.
            seed: seed of the random images. None for the default of the engine.
            device: device to run on, refused while another process uses it. None for the default of the engine.
        """
        output = find_output(name)
        check_files(output.path, weights or [])
        options = [*option("--weights", weights), *option("--num-images", num_images), *option("--seed", seed)]
        Processes().start(f"predict.{name}", ["-m", "engine.predict", str(output.path), input_path, *options], device)


class Reports:
    """Reports of trainings with engine.report, as processes named report.<name>."""

    def start(self, name: str) -> None:
        """Start summarizing a training in the background.

        Args:
            name: config name of the training.
        """
        Processes().start(f"report.{name}", ["-m", "engine.report", str(find_output(name).path)])


class Datasets:
    """Downloads, summaries and drawings of datasets with engine.dataset, as processes named dataset.download.<name>, dataset.summary and dataset.draw."""

    def download(self, name: str, long_side: int | None = None) -> None:
        """Start downloading a dataset in the background.

        Args:
            name: dataset name of engine.dataset, which also names its directory under data.
            long_side: shrink the images whose long side is longer than this, in pixels. None to keep them as they are.
        """
        Processes().start(f"dataset.download.{name}", ["-m", "engine.dataset", "download", name, *option("--long-side", long_side)])

    def stop(self, name: str) -> None:
        """Stop the download of a dataset, which skips what it already saved when it starts again.

        Args:
            name: dataset name.
        """
        Processes().stop(f"dataset.download.{name}")

    def summarize(self, dataset_dir: str) -> None:
        """Start summarizing a dataset in the background.

        Args:
            dataset_dir: dataset directory with names.txt and the split directories.
        """
        Processes().start("dataset.summary", ["-m", "engine.dataset", "summary", dataset_dir])

    def draw(self, dataset_dir: str, split: str, out_file: str, image: str | None = None, num_images: int | None = None, seed: int | None = None) -> None:
        """Start drawing one image of a dataset with its boxes, or random images in a grid, in the background.

        Args:
            dataset_dir: dataset directory with names.txt and the split directories.
            split: split directory name, such as train.
            out_file: image file to write.
            image: file name of the image without the suffix. None for random images.
            num_images: number of random images in the grid. None for the default of the engine.
            seed: seed of the random images. None for the default of the engine.
        """
        options = [*option("--image", image), *option("--num-images", num_images), *option("--seed", seed)]
        Processes().start("dataset.draw", ["-m", "engine.dataset", "draw", dataset_dir, split, out_file, *options])


class Exports:
    """Onnx export, verify, quantize and inference of trainings with engine.onnx, as processes named onnx.<name>."""

    def export(self, name: str, weights: list[str] | None = None, image_size: list[int] | None = None, dynamic: bool = False, opset: int | None = None, simplify: bool = False) -> None:
        """Start exporting the best models of a training to onnx in the background.

        Args:
            name: config name of the training.
            weights: weights files of the training to export, such as best_map.pt. None for the default of the engine.
            image_size: fixed input size as (width, height). None for the image_size of the config.
            dynamic: whether the batch size and the input size are dynamic. Defaults to False.
            opset: onnx opset version. None for the default of the engine.
            simplify: whether to simplify the graph with onnxsim. Defaults to False.
        """
        output = find_output(name)
        check_files(output.path, weights or [])
        options = [*option("--weights", weights), *option("--image-size", image_size), *option("--dynamic", dynamic), *option("--opset", opset), *option("--simplify", simplify)]
        Processes().start(f"onnx.{name}", ["-m", "engine.onnx", "export", str(output.path), *options])

    def verify(self, name: str, onnx_name: str, image_path: str, visualize: bool = False) -> None:
        """Start comparing an onnx model with its torch model in the background.

        Args:
            name: config name of the training.
            onnx_name: onnx file in the export folder of the training, such as best_map_320x320.onnx.
            image_path: image to compare on.
            visualize: whether to show the drawn comparison in a window. Defaults to False.
        """
        output = find_output(name)
        check_files(output.export, [onnx_name])
        Processes().start(f"onnx.{name}", ["-m", "engine.onnx", "verify", str(output.path), str(output.export / onnx_name), image_path, *option("--visualize", visualize)])

    def quantize(self, name: str, onnx_name: str, mode: str | None = None, per_channel: bool = False, reduce_range: bool = False) -> None:
        """Start quantizing an onnx model in the background.

        Args:
            name: config name of the training.
            onnx_name: onnx file in the export folder of the training, such as best_map_320x320.onnx.
            mode: fp16, int8_static or int8_dynamic. None for the default of the engine.
            per_channel: whether to quantize the weights per channel. Defaults to False.
            reduce_range: whether to use the reduced quantization range. Defaults to False.
        """
        options = [*option("--mode", mode), *option("--per-channel", per_channel), *option("--reduce-range", reduce_range)]
        output = find_output(name)
        check_files(output.export, [onnx_name])
        Processes().start(f"onnx.{name}", ["-m", "engine.onnx", "quantize", str(output.path), str(output.export / onnx_name), *options])

    def run(self, name: str, onnx_name: str, image_path: str) -> None:
        """Start detecting the objects of an image with an onnx model in the background.

        Args:
            name: config name of the training.
            onnx_name: onnx file in the export folder of the training, such as best_map_320x320.onnx.
            image_path: image to detect the objects of.
        """
        output = find_output(name)
        check_files(output.export, [onnx_name])
        Processes().start(f"onnx.{name}", ["-m", "engine.onnx", "inference", str(output.path), str(output.export / onnx_name), image_path])


def find_config(name: str) -> Path:
    """Return the file of a config, which is either a preset or a user config, never both."""
    found = [path for path in [Path(CONFIG["configs_dir"]) / f"{name}.yaml", Path(CONFIG["user_configs_dir"]) / f"{name}.yaml"] if path.is_file()]

    if Path(name).name != name or not found:
        raise ValueError(f"no config {name} in {CONFIG['configs_dir']} or {CONFIG['user_configs_dir']}")

    if len(found) > 1:
        raise ValueError(f"config {name} is in both {CONFIG['configs_dir']} and {CONFIG['user_configs_dir']}")

    return found[0]


def find_output(name: str) -> OutputDirectory:
    """Return the output directory of a training, refusing a training without one."""
    output = OutputDirectory(Path(CONFIG["runs_dir"]) / name)

    if Path(name).name != name or not output.path.is_dir():
        raise ValueError(f"no training {name} in {CONFIG['runs_dir']}")

    return output


def check_files(folder: Path, names: list[str]) -> None:
    """Refuse file names that are paths or that are not in a folder, such as weights or onnx files of a training."""
    for name in names:
        if Path(name).name != name:
            raise ValueError(f"invalid name {name!r}, expected a file name in {folder}")

        if not (folder / name).is_file():
            raise ValueError(f"no {name} in {folder}")


def option(flag: str, value: object) -> list[str]:
    """Return a command line option, empty when the value is not given or False, only the flag when it is True."""
    if value is None or value is False:
        return []

    if value is True:
        return [flag]

    return [flag, *map(str, value)] if isinstance(value, list) else [flag, str(value)]
