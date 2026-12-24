from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json
import shutil
import subprocess
import sys

import psutil

from engine.common.output import OutputDirectory

CONFIG = {
    "processes_dir": "processes",
    "configs_dir": "configs",
    "user_configs_dir": "configs/user",
    "runs_dir": "runs",
    "data_dir": "data",
    "dataset_splits": ["train", "val"],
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


@dataclass
class DatasetInfo:
    """Dataset in the data directory or one that engine.dataset can download, with its state."""
    name: str
    path: Path
    state: str
    downloadable: bool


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

        self.delete(name)

    def delete(self, name: str, log: bool = False) -> None:
        """Delete the state file of a process that does not run.

        Args:
            name: process name.
            log: whether to delete the log file too. Defaults to False.
        """
        if log:
            (self.root / f"{name}.log").unlink(missing_ok=True)

        (self.root / f"{name}.json").unlink(missing_ok=True)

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

    def delete(self, name: str) -> None:
        """Delete the output of a training and the files of its processes, refusing one that is in use.

        Args:
            name: config name.
        """
        # only a listed name is deleted, so that a path is never taken for a training
        if name not in [info.name for info in self.list()]:
            raise ValueError(f"no training {name}")

        process_names = [f"predict.{name}", f"report.{name}", f"onnx.{name}", name]
        running = [info.name for info in self.processes.list() if info.running and info.name in process_names]

        if running:
            raise ValueError(f"{running[0]} is running")

        # the output last, so that the training stays listed until everything is deleted
        try:
            for process_name in process_names:
                self.processes.delete(process_name, log=True)

            if (self.runs_dir / name).exists():
                shutil.rmtree(self.runs_dir / name)
        except PermissionError:
            raise ValueError(f"{name} is open in another program, delete it again")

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

    def start(self, name: str, input_path: str, weights: list[str] | None = None, num_images: int | None = None, seed: int | None = None, score_threshold: float | None = None, device: str | None = None) -> None:
        """Start drawing the detections of a training in the background.

        Args:
            name: config name of the training.
            input_path: image, or folder to pick random images from.
            weights: weights files of the training to draw with, such as best_map.pt. None for the default of the engine.
            num_images: number of random images in the grid. None for the default of the engine.
            seed: seed of the random images. None for the default of the engine.
            score_threshold: minimum score of the drawn boxes. None for the default of the engine.
            device: device to run on, refused while another process uses it. None for the default of the engine.
        """
        output = find_output(name)
        check_files(output.path, weights or [])
        options = [*option("--weights", weights), *option("--num-images", num_images), *option("--seed", seed), *option("--score-threshold", score_threshold)]
        Processes().start(f"predict.{name}", ["-m", "engine.predict", str(output.path), input_path, *options], device)


class Reports:
    """Reports of trainings with engine.report, as processes named report.<name>."""

    def start(self, name: str, device: str | None = None) -> None:
        """Start summarizing a training in the background.

        Args:
            name: config name of the training.
            device: device to measure the inference on, refused while another process uses it. None for the default of the engine.
        """
        Processes().start(f"report.{name}", ["-m", "engine.report", str(find_output(name).path)], device)


class Datasets:
    """Datasets in the data directory and the ones that engine.dataset can download, with downloads, summaries and drawings as processes named dataset.download.<name>, dataset.summary.<name> and dataset.draw.<name>."""

    def __init__(self) -> None:
        """Set the processes that the dataset commands run as and the data directory."""
        self.processes = Processes()
        self.data_dir = Path(CONFIG["data_dir"])

    def state(self, name: str) -> str:
        """Tell whether a dataset is downloading, ready, incomplete or missing, without counting its files.

        Args:
            name: dataset name, its directory in the data directory.

        Returns:
            Downloading while its download runs, ready with names.txt and images in every split, incomplete with a directory that lacks them, otherwise missing.
        """
        path = self.data_dir / name

        if any(info.name == f"dataset.download.{name}" and info.running for info in self.processes.list()):
            return "downloading"

        if not path.is_dir():
            return "missing"

        if (path / "names.txt").is_file() and all(any((path / split / "images").glob("*")) for split in CONFIG["dataset_splits"]):
            return "ready"

        return "incomplete"

    def list(self) -> list[DatasetInfo]:
        """List the datasets with their state, by name: the ones in the data directory and the ones that can be downloaded."""
        # torch is imported only here, since it is slow to import
        from engine.dataset import CONFIG as DATASET_CONFIG

        folders = [path.name for path in self.data_dir.iterdir() if path.is_dir()] if self.data_dir.exists() else []
        names = sorted(set(folders) | set(DATASET_CONFIG["sources"]))
        return [DatasetInfo(name, self.data_dir / name, self.state(name), name in DATASET_CONFIG["sources"]) for name in names]

    def download(self, name: str, long_side: int | None = None) -> None:
        """Start downloading a dataset into the data directory in the background.

        Args:
            name: dataset name of engine.dataset, which also names its directory.
            long_side: shrink the images whose long side is longer than this, in pixels. None to keep them as they are.
        """
        self.processes.start(f"dataset.download.{name}", ["-m", "engine.dataset", "download", name, "--data-dir", str(self.data_dir), *option("--long-side", long_side)])

    def stop(self, name: str) -> None:
        """Stop the download of a dataset, which skips what it already saved when it starts again.

        Args:
            name: dataset name.
        """
        self.processes.stop(f"dataset.download.{name}")

    def summarize(self, name: str) -> None:
        """Start summarizing a dataset in the background.

        Args:
            name: dataset name, its directory in the data directory.
        """
        self.processes.start(f"dataset.summary.{name}", ["-m", "engine.dataset", "summary", str(find_dataset(name))])

    def draw(self, name: str, split: str, out_file: str, image: str | None = None, num_images: int | None = None, seed: int | None = None) -> None:
        """Start drawing one image of a dataset with its boxes, or random images in a grid, in the background.

        Args:
            name: dataset name, its directory in the data directory.
            split: split directory name, such as train.
            out_file: image file to write.
            image: file name of the image without the suffix. None for random images.
            num_images: number of random images in the grid. None for the default of the engine.
            seed: seed of the random images. None for the default of the engine.
        """
        options = [*option("--image", image), *option("--num-images", num_images), *option("--seed", seed)]
        self.processes.start(f"dataset.draw.{name}", ["-m", "engine.dataset", "draw", str(find_dataset(name)), split, out_file, *options])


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


def find_dataset(name: str) -> Path:
    """Return the directory of a dataset in the data directory, refusing a dataset without one."""
    path = Path(CONFIG["data_dir"]) / name

    if Path(name).name != name or not path.is_dir():
        raise ValueError(f"no dataset {name} in {CONFIG['data_dir']}")

    return path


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
