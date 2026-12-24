from dataclasses import dataclass
from pathlib import Path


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


class Processes:
    """Python commands started in the background, with a state file of each."""

    def __init__(self) -> None:
        """Set the directory of <name>.json and <name>.log of each process, created by the first start."""
        ...

    def start(self, name: str, command: list[str], device: str | None = ..., owner: str | None = ...) -> None:
        """Start a python command detached from the terminal, and write its state file.

        Args:
            name: process name, which names its files.
            command: arguments of python, such as ["-m", "engine.train", "configs/a.yaml"].
            device: device that the command runs on, appended as --device. None for a command that needs no device.
            owner: name of the process that starts this one, such as schedule.night. None when a person starts it.
        """
        ...

    def stop(self, name: str) -> None:
        """Stop a process if it runs, with its child processes such as data loader workers, and delete its state file.

        Args:
            name: process name.
        """
        ...

    def delete(self, name: str, log: bool = ...) -> None:
        """Delete the state file of a process that does not run.

        Args:
            name: process name.
            log: whether to delete the log file too. Defaults to False.
        """
        ...

    def list(self) -> list[ProcessInfo]:
        """List the processes with a state file, by name."""
        ...


class Devices:
    """Devices and the processes that use them."""

    def __init__(self) -> None:
        """Set the processes whose devices are in use while they run."""
        ...

    def busy(self) -> dict[str, str]:
        """Map the devices that running processes use to the name of the process."""
        ...

    def available(self) -> list[str]:
        """List the devices of this machine that no running process uses, such as cuda:0 or cpu."""
        ...

    def list(self) -> list[str]:
        """List the devices of this machine, such as cuda:0 or cpu, the cuda devices first."""
        ...


class Trainings:
    """Trainings of the configs, as processes named after them."""

    def __init__(self) -> None:
        """Set the processes that the trainings run as and the directory of their outputs."""
        ...

    def start(self, name: str, device: str | None = ..., owner: str | None = ...) -> None:
        """Start the training of a config, which resumes from its last.pt when there is one.

        Args:
            name: config name.
            device: device to train on. None for the default of the engine.
            owner: name of the process that starts the training, such as schedule.night. None when a person starts it.
        """
        ...

    def stop(self, name: str) -> None:
        """Stop a training, which keeps its last.pt to resume from, refusing one that a running schedule started.

        Args:
            name: config name.
        """
        ...

    def delete(self, name: str) -> None:
        """Delete the output of a training and the files of its processes, refusing one that is in use.

        Args:
            name: config name.
        """
        ...

    def state(self, name: str) -> str:
        """Judge the state of a training from its state file and its output.

        Args:
            name: config name.

        Returns:
            training, done, failed when it ended by itself without a result, stopped when it has a last.pt, or new.
        """
        ...

    def list(self) -> list[TrainInfo]:
        """List the trainings with their state, by name: the ones in the runs directory and the ones started that have no output yet."""
        ...


class Predictions:
    """Predictions of finished trainings with engine.predict, as processes named predict.<name>."""

    def start(self, name: str, input_path: str, weights: list[str] | None = ..., num_images: int | None = ..., seed: int | None = ..., score_threshold: float | None = ..., device: str | None = ...) -> None:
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
        ...


class Reports:
    """Reports of trainings with engine.report, as processes named report.<name>."""

    def start(self, name: str, device: str | None = ...) -> None:
        """Start summarizing a training in the background.

        Args:
            name: config name of the training.
            device: device to measure the inference on, refused while another process uses it. None for the default of the engine.
        """
        ...


class Datasets:
    """Datasets in the data directory and the ones that engine.dataset can download, with downloads, summaries and drawings as processes named dataset.download.<name>, dataset.summary.<name> and dataset.draw.<name>."""

    def __init__(self) -> None:
        """Set the processes that the dataset commands run as and the data directory."""
        ...

    def state(self, name: str) -> str:
        """Tell whether a dataset is downloading, ready, incomplete or missing, without counting its files.

        Args:
            name: dataset name, its directory in the data directory.

        Returns:
            Downloading while its download runs, ready with names.txt and images in every split, incomplete with a directory that lacks them, otherwise missing.
        """
        ...

    def list(self) -> list[DatasetInfo]:
        """List the datasets with their state, by name: the ones in the data directory and the ones that can be downloaded."""
        ...

    def download(self, name: str, long_side: int | None = ...) -> None:
        """Start downloading a dataset into the data directory in the background.

        Args:
            name: dataset name of engine.dataset, which also names its directory.
            long_side: shrink the images whose long side is longer than this, in pixels. None to keep them as they are.
        """
        ...

    def stop(self, name: str) -> None:
        """Stop the download of a dataset, which skips what it already saved when it starts again.

        Args:
            name: dataset name.
        """
        ...

    def summarize(self, name: str) -> None:
        """Start summarizing a dataset in the background.

        Args:
            name: dataset name, its directory in the data directory.
        """
        ...

    def draw(self, name: str, split: str, out_file: str, image: str | None = ..., num_images: int | None = ..., seed: int | None = ...) -> None:
        """Start drawing one image of a dataset with its boxes, or random images in a grid, in the background.

        Args:
            name: dataset name, its directory in the data directory.
            split: split directory name, such as train.
            out_file: image file to write.
            image: file name of the image without the suffix. None for random images.
            num_images: number of random images in the grid. None for the default of the engine.
            seed: seed of the random images. None for the default of the engine.
        """
        ...


class Exports:
    """Onnx export, verify, quantize and inference of trainings with engine.onnx, as processes named onnx.<name>."""

    def export(self, name: str, weights: list[str] | None = ..., image_size: list[int] | None = ..., dynamic: bool = ..., opset: int | None = ..., simplify: bool = ...) -> None:
        """Start exporting the best models of a training to onnx in the background.

        Args:
            name: config name of the training.
            weights: weights files of the training to export, such as best_map.pt. None for the default of the engine.
            image_size: fixed input size as (width, height). None for the image_size of the config.
            dynamic: whether the batch size and the input size are dynamic. Defaults to False.
            opset: onnx opset version. None for the default of the engine.
            simplify: whether to simplify the graph with onnxsim. Defaults to False.
        """
        ...

    def verify(self, name: str, onnx_name: str, image_path: str, visualize: bool = ...) -> None:
        """Start comparing an onnx model with its torch model in the background.

        Args:
            name: config name of the training.
            onnx_name: onnx file in the export folder of the training, such as best_map_320x320.onnx.
            image_path: image to compare on.
            visualize: whether to show the drawn comparison in a window. Defaults to False.
        """
        ...

    def quantize(self, name: str, onnx_name: str, mode: str | None = ..., per_channel: bool = ..., reduce_range: bool = ...) -> None:
        """Start quantizing an onnx model in the background.

        Args:
            name: config name of the training.
            onnx_name: onnx file in the export folder of the training, such as best_map_320x320.onnx.
            mode: fp16, int8_static or int8_dynamic. None for the default of the engine.
            per_channel: whether to quantize the weights per channel. Defaults to False.
            reduce_range: whether to use the reduced quantization range. Defaults to False.
        """
        ...

    def run(self, name: str, onnx_name: str, image_path: str) -> None:
        """Start detecting the objects of an image with an onnx model in the background.

        Args:
            name: config name of the training.
            onnx_name: onnx file in the export folder of the training, such as best_map_320x320.onnx.
            image_path: image to detect the objects of.
        """
        ...
