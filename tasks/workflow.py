from collections.abc import Callable
from pathlib import Path
import argparse
import subprocess
import sys

from shared.output_directory import OutputDirectory
from shared.settings import TrainSettings, read_config, read_settings
from tasks.dataset import DATA_DIR, read_dataset, start_download
from tasks.processes import follow_process, stop_process
from tasks.runs import start_train


def start_and_follow(start: Callable[[], None], pid_path: Path, log_path: Path) -> None:
    """Start a detached process and print its log until it ends, stopping the process on Ctrl+C.

    Args:
        start: function that starts the process and writes its pid file.
        pid_path: pid file of the process.
        log_path: log file that the process writes.
    """
    position = log_path.stat().st_size if log_path.exists() else 0
    start()

    try:
        follow_process(pid_path, log_path, position)
    except KeyboardInterrupt:
        stop_process(pid_path)
        raise SystemExit("\nStopped")


def run_workflow(dataset_name: str, config_path: Path, device: str) -> None:
    """Download a dataset, train on it, draw the detections on the val images and write the report.

    Args:
        dataset_name: dataset name of a download script, such as voc.
        config_path: config to train.
        device: cuda:<index> or cpu.
    """
    config = read_config(config_path)
    dataset_dir = Path(read_settings(TrainSettings, config, "train").dataset_dir)
    output = OutputDirectory.from_config(config_path)
    data_path = DATA_DIR / dataset_name

    # download
    print(f"Preparing {dataset_name}")
    start_and_follow(lambda: start_download(dataset_name), data_path / "download.pid", data_path / "download.log")

    if read_dataset(dataset_name).state != "ready":
        raise SystemExit(f"{dataset_name} is not ready, see {data_path / 'download.log'}")

    # training
    print("\nTraining")
    start_and_follow(lambda: start_train(config_path, device), output.pid, output.console)

    if not output.result.exists():
        raise SystemExit(f"the training did not finish, see {output.console}")

    # prediction and report
    print("\nPredicting")
    subprocess.run([sys.executable, "-m", "tasks.predict", str(output.path), str(dataset_dir / "val" / "images"), "--device", device], check=True)
    print("\nReport")
    subprocess.run([sys.executable, "-m", "tasks.report", str(output.path)], check=True)


def read_arguments(description: str) -> tuple[Path, str]:
    """Read the config and the device of a workflow command.

    Args:
        description: description of the command.

    Returns:
        Config path and the device, the first gpu when available by default.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config", type=Path, help="config file, such as configs\\<config>.yaml")
    parser.add_argument("--device", help="cuda:<index> or cpu, the first gpu when available by default")
    args = parser.parse_args()
    device = args.device

    if device is None:
        # the default device needs torch, which the other commands do not load
        from tasks.devices import default_device

        device = default_device()

    return args.config, device


def voc():
    """Download PASCAL VOC, train a model on it, draw its detections on random val images and report the training.

    Usage: train voc configs\\<config>.yaml [--device cuda:1]
    Saved in runs/<config name>/.
    """
    config_path, device = read_arguments("Download PASCAL VOC, train on it, predict and report.")
    run_workflow("voc", config_path, device)


def coco():
    """Download COCO 2017, train a model on it, draw its detections on random val images and report the training.

    Usage: train coco configs\\<config>.yaml [--device cuda:1]
    Saved in runs/<config name>/.
    """
    config_path, device = read_arguments("Download COCO 2017, train on it, predict and report.")
    run_workflow("coco", config_path, device)
