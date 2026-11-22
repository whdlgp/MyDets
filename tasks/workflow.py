from pathlib import Path
import subprocess
import sys

from shared.output_directory import OutputDirectory
from shared.settings import TrainSettings, read_config, read_settings


def run_workflow(dataset_name: str, config_path: Path) -> None:
    """Download a dataset, train on it, draw the detections on the val images and write the report.

    Args:
        dataset_name: dataset name of a download script, such as voc.
        config_path: config to train.
    """
    config = read_config(config_path)
    dataset_dir = Path(read_settings(TrainSettings, config, "train").dataset_dir)
    output = OutputDirectory.from_config(config_path)

    print(f"Preparing {dataset_name}")
    subprocess.run([sys.executable, f"datatools/download_{dataset_name}.py"], check=True)

    print("\nTraining")
    subprocess.run([sys.executable, "-m", "tasks.train", str(config_path)], check=True)

    print("\nPredicting")
    subprocess.run([sys.executable, "-m", "tasks.predict", str(output.path), str(dataset_dir / "val" / "images")], check=True)

    print("\nReport")
    subprocess.run([sys.executable, "-m", "tasks.report", str(output.path)], check=True)


def read_config_path(command: str) -> Path:
    """Read the config of a workflow command from the arguments.

    Args:
        command: command name for the usage.

    Returns:
        Path of the config.
    """
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {command} <config>")

    return Path(sys.argv[1])


def voc():
    """Download PASCAL VOC, train a model on it, draw its detections on random val images and report the training.

    Usage: train voc <config>
    Saved in runs/<config name>/.
    """
    run_workflow("voc", read_config_path("train voc"))


def coco():
    """Download COCO 2017, train a model on it, draw its detections on random val images and report the training.

    Usage: train coco <config>
    Saved in runs/<config name>/.
    """
    run_workflow("coco", read_config_path("train coco"))
