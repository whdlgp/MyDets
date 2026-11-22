from pathlib import Path
import subprocess
import sys

from shared.output_directory import OutputDirectory
from shared.settings import TrainSettings, read_config, read_settings


def main():
    """Download a dataset, train a model on it, draw its detections on random val images and report the training.

    Usage: train <dataset> <config>, where dataset is voc or coco.
    Saved in runs/<config name>/.
    """
    # read the arguments
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <config>")

    dataset_name = sys.argv[0].split()[-1]
    config_path = Path(sys.argv[1])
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


if __name__ == "__main__":
    main()
