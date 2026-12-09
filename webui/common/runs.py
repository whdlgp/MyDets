from dataclasses import dataclass
from pathlib import Path
import csv
import json

from ruamel.yaml import YAML

from engine.common.output import OutputDirectory
from supervisor.process import CONFIG as PROCESS_CONFIG, Trainings

CONFIG = {
    "weights": ["best_loss.pt", "best_map.pt"],
    "image_suffixes": [".jpg", ".jpeg", ".png", ".bmp"]
}


@dataclass
class Progress:
    """Where a training is, from the live state of the engine."""
    phase: str
    epoch: int
    epochs: int
    step: int
    steps: int

    @property
    def fraction(self) -> float:
        """Return the finished part of the training, from 0 to 1."""
        if not self.epochs:
            return 0.0

        within = self.step / self.steps if self.phase == "TRAIN" and self.steps else 1.0
        done = self.epoch if self.phase == "DONE" else max(self.epoch - 1 + within, 0)
        return done / self.epochs


def output_dir(name: str) -> OutputDirectory:
    """Return the output directory of a training, with the paths of its files."""
    return OutputDirectory(Path(PROCESS_CONFIG["runs_dir"]) / name)


def run_url(path: Path) -> str:
    """Return the url of a file in the runs directory, which the web ui serves under /runs."""
    return "/runs/" + path.relative_to(PROCESS_CONFIG["runs_dir"]).as_posix()


def read_progress(name: str) -> Progress | None:
    """Return where a training is from the live state that the engine publishes in status.json, None before it publishes one."""
    path = output_dir(name).status

    if not path.exists():
        return None

    status = json.loads(path.read_text(encoding="utf-8"))
    values = status["values"]
    epochs = values.get("epochs", 0)

    # a stopped or failed training keeps its last live state
    if status["state"] != "DONE":
        state = Trainings().state(name)

        if state != "training":
            return Progress(state.upper(), len(read_history(name)), epochs, 0, 0)

    return Progress(status["state"], values.get("epoch", 0), epochs, values.get("step", 0), values.get("steps", 0))


def read_history(name: str) -> list[dict[str, float]]:
    """Return the rows of log.csv as numbers, one per finished epoch."""
    path = output_dir(name).log

    if not path.exists():
        return []

    with path.open(encoding="utf-8", newline="") as file:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]


def read_result(name: str) -> dict[str, dict[str, float]] | None:
    """Return result.json of a finished training, the record of each best epoch, None before it ends."""
    path = output_dir(name).result
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_report(name: str) -> str | None:
    """Return report.txt of engine.report, None before it is made."""
    path = output_dir(name).report
    return path.read_text(encoding="utf-8") if path.exists() else None


def read_run_config(name: str) -> str | None:
    """Return the copy of the config that a training used, None before the training starts."""
    path = output_dir(name).config
    return path.read_text(encoding="utf-8") if path.exists() else None


def list_weights(name: str) -> list[str]:
    """List the best weights files that a training has saved."""
    return [weights for weights in CONFIG["weights"] if (output_dir(name).path / weights).exists()]


def list_onnx(name: str) -> list[Path]:
    """List the onnx files that export and quantize saved, by name."""
    folder = output_dir(name).export
    return sorted(folder.glob("*.onnx")) if folder.exists() else []


def list_dataset_images(name: str) -> list[Path]:
    """List the val images of the dataset of a training, empty when its config or its dataset is missing."""
    text = read_run_config(name)

    if text is None:
        return []

    config = YAML(typ="safe").load(text)
    image_dir = Path(config["train"]["dataset_dir"]) / "val" / "images"

    if not image_dir.exists():
        return []

    return sorted(path for path in image_dir.glob("*") if path.suffix.lower() in CONFIG["image_suffixes"])
