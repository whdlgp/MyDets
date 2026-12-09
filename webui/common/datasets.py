from dataclasses import dataclass
from pathlib import Path
import os
import tempfile

from ruamel.yaml import YAML, YAMLError

from engine.common.dataset import IMAGE_SUFFIXES
from supervisor.process import CONFIG as PROCESS_CONFIG, DatasetInfo, Datasets
from webui.common.configs import list_configs, read_config

CONFIG = {
    "draw_dir": Path(tempfile.gettempdir()) / "mydets_webui_datasets"
}


@dataclass
class SplitFiles:
    """Files of one split of a dataset."""
    name: str
    images: int
    labels: int
    ignores: int
    unlabeled: int


@dataclass
class DatasetRow:
    """A dataset with its classes, files and configs, as the datasets pages show it."""
    name: str
    path: Path
    state: str
    downloadable: bool
    classes: list[str]
    splits: list[SplitFiles]
    users: list[str]


def list_downloads() -> set[str]:
    """Return the names of the datasets whose download runs, without counting their files."""
    return {info.name for info in Datasets().list() if info.state == "downloading"}


def list_stems(folder: Path, suffixes: set[str]) -> set[str]:
    """Return the file names without the suffix in a folder, of the given suffixes, empty when the folder is missing."""
    if not folder.is_dir():
        return set()

    # scandir names are much faster than Path objects for a split of many files
    names = [os.path.splitext(entry.name) for entry in os.scandir(folder)]
    return {stem for stem, suffix in names if suffix.lower() in suffixes}


def read_split(split_dir: Path) -> SplitFiles:
    """Count the images, labels and ignored boxes of a split, and the images without a label file."""
    images = list_stems(split_dir / "images", IMAGE_SUFFIXES)
    labels = list_stems(split_dir / "labels", {".txt"})
    ignores = list_stems(split_dir / "ignores", {".txt"})
    return SplitFiles(split_dir.name, len(images), len(labels), len(ignores), len(images - labels))


def read_users() -> dict[Path, list[str]]:
    """Return the configs that train on each dataset directory, by its resolved path."""
    users = {}

    for name in list_configs():
        # a config that cannot be read, or has no dataset, uses none
        try:
            dataset_dir = Path(YAML(typ="safe").load(read_config(name))["train"]["dataset_dir"]).resolve()
        except (YAMLError, KeyError, TypeError, ValueError):
            continue

        users.setdefault(dataset_dir, []).append(name)

    return users


def make_row(info: DatasetInfo, users: dict[Path, list[str]]) -> DatasetRow:
    """Read the classes and files of a dataset.

    Args:
        info: dataset with its state, as the supervisor lists it.
        users: configs that train on each dataset directory, by its resolved path.

    Returns:
        The dataset with what the pages show of it.
    """
    names_path = info.path / "names.txt"
    classes = names_path.read_text(encoding="utf-8", errors="replace").splitlines() if names_path.is_file() else []
    splits = [read_split(info.path / split) for split in PROCESS_CONFIG["dataset_splits"]]
    return DatasetRow(info.name, info.path, info.state, info.downloadable, classes, splits, users.get(info.path.resolve(), []))


def read_dataset(name: str) -> DatasetRow | None:
    """Read one dataset, None when it is neither in the data directory nor one that can be downloaded."""
    info = next((info for info in Datasets().list() if info.name == name), None)
    return make_row(info, read_users()) if info else None


def read_datasets() -> list[DatasetRow]:
    """Read every dataset in the data directory and every one that can be downloaded."""
    users = read_users()
    return [make_row(info, users) for info in Datasets().list()]


def draw_path(name: str, split: str) -> Path:
    """Return the image that the drawing of a split of a dataset is saved to."""
    return CONFIG["draw_dir"] / f"{name}_{split}.jpg"
