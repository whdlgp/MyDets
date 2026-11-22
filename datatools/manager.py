from dataclasses import dataclass
from pathlib import Path
import argparse

from runtools.processes import check_name, find_process, read_pid, start_process, stop_process
from shared.image_suffixes import IMAGE_SUFFIXES

DATA_DIR = Path("data")
SCRIPT_DIR = Path("datatools")
SPLITS = ["train", "val"]


@dataclass
class SplitInfo:
    """Files of one split of a dataset directory."""
    name: str
    images: int
    labels: int
    ignores: int
    unlabeled: int


@dataclass
class DatasetInfo:
    """A dataset directory, its download script and what it holds."""
    name: str
    path: Path
    classes: list[str] | None
    splits: list[SplitInfo]
    script: Path | None
    state: str


def list_scripts() -> dict[str, Path]:
    """Return the download scripts in datatools/ by dataset name, such as voc for download_voc.py."""
    return {path.stem.removeprefix("download_"): path for path in sorted(SCRIPT_DIR.glob("download_*.py"))}


def list_stems(folder: Path, suffixes: set[str]) -> set[str]:
    """Return the file names without suffix of a folder, only the given suffixes, empty when the folder is missing."""
    if not folder.is_dir():
        return set()

    return {path.stem for path in folder.iterdir() if path.suffix.lower() in suffixes}


def read_dataset(name: str) -> DatasetInfo:
    """Read the classes and the file counts of a dataset directory in data/.

    Args:
        name: folder name in data/.

    Returns:
        Info, with the state downloading, ready, incomplete or missing.
    """
    path = DATA_DIR / check_name(name)
    names_path = path / "names.txt"
    classes = names_path.read_text(encoding="utf-8").splitlines() if names_path.exists() else None
    splits = []

    for split in SPLITS:
        images = list_stems(path / split / "images", IMAGE_SUFFIXES)
        labels = list_stems(path / split / "labels", {".txt"})
        ignores = list_stems(path / split / "ignores", {".txt"})
        splits.append(SplitInfo(split, len(images), len(labels), len(ignores), len(images - labels)))

    if find_process(path / "download.pid"):
        state = "downloading"
    elif classes and all(s.images and s.unlabeled == 0 for s in splits):
        state = "ready"
    elif path.is_dir():
        state = "incomplete"
    else:
        state = "missing"

    return DatasetInfo(name, path, classes, splits, list_scripts().get(name), state)


def list_datasets() -> list[DatasetInfo]:
    """Read every folder in data/ and every dataset that a download script can make."""
    folders = {path.name for path in DATA_DIR.iterdir() if path.is_dir()} if DATA_DIR.is_dir() else set()
    return [read_dataset(name) for name in sorted(folders | set(list_scripts()))]


def list_downloads() -> set[str]:
    """Return the names of the datasets whose download is running, without counting their files."""
    folders = sorted(path for path in DATA_DIR.iterdir() if path.is_dir()) if DATA_DIR.is_dir() else []
    return {path.name for path in folders if find_process(path / "download.pid")}


def start_download(name: str, path: Path | None = None) -> None:
    """Start the download script of a dataset detached from the caller, writing into data/<name>/ by default.

    Args:
        name: dataset name, such as voc for download_voc.py.
        path: directory to write into, data/<name> by default.
    """
    scripts = list_scripts()

    if name not in scripts:
        raise ValueError(f"no download script for {name}, expected one of {', '.join(scripts)}")

    path = Path(path) if path else DATA_DIR / name

    if find_process(path / "download.pid"):
        raise ValueError(f"{name} is already downloading into {path}")

    path.mkdir(parents=True, exist_ok=True)
    start_process([str(scripts[name]), str(path)], path / "download.log", path / "download.pid", {})


def stop_download(name: str, path: Path | None = None) -> bool:
    """Stop the download of a dataset, which continues from where it stopped when started again.

    Args:
        name: dataset name.
        path: directory the download writes into, data/<name> by default.

    Returns:
        Whether it was running.
    """
    pid_path = (Path(path) if path else DATA_DIR / check_name(name)) / "download.pid"
    running = find_process(pid_path) is not None
    stop_process(pid_path)
    return running


def dataset():
    """List the datasets, show one, start its download in the background or stop the download.

    Usage: dataset list | info <name> | download <name> [output_dir] | stop <name> [output_dir]
    """
    parser = argparse.ArgumentParser(description="Manage the datasets in data/.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the datasets and the ones that a download script can make")
    info_parser = commands.add_parser("info", help="show the classes and the file counts of a dataset")
    info_parser.add_argument("name", help="folder name in data/")
    download_parser = commands.add_parser("download", help="start the download script of a dataset in the background")
    download_parser.add_argument("name", help="dataset name, such as voc")
    download_parser.add_argument("output_dir", nargs="?", type=Path, help="directory to write into, data/<name> by default")
    stop_parser = commands.add_parser("stop", help="stop a download, which continues when started again")
    stop_parser.add_argument("name", help="dataset name, such as voc")
    stop_parser.add_argument("output_dir", nargs="?", type=Path, help="directory the download writes into, data/<name> by default")
    args = parser.parse_args()

    if args.command == "list":
        print(f"{'name':20s} {'state':12s} {'train':>8s} {'val':>8s}")

        for info in list_datasets():
            print(f"{info.name:20s} {info.state:12s} {info.splits[0].images:8d} {info.splits[1].images:8d}")

    elif args.command == "info":
        info = read_dataset(args.name)
        lines = [f"{info.name}", f"├─ state   {info.state}", f"├─ path    {info.path}", f"├─ script  {info.script or '-'}", f"├─ classes {len(info.classes) if info.classes else '-'}"]

        for i, split in enumerate(info.splits):
            last = i == len(info.splits) - 1
            lines.append(f"{'└─' if last else '├─'} {split.name}: {split.images} images, {split.labels} labels, {split.ignores} ignores, {split.unlabeled} unlabeled")

        print("\n".join(lines))

    elif args.command == "download":
        start_download(args.name, args.output_dir)
        path = args.output_dir or DATA_DIR / args.name
        print(f"Started: {path}, pid {read_pid(path / 'download.pid')['pid']}")

    elif args.command == "stop":
        print(f"Stopped: {args.name}" if stop_download(args.name, args.output_dir) else f"Not running: {args.name}")

    else:
        raise ValueError(f"unknown command {args.command}")
