from pathlib import Path

from engine.common.dataset import DetectionDataset
from engine.common.tree import Tree


def summarize_dataset(dataset_dir: Path) -> str:
    """Count the classes in names.txt and the image and label files of every split, without reading the files.

    Args:
        dataset_dir: dataset directory with names.txt and the split directories, the ones with an images directory.

    Returns:
        Counts as the text of a Tree.
    """
    if not (dataset_dir / "names.txt").is_file():
        raise ValueError(f"no names.txt in {dataset_dir}")

    splits = sorted(path.name for path in dataset_dir.iterdir() if (path / "images").is_dir())

    if not splits:
        raise ValueError(f"no split directory with images in {dataset_dir}")

    names = (dataset_dir / "names.txt").read_text(encoding="utf-8").splitlines()
    sections = [("classes", [("names.txt", str(len(names)))])]

    for split in splits:
        dataset = DetectionDataset(dataset_dir / split)
        label_count = len(list((dataset.split_dir / "labels").glob("*.txt")))
        sections.append((split, [("images", str(len(dataset))), ("labels", str(label_count))]))

    return str(Tree(f"Dataset {dataset_dir}", sections))
