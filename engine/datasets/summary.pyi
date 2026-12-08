from pathlib import Path


def summarize_dataset(dataset_dir: Path) -> str:
    """Count the classes in names.txt and the image and label files of every split, without reading the files.

    Args:
        dataset_dir: dataset directory with names.txt and the split directories, the ones with an images directory.

    Returns:
        Counts as the text of a Tree.
    """
    ...
