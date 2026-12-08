from pathlib import Path

from .base import DatasetSource


class OpenImages(DatasetSource):
    """Curated Open Images V7 on Hugging Face, CC BY images in zip shards of the dataset directory format."""

    def download(self, out_dir: Path) -> None:
        """Download names.txt, attribution.csv and every shard of the repository, and extract the shards.

        Args:
            out_dir: dataset directory to write, with names.txt, attribution.csv and the split directories.
        """
        ...
