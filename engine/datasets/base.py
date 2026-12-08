from abc import ABC, abstractmethod
from pathlib import Path


class DatasetSource(ABC):
    """Source of a dataset, downloaded as a dataset directory."""

    @abstractmethod
    def download(self, out_dir: Path) -> None:
        """Download the dataset as a dataset directory, skipping what an earlier run already saved.

        Args:
            out_dir: dataset directory to write, with names.txt and the split directories.
        """
