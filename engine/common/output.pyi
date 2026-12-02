from pathlib import Path


class OutputDirectory:
    """Files that training, prediction and export keep in the output directory of a config."""

    path: Path
    config: Path
    names: Path
    last: Path
    best_loss: Path
    best_map: Path
    predict: Path
    export: Path
    status: Path
    log: Path
    result: Path
    report: Path
    curve: Path

    def __init__(self, path: Path) -> None:
        """Initialize the paths.

        Args:
            path: output directory.
        """
        ...
