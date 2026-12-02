from pathlib import Path


class OutputDirectory:
    """Files that training, prediction and export keep in the output directory of a config."""

    def __init__(self, path: Path) -> None:
        """Initialize the paths.

        Args:
            path: output directory.
        """
        self.path = path
        self.config = path / "config.yaml"
        self.names = path / "names.txt"
        self.last = path / "last.pt"
        self.best_loss = path / "best_loss.pt"
        self.best_map = path / "best_map.pt"
        self.predict = path / "predict"
        self.export = path / "export"
        self.status = path / "status.json"
        self.log = path / "log.csv"
        self.result = path / "result.json"
        self.report = path / "report.txt"
        self.curve = path / "curve.png"
