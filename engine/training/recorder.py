from datetime import timedelta
from pathlib import Path
import csv
import json
import math

from matplotlib.figure import Figure

from engine.common.output import OutputDirectory

from .structures import EpochRecord


class Recorder:
    """Records of a training, saved in its output directory."""

    def __init__(self, directory: Path) -> None:
        """Initialize the recorder.

        Args:
            directory: output directory to save the files in, whose log.csv is continued when it already has one.
        """
        self.output = OutputDirectory(Path(directory))
        self.history = load_log(self.output.log)
        self.rebuild_best()

        # the epochs of this run start after the ones of the log.csv, and the time left is estimated from them
        self.resumed = len(self.history)
        self.improved = []

    def state(self, name: str, values: dict[str, float]) -> None:
        """Publish the current state and its values, replacing the previous ones.

        Args:
            name: name of the state of the trainer, such as "TRAIN".
            values: values to show in that state, such as the epoch, step and loss of the TRAIN state.
        """
        path = self.output.status
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({"state": name, "values": values}), encoding="utf-8")

        # on windows the replace fails while a reader has the file open, and the next state replaces it anyway
        try:
            temp.replace(path)
        except PermissionError:
            pass

    def epoch(self, record: EpochRecord) -> list[str]:
        """Add the record of an epoch, update the bests and save the log and the curves.

        An epoch that is already recorded is replaced together with the later ones.

        Args:
            record: losses, mAP and time of the epoch.

        Returns:
            Names of the values that became the best, val_loss and map50_95.
        """
        # an epoch that is already recorded, such as one trained again after a crash, replaces it and the later ones
        self.history = [h for h in self.history if h.epoch < record.epoch]
        self.rebuild_best()
        self.history.append(record)
        self.improved = self.improve(record)
        self.save_log()
        self.plot_curve()
        return self.improved

    def summary(self, epochs: int) -> None:
        """Print the latest epoch as a tree: its losses, mAP, the bests, the time and the time left.

        Args:
            epochs: number of epochs to train, for the time left.
        """
        record = self.history[-1]
        run_times = [h.time for h in self.history[self.resumed:]]
        elapsed = sum(h.time for h in self.history)
        remaining = (epochs - record.epoch) * sum(run_times) / len(run_times)

        # name, value and the key that marks a new best
        lines = []

        for split, loss, parts in [("train", record.train_loss, record.train_parts), ("val", record.val_loss, record.val_parts)]:
            lines.append((f"{split} loss", f"{loss:.3f}  ({', '.join(f'{name} {value:.3f}' for name, value in parts.items())})", f"{split}_loss"))

        lines += [("map50", f"{record.map50:.3f}", "map50"), ("map50_95", f"{record.map50_95:.3f}", "map50_95")]
        lines += [(f"best {name.replace('_loss', ' loss')}", f"{best['value']:.3f}  (epoch {best['epoch']})", None) for name, best in self.best.items()]

        width = max(len(name) for name, _, _ in lines)
        text = [f"epoch {record.epoch}/{epochs}  {record.time:.0f}s, elapsed {timedelta(seconds=round(elapsed))}, eta {timedelta(seconds=round(remaining))}"]

        for i, (name, value, key) in enumerate(lines):
            mark = "  new best" if key in self.improved else ""
            text.append(f"{'└─' if i == len(lines) - 1 else '├─'} {name:<{width}}  {value}{mark}")

        print("\n".join(text))

    def finish(self) -> None:
        """Save the records of the two bests when the training is over."""
        result = {f"best_{name}": flatten(next(record for record in self.history if record.epoch == best["epoch"])) for name, best in self.best.items()}
        self.output.result.write_text(json.dumps(result, indent=2))

    def rebuild_best(self) -> None:
        """Set the bests from the history."""
        self.best = {"val_loss": {"value": math.inf, "epoch": 0}, "map50_95": {"value": -math.inf, "epoch": 0}}

        for record in self.history:
            self.improve(record)

    def improve(self, record: EpochRecord) -> list[str]:
        """Update the bests with an epoch and return the names of the improved values."""
        improved = []

        if record.val_loss < self.best["val_loss"]["value"]:
            improved.append("val_loss")

        if record.map50_95 > self.best["map50_95"]["value"]:
            improved.append("map50_95")

        for name in improved:
            self.best[name] = {"value": getattr(record, name), "epoch": record.epoch}

        return improved

    def save_log(self) -> None:
        """Save the records of the epochs (log.csv)."""
        rows = [flatten(record) for record in self.history]

        path = self.output.log
        temp = path.with_suffix(".tmp")

        with open(temp, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        # on windows the replace fails while a reader has the file open, and the next epoch writes every row again anyway
        try:
            temp.replace(path)
        except PermissionError:
            pass

    def plot_curve(self) -> None:
        """Save the loss curves and the mAP curves (curve.png)."""
        epochs = [h.epoch for h in self.history]
        fig = Figure(figsize=(10, 4))
        loss_ax, map_ax = fig.subplots(1, 2)

        for name in ["train_loss", "val_loss"]:
            loss_ax.plot(epochs, [getattr(h, name) for h in self.history], label=name)

        for name in ["map50", "map50_95"]:
            map_ax.plot(epochs, [getattr(h, name) for h in self.history], label=name)

        for ax, label in [(loss_ax, "loss"), (map_ax, "mAP")]:
            ax.set_xlabel("epoch")
            ax.set_ylabel(label)
            ax.legend()

        fig.savefig(self.output.curve, dpi=120, bbox_inches="tight")


def flatten(record: EpochRecord) -> dict[str, float]:
    """Return the record as one row, with the parts of the losses as train_loss_<part> and val_loss_<part>."""
    return {
        "epoch": record.epoch,
        "train_loss": record.train_loss,
        **{f"train_loss_{name}": value for name, value in record.train_parts.items()},
        "val_loss": record.val_loss,
        **{f"val_loss_{name}": value for name, value in record.val_parts.items()},
        "map50": record.map50,
        "map50_95": record.map50_95,
        "time": record.time
    }


def load_log(path: Path) -> list[EpochRecord]:
    """Return the records of the rows of a log.csv, empty when there is no such file."""
    if not path.exists():
        return []

    records = []

    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            train_parts = {name.removeprefix("train_loss_"): float(value) for name, value in row.items() if name.startswith("train_loss_")}
            val_parts = {name.removeprefix("val_loss_"): float(value) for name, value in row.items() if name.startswith("val_loss_")}
            record = EpochRecord(
                int(row["epoch"]), float(row["time"]),
                float(row["train_loss"]), float(row["val_loss"]),
                float(row["map50"]), float(row["map50_95"]),
                train_parts, val_parts
            )
            records.append(record)

    return records
