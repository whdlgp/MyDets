from pathlib import Path
import json
import tempfile

from engine.training.recorder import Recorder
from engine.training.structures import EpochRecord


def make_record(epoch: int, val_loss: float, map50_95: float) -> EpochRecord:
    """Return the record of an epoch with the given values."""
    return EpochRecord(epoch, 12.5, val_loss + 0.5, val_loss, map50_95 + 0.2, map50_95, {"box": 0.3}, {"box": 0.2})


def main():
    """Show how a training is recorded: the epochs, the bests, the result and the live state.

    Usage: uv run python -m tests.engine.training.recorder
    """
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        recorder = Recorder(directory)

        # the records of three epochs, where the second has the best val_loss and the third the best mAP
        for record in [make_record(1, 2.0, 0.10), make_record(2, 1.5, 0.08), make_record(3, 1.8, 0.20)]:
            improved = recorder.epoch(record)
            print(f"epoch({record.epoch}): val_loss {record.val_loss}, map50_95 {record.map50_95} -> improved {improved}")
            assert improved == {1: ["val_loss", "map50_95"], 2: ["val_loss"], 3: ["map50_95"]}[record.epoch]

        # the summary of the latest epoch, whose map50_95 is a new best
        print("\nsummary(100)")
        recorder.summary(100)
        print()

        print(f"log.csv\n{(directory / 'log.csv').read_text()}")
        print(f"curve.png -> {(directory / 'curve.png').stat().st_size} bytes\n")
        assert len((directory / "log.csv").read_text().splitlines()) == 4 and (directory / "curve.png").stat().st_size > 0

        # result.json is saved only when the training is over
        print(f"result.json before finish() -> exists {(directory / 'result.json').exists()}")
        assert not (directory / "result.json").exists()
        recorder.finish()
        result = json.loads((directory / "result.json").read_text())
        print(f"result.json after finish() -> {list(result)}, best_val_loss epoch {result['best_val_loss']['epoch']}, best_map50_95 epoch {result['best_map50_95']['epoch']}\n")
        assert result["best_val_loss"]["epoch"] == 2 and result["best_map50_95"]["epoch"] == 3

        # each state publishes its own values, replacing the previous ones, and a reader always finds a whole json
        recorder.state("PREPARE", {"train_images": 5000, "val_images": 500})
        print(f"status.json in PREPARE -> {(directory / 'status.json').read_text()}")

        for step in range(1, 201):
            recorder.state("TRAIN", {"epoch": 4, "epochs": 100, "step": step, "steps": 200, "loss": 4.31 / step, "box": 3.1 / step, "cls": 1.21 / step})
            assert json.loads((directory / "status.json").read_text())["values"]["step"] == step

        print(f"status.json after 200 TRAIN states -> {(directory / 'status.json').read_text()}")
        recorder.state("EVALUATE", {"epoch": 4, "step": 10, "steps": 50})
        print(f"status.json in EVALUATE -> {(directory / 'status.json').read_text()}")
        assert json.loads((directory / "status.json").read_text()) == {"state": "EVALUATE", "values": {"epoch": 4, "step": 10, "steps": 50}}
        print(f"files -> {sorted(path.name for path in directory.iterdir())}\n")

        # a new recorder in the same directory continues the log.csv instead of replacing it
        later = Recorder(directory)
        improved = later.epoch(make_record(4, 1.4, 0.15))
        rows = len((directory / "log.csv").read_text().splitlines()) - 1
        print(f"new recorder, epoch(4) -> improved {improved}, log.csv rows {rows}")
        assert improved == ["val_loss"] and rows == 4

        # the bests of the earlier epochs are kept, and the time left counts only the epochs of this run
        print("\nsummary(100) of the new recorder")
        later.summary(100)
        later.finish()
        result = json.loads((directory / "result.json").read_text())
        print(f"\nresult.json -> best_val_loss epoch {result['best_val_loss']['epoch']}, best_map50_95 epoch {result['best_map50_95']['epoch']}")
        assert result["best_val_loss"]["epoch"] == 4 and result["best_map50_95"]["epoch"] == 3

        # an epoch trained again after a crash replaces the recorded one, and the bests follow the remaining epochs
        again = Recorder(directory)
        improved = again.epoch(make_record(3, 1.9, 0.05))
        epochs = [int(line.split(",")[0]) for line in (directory / "log.csv").read_text().splitlines()[1:]]
        again.finish()
        result = json.loads((directory / "result.json").read_text())
        print(f"\nepoch(3) again -> epochs in log.csv {epochs}, improved {improved}")
        print(f"result.json -> best_val_loss epoch {result['best_val_loss']['epoch']}, best_map50_95 epoch {result['best_map50_95']['epoch']}")
        assert epochs == [1, 2, 3] and improved == [] and result["best_val_loss"]["epoch"] == 2 and result["best_map50_95"]["epoch"] == 1

        # the log is replaced as a whole, so no half-written file is left
        print(f"files -> {sorted(path.name for path in directory.iterdir())}")
        assert not (directory / "log.tmp").exists()

        # a directory without a log.csv starts empty
        with tempfile.TemporaryDirectory() as other:
            fresh = Recorder(Path(other))
            assert fresh.epoch(make_record(1, 2.0, 0.10)) == ["val_loss", "map50_95"]
            print(f"\nnew directory, epoch(1) -> log.csv rows {len((Path(other) / 'log.csv').read_text().splitlines()) - 1}")


if __name__ == "__main__":
    main()
