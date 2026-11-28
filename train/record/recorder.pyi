from pathlib import Path

from train.record.structures import EpochRecord


class Recorder:
    """Records of a training, saved in its output directory."""

    def __init__(self, directory: Path) -> None:
        """Initialize the recorder.

        Args:
            directory: output directory to save the files in, whose log.csv is continued when it already has one.
        """
        ...

    def state(self, name: str, values: dict[str, float]) -> None:
        """Publish the current state and its values, replacing the previous ones.

        Args:
            name: name of the state of the trainer, such as "TRAIN".
            values: values to show in that state, such as the epoch, step and loss of the TRAIN state.
        """
        ...

    def epoch(self, record: EpochRecord) -> list[str]:
        """Add the record of an epoch, update the bests and save the log and the curves.

        An epoch that is already recorded is replaced together with the later ones.

        Args:
            record: losses, mAP and time of the epoch.

        Returns:
            Names of the values that became the best, val_loss and map50_95.
        """
        ...

    def summary(self, epochs: int) -> None:
        """Print the latest epoch as a tree: its losses, mAP, the bests, the time and the time left.

        Args:
            epochs: number of epochs to train, for the time left.
        """
        ...

    def finish(self) -> None:
        """Save the records of the two bests when the training is over."""
        ...
