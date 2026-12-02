from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProcessInfo:
    """Process with a state file."""
    name: str
    running: bool
    command: list[str]
    device: str | None
    owner: str | None
    started: str
    console: Path


@dataclass
class TrainInfo:
    """Training with its state."""
    name: str
    state: str
    device: str | None


class Processes:
    """Python commands started in the background, with a state file of each."""

    def __init__(self) -> None:
        """Set the directory of <name>.json and <name>.log of each process, created by the first start."""
        ...

    def start(self, name: str, command: list[str], device: str | None = ..., owner: str | None = ...) -> None:
        """Start a python command detached from the terminal, and write its state file.

        Args:
            name: process name, which names its files.
            command: arguments of python, such as ["-m", "engine.train", "configs/a.yaml"].
            device: device that the command runs on, appended as --device. None for a command that needs no device.
            owner: name of the process that starts this one, such as schedule.night. None when a person starts it.
        """
        ...

    def stop(self, name: str) -> None:
        """Stop a process if it runs, and delete its state file.

        Args:
            name: process name.
        """
        ...

    def list(self) -> list[ProcessInfo]:
        """List the processes with a state file, by name."""
        ...


class Devices:
    """Devices and the processes that use them."""

    def __init__(self) -> None:
        """Set the processes whose devices are in use while they run."""
        ...

    def busy(self) -> dict[str, str]:
        """Map the devices that running processes use to the name of the process."""
        ...

    def available(self) -> list[str]:
        """List the devices of this machine that no running process uses, such as cuda:0 or cpu."""
        ...

    def list(self) -> list[str]:
        """List the devices of this machine, such as cuda:0 or cpu, the cuda devices first."""
        ...


class Trainings:
    """Trainings of the configs, as processes named after them."""

    def __init__(self) -> None:
        """Set the processes that the trainings run as, the directory of the configs and the directory of their outputs."""
        ...

    def start(self, name: str, device: str | None = ..., owner: str | None = ...) -> None:
        """Start the training of a config, which resumes from its last.pt when there is one.

        Args:
            name: config name.
            device: device to train on. None for the default of the engine.
            owner: name of the process that starts the training, such as schedule.night. None when a person starts it.
        """
        ...

    def stop(self, name: str) -> None:
        """Stop a training, which keeps its last.pt to resume from, refusing one that a running schedule started.

        Args:
            name: config name.
        """
        ...

    def state(self, name: str) -> str:
        """Judge the state of a training from its state file and its output.

        Args:
            name: config name.

        Returns:
            training, done, failed when it ended by itself without a result, stopped when it has a last.pt, or new.
        """
        ...

    def list(self) -> list[TrainInfo]:
        """List the trainings with their state, by name: the ones in the runs directory and the ones started that have no output yet."""
        ...
