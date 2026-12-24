from dataclasses import dataclass


@dataclass
class ScheduleInfo:
    """Schedule with the state of each of its trainings."""
    name: str
    running: bool
    devices: list[str]
    configs: list[str]
    states: list[str]


class Schedules:
    """Schedules that run the trainings of their configs one after another on their devices."""

    def __init__(self) -> None:
        """Set the processes that the schedules run as, the trainings they start and the directory of the schedule files."""
        ...

    def save(self, name: str, devices: list[str], configs: list[str]) -> None:
        """Write a schedule file, which a running schedule reads again at its next check.

        Args:
            name: schedule name, with letters, digits, underscores and hyphens.
            devices: devices that the schedule trains on, one training on each.
            configs: config names in the order they are trained.
        """
        ...

    def start(self, name: str) -> None:
        """Start a schedule in the background, which resumes its stopped trainings first.

        Args:
            name: schedule name.
        """
        ...

    def stop(self, name: str) -> None:
        """Stop a schedule and the trainings it started, which it resumes when it starts again.

        Args:
            name: schedule name.
        """
        ...

    def delete(self, name: str) -> None:
        """Delete a schedule and the files of its process, refusing one that runs.

        Args:
            name: schedule name.
        """
        ...

    def list(self) -> list[ScheduleInfo]:
        """List the schedule files by name, with whether each runs and the state of each training."""
        ...

    def run(self, name: str) -> None:
        """Train the configs of a schedule on its free devices until none is left, as the process that start starts.

        Args:
            name: schedule name.
        """
        ...
