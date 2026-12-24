from dataclasses import dataclass
from pathlib import Path
import io
import re
import sys
import time

from ruamel.yaml import YAML, YAMLError

from .process import CONFIG as PROCESS_CONFIG, Devices, Processes, Trainings, find_config

CONFIG = {
    "name_pattern": r"[A-Za-z0-9_-]+",
    "interval": 2
}


@dataclass
class ScheduleInfo:
    """Schedule with the state of each of its trainings."""
    name: str
    running: bool
    devices: list[str]
    configs: list[str]
    states: list[str]


def check_schedule(schedule: object, path: Path) -> None:
    """Refuse a schedule that does not have one or more different devices and configs, and nothing else.

    Args:
        schedule: schedule as read from a file.
        path: schedule file, named in the error messages.
    """
    if not isinstance(schedule, dict) or set(schedule) != {"devices", "configs"}:
        raise ValueError(f"{path} must have devices and configs, and nothing else")

    for key in ("devices", "configs"):
        values = schedule[key]

        if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values) or len(set(values)) != len(values):
            raise ValueError(f"{key} of {path.stem} must be a list of one or more different names")


def read_schedule(path: Path) -> dict:
    """Read a schedule file, refusing a missing file and a file that is not a valid schedule.

    Args:
        path: schedule file with devices and configs.

    Returns:
        The schedule, with the lists devices and configs.
    """
    if not path.exists():
        raise ValueError(f"no schedule file {path}")

    try:
        schedule = YAML(typ="safe").load(path.read_text(encoding="utf-8"))
    except YAMLError as error:
        raise ValueError(f"{path} is not valid yaml: {error}")

    check_schedule(schedule, path)
    return schedule


class Schedules:
    """Schedules that run the trainings of their configs one after another on their devices."""

    def __init__(self) -> None:
        """Set the processes that the schedules run as, the trainings they start and the directory of the schedule files."""
        self.processes = Processes()
        self.trainings = Trainings()
        self.devices = Devices()
        self.schedules_dir = Path(PROCESS_CONFIG["schedules_dir"])

    def save(self, name: str, devices: list[str], configs: list[str]) -> None:
        """Write a schedule file, which a running schedule reads again at its next check.

        Args:
            name: schedule name, with letters, digits, underscores and hyphens.
            devices: devices that the schedule trains on, one training on each.
            configs: config names in the order they are trained.
        """
        if not re.fullmatch(CONFIG["name_pattern"], name):
            raise ValueError(f"invalid name {name!r}, expected letters, digits, underscores and hyphens")

        path = self.schedules_dir / f"{name}.yaml"
        schedule = {"devices": devices, "configs": configs}
        check_schedule(schedule, path)

        for config in configs:
            find_config(config)

        text = io.StringIO()
        YAML().dump(schedule, text)
        self.schedules_dir.mkdir(parents=True, exist_ok=True)

        # written in one step, so that a running schedule never reads half of it
        temp = path.with_suffix(".tmp")
        temp.write_text(text.getvalue(), encoding="utf-8")
        temp.replace(path)

    def start(self, name: str) -> None:
        """Start a schedule in the background, which resumes its stopped trainings first.

        Args:
            name: schedule name.
        """
        read_schedule(self.schedules_dir / f"{name}.yaml")
        self.processes.start(f"schedule.{name}", ["-m", "supervisor.schedule", name])

    def stop(self, name: str) -> None:
        """Stop a schedule and the trainings it started, which it resumes when it starts again.

        Args:
            name: schedule name.
        """
        owner = f"schedule.{name}"
        infos = self.processes.list()

        if not any(info.name == owner for info in infos):
            raise ValueError(f"schedule {name} has not started")

        # the schedule first, so that it does not start another training meanwhile
        self.processes.stop(owner)

        for info in infos:
            if info.owner == owner and info.running:
                self.trainings.stop(info.name)

    def delete(self, name: str) -> None:
        """Delete a schedule and the files of its process, refusing one that runs.

        Args:
            name: schedule name.
        """
        infos = {info.name: info for info in self.list()}

        if name not in infos:
            raise ValueError(f"no schedule {name}")

        if infos[name].running:
            raise ValueError(f"{name} is running")

        self.processes.delete(f"schedule.{name}", log=True)
        (self.schedules_dir / f"{name}.yaml").unlink()

    def list(self) -> list[ScheduleInfo]:
        """List the schedule files by name, with whether each runs and the state of each training."""
        if not self.schedules_dir.exists():
            return []

        running = {info.name for info in self.processes.list() if info.running}
        schedules = []

        for path in sorted(self.schedules_dir.glob("*.yaml")):
            schedule = read_schedule(path)
            states = [self.trainings.state(config) for config in schedule["configs"]]
            schedules.append(ScheduleInfo(path.stem, f"schedule.{path.stem}" in running, schedule["devices"], schedule["configs"], states))

        return schedules

    def run(self, name: str) -> None:
        """Train the configs of a schedule on its free devices until none is left, as the process that start starts.

        Args:
            name: schedule name.
        """
        path = self.schedules_dir / f"{name}.yaml"
        trainings = self.trainings
        owner = f"schedule.{name}"

        # configs started by this run with their last state, which are not started again even when stopped
        started = {}

        while True:
            schedule = read_schedule(path)
            states = {config: trainings.state(config) for config in [*schedule["configs"], *started]}

            # report the trainings of this run that ended, also the ones taken out of the schedule
            for config in started:
                if started[config] == "training" and states[config] != "training":
                    print(f"{config}: {states[config]}")

                started[config] = states[config]

            # stopped ones resume first, then the new ones, each in the order of the schedule
            candidates = [c for c in schedule["configs"] if states[c] == "stopped" and c not in started]
            candidates += [c for c in schedule["configs"] if states[c] == "new" and c not in started]
            busy = self.devices.busy()
            free = [device for device in schedule["devices"] if device not in busy]

            for device, config in zip(free, candidates):
                try:
                    trainings.start(config, device, owner)
                    started[config] = "training"
                    print(f"{config}: started on {device}")
                except ValueError as error:
                    started[config] = "failed"
                    print(f"{config}: not started, {error}")

            if len(candidates) <= len(free) and "training" not in started.values():
                print("Finished.")
                return

            time.sleep(CONFIG["interval"])


def main():
    """Run a schedule, as the process that Schedules.start starts.

    Usage: python -m supervisor.schedule <schedule_name>
    """
    # read the arguments
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m supervisor.schedule <schedule_name>")

    Schedules().run(sys.argv[1])


if __name__ == "__main__":
    main()
