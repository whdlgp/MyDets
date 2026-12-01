from pathlib import Path
import codecs
import json
import time

from engine.common.tree import Tree
from supervisor.process import CONFIG as PROCESS_CONFIG, Devices, Processes, Trainings
from supervisor.schedule import Schedules

CONFIG = {
    "log_interval": 0.5
}


def start_training(name: str, device: str | None = None) -> None:
    """Start the training of a config in the background.

    Args:
        name: config name.
        device: device to train on. None for the default of the engine.
    """
    Trainings().start(name, device)
    print(f"Started: {name}")


def stop_training(name: str) -> None:
    """Stop a training, which resumes from its last.pt when it starts again.

    Args:
        name: config name.
    """
    Trainings().stop(name)
    print(f"Stopped: {name}")


def list_trainings() -> None:
    """Print every training with its state, device and progress."""
    infos = Trainings().list()

    if not infos:
        print("No trainings.")
        return

    sections = []

    for info in infos:
        status_path = Path(PROCESS_CONFIG["runs_dir"]) / info.name / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else None
        rows = [("state", info.state), ("device", info.device or "-")]

        # the engine publishes the epoch while it trains
        if info.state == "training" and status and "epoch" in status["values"]:
            rows.append(("progress", f"{status['state']} epoch {status['values']['epoch']}/{status['values']['epochs']}"))

        sections.append((info.name, rows))

    print(Tree("Trainings", sections))


def show_log(name: str) -> None:
    """Print the output of a process, and keep printing what it writes until it ends.

    Args:
        name: process name, such as a config name for a training or schedule.<name> for a schedule.
    """
    path = Path(PROCESS_CONFIG["processes_dir"]) / f"{name}.log"

    if Path(name).name != name or not path.exists():
        raise ValueError(f"no output of {name}")

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    position = 0

    while True:
        # the state is read before the file, so that the last output is not missed
        running = any(info.name == name and info.running for info in Processes().list())

        with path.open("rb") as file:
            file.seek(position)
            data = file.read()

        position += len(data)
        print(decoder.decode(data, final=not running), end="", flush=True)

        if not running:
            return

        time.sleep(CONFIG["log_interval"])


def save_schedule(name: str, devices: list[str], configs: list[str]) -> None:
    """Create or change a schedule, also while it runs.

    Args:
        name: schedule name.
        devices: devices to train on, one training on each.
        configs: config names in the order they are trained.
    """
    Schedules().save(name, devices, configs)
    print(f"Saved: {name}")


def start_schedule(name: str) -> None:
    """Start a schedule in the background.

    Args:
        name: schedule name.
    """
    Schedules().start(name)
    print(f"Started: {name}")


def stop_schedule(name: str) -> None:
    """Stop a schedule and the trainings it started.

    Args:
        name: schedule name.
    """
    Schedules().stop(name)
    print(f"Stopped: {name}")


def list_schedules() -> None:
    """Print every schedule with its devices and the state of each training."""
    infos = Schedules().list()

    if not infos:
        print("No schedules.")
        return

    sections = [(f"{info.name} ({'running' if info.running else 'stopped'})", [("devices", ", ".join(info.devices)), *zip(info.configs, info.states)]) for info in infos]
    print(Tree("Schedules", sections))


def list_devices() -> None:
    """Print the devices of this machine and the process that uses each."""
    devices = Devices()
    busy = devices.busy()
    rows = [(device, "free") for device in devices.available()] + [(device, f"used by {name}") for device, name in busy.items()]
    print(Tree("Devices", [("devices", rows)]))
