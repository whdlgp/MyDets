from dataclasses import dataclass
from pathlib import Path
import argparse
import copy
import re
import sys
import time

from ruamel.yaml import YAML

from runtools.processes import check_name, find_process, read_pid, start_process, stop_process
from runtools.runs import RUNS_DIR, find_config, list_busy_devices, read_status, start_train
from shared.output_directory import OutputDirectory

SCHEDULE_DIR = Path("schedules")
CONFIG = {
    "states": ["pending", "running", "paused", "done", "failed"],
    "max_attempts": 3,
    "interval": 5
}


@dataclass
class ScheduleSummary:
    """Name, state and progress of a schedule file, or the error that makes it unreadable."""
    name: str
    state: str
    runner: bool
    paused: bool
    devices: list[str]
    total: int
    done: int
    error: str | None


def check_schedule(schedule: object, path: Path) -> None:
    """Refuse a schedule with missing, unknown or invalid values.

    Args:
        schedule: schedule with devices, paused and trainings. Each training has config, status and attempts.
        path: schedule file, named in the error messages.
    """
    if not isinstance(schedule, dict) or set(schedule) != {"devices", "paused", "trainings"}:
        raise ValueError(f"{path} must have devices, paused and trainings, and nothing else")

    devices = schedule["devices"]

    if not isinstance(devices, list) or not devices or not all(isinstance(d, str) and re.fullmatch(r"cpu|cuda:\d+", d) for d in devices):
        raise ValueError(f"devices in {path} must be a list of cuda:<index> or cpu")

    if not isinstance(schedule["paused"], bool):
        raise ValueError(f"paused in {path} must be true or false")

    if not isinstance(schedule["trainings"], list):
        raise ValueError(f"trainings in {path} must be a list")

    for i, training in enumerate(schedule["trainings"], 1):
        if not isinstance(training, dict) or set(training) != {"config", "status", "attempts"}:
            raise ValueError(f"training {i} in {path} must have config, status and attempts, and nothing else")

        if not isinstance(training["config"], str):
            raise ValueError(f"config of training {i} in {path} must be a config name")

        check_name(training["config"])

        if training["status"] not in CONFIG["states"]:
            raise ValueError(f"status of training {i} in {path} must be one of {', '.join(CONFIG['states'])}")

        if not isinstance(training["attempts"], int) or isinstance(training["attempts"], bool) or training["attempts"] < 0:
            raise ValueError(f"attempts of training {i} in {path} must be a number from 0")

    names = [training["config"] for training in schedule["trainings"]]

    if len(set(names)) != len(names):
        raise ValueError(f"{path} has a config more than once")


def load_schedule(path: Path) -> dict:
    """Read a schedule file, refusing missing, unknown and invalid values.

    Args:
        path: schedule file.

    Returns:
        The schedule as read.
    """
    if not Path(path).exists():
        raise ValueError(f"no schedule file {path}")

    schedule = YAML(typ="safe").load(Path(path).read_text())
    check_schedule(schedule, path)
    return schedule


def save_schedule(path: Path, schedule: dict) -> None:
    """Write a schedule file, refusing a schedule with invalid values.

    Args:
        path: schedule file.
        schedule: schedule to write, in the form load_schedule returns.
    """
    check_schedule(schedule, path)
    yaml = YAML()
    yaml.default_flow_style = False

    with Path(path).open("w", encoding="utf-8") as f:
        yaml.dump(schedule, f)


def update_states(trainings: list[dict]) -> None:
    """Set the running trainings that ended to done or failed, from their real state.

    Args:
        trainings: trainings of a schedule, changed in place.
    """
    for training in trainings:
        if training["status"] != "running":
            continue

        state = read_status(RUNS_DIR / training["config"]).state

        if state == "done":
            training["status"] = "done"
            print(f"{training['config']}: done")
        elif state != "training":
            training["status"] = "failed"
            training["attempts"] += 1
            print(f"{training['config']}: failed, attempt {training['attempts']} of {CONFIG['max_attempts']}")


def step(path: Path) -> bool:
    """Update the states of a schedule and start trainings on the free devices, once.

    Args:
        path: schedule file.

    Returns:
        Whether the schedule has something left to run, which is False when it is paused.
    """
    schedule = load_schedule(path)
    original = copy.deepcopy(schedule)
    trainings = schedule["trainings"]

    if schedule["paused"]:
        return False

    update_states(trainings)

    # paused first, then failed, then pending, each in the order of the file
    retryable = [t for t in trainings if t["status"] == "failed" and t["attempts"] < CONFIG["max_attempts"]]
    order = [t for t in trainings if t["status"] == "paused"] + retryable + [t for t in trainings if t["status"] == "pending"]
    busy = list_busy_devices()
    free = [device for device in schedule["devices"] if device not in busy]

    for device, training in zip(free, order):
        name = training["config"]
        config_path = find_config(name)

        # start_train refuses a missing config
        try:
            start_train(config_path or Path(f"{name}.yaml"), device, path.stem)
            training["status"] = "running"
            print(f"{name}: started on {device}")
        except ValueError as error:
            training["status"] = "failed"
            training["attempts"] += 1
            print(f"{name}: could not start, {error}")

    if schedule != original:
        save_schedule(path, schedule)

    return any(t["status"] in ("running", "paused", "pending") or (t["status"] == "failed" and t["attempts"] < CONFIG["max_attempts"]) for t in trainings)


def start_runner(path: Path) -> bool:
    """Start the runner of a schedule in the background, which keeps going when the caller stops.

    Args:
        path: schedule file.

    Returns:
        False when its runner is already running.
    """
    load_schedule(path)
    pid_path = Path(path).with_suffix(".pid")

    if find_process(pid_path):
        return False

    start_process(["-m", "runtools.schedule", str(path)], Path(path).with_suffix(".log"), pid_path, {})
    return True


def pause_schedule(path: Path) -> None:
    """Pause a schedule: stop its running trainings, which keep last.pt, and start nothing until it is resumed.

    Args:
        path: schedule file.
    """
    schedule = load_schedule(path)

    if schedule["paused"]:
        raise ValueError(f"{path} is already paused")

    update_states(schedule["trainings"])
    running = [t for t in schedule["trainings"] if t["status"] == "running"]

    # the file changes first, so that the runner does not take the stopped trainings for failed ones
    schedule["paused"] = True

    for training in running:
        training["status"] = "paused"

    save_schedule(path, schedule)

    for training in running:
        stop_process(OutputDirectory(RUNS_DIR / training["config"]).pid)
        print(f"{training['config']}: paused")


def resume_schedule(path: Path) -> None:
    """Resume a paused schedule: start its runner again, which starts the paused trainings first.

    Args:
        path: schedule file.
    """
    schedule = load_schedule(path)

    if not schedule["paused"]:
        raise ValueError(f"{path} is not paused")

    schedule["paused"] = False
    save_schedule(path, schedule)
    start_runner(path)


def get_state(schedule: dict, runner: bool) -> str:
    """Return the state of a schedule.

    Args:
        schedule: schedule as load_schedule returns.
        runner: whether its runner is running.

    Returns:
        paused, running when its runner runs, idle when something is left to run but no runner runs, otherwise done.
    """
    if schedule["paused"]:
        return "paused"

    if runner:
        return "running"

    return "idle" if any(t["status"] in ("running", "paused", "pending") or (t["status"] == "failed" and t["attempts"] < CONFIG["max_attempts"]) for t in schedule["trainings"]) else "done"


def create_schedule(name: str, devices: list[str]) -> Path:
    """Create an empty schedule file in schedules/.

    Args:
        name: file name without the extension, with letters, digits, underscores and hyphens.
        devices: cuda:<index> or cpu, the devices that the schedule runs trainings on.

    Returns:
        Path of the new file.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"invalid name {name}, expected letters, digits, underscores and hyphens")

    path = SCHEDULE_DIR / f"{name}.yaml"

    if path.exists():
        raise ValueError(f"{path} already exists")

    SCHEDULE_DIR.mkdir(exist_ok=True)
    save_schedule(path, {"devices": devices, "paused": False, "trainings": []})
    return path


def update_schedule(path: Path, devices: list[str], configs: list[str], reset: list[str]) -> None:
    """Change the devices and the list of trainings of a schedule, keeping the state of the trainings that stay.

    Args:
        path: schedule file.
        devices: cuda:<index> or cpu, the devices of the schedule.
        configs: config names in the new order. A new one starts as pending, and a running or done one cannot be left out.
        reset: failed configs to make pending again with no attempts.
    """
    schedule = load_schedule(path)
    current = {t["config"]: t for t in schedule["trainings"]}
    locked = [name for name, t in current.items() if t["status"] in ("running", "done") and name not in configs]

    if locked:
        raise ValueError(f"cannot remove {', '.join(locked)}, which is running or done")

    trainings = []

    for name in configs:
        training = current.get(name, {"config": name, "status": "pending", "attempts": 0})

        if name in reset and training["status"] == "failed":
            training = {"config": name, "status": "pending", "attempts": 0}

        trainings.append(training)

    schedule["devices"] = devices
    schedule["trainings"] = trainings
    save_schedule(path, schedule)


def list_schedules() -> list[ScheduleSummary]:
    """Read every schedule file in schedules/, keeping the ones that cannot be read with their error."""
    summaries = []

    for path in sorted(SCHEDULE_DIR.glob("*.yaml")) if SCHEDULE_DIR.is_dir() else []:
        runner = find_process(path.with_suffix(".pid")) is not None

        try:
            data = load_schedule(path)
        except ValueError as error:
            summaries.append(ScheduleSummary(path.stem, "error", runner, False, [], 0, 0, str(error)))
            continue

        done = sum(t["status"] == "done" for t in data["trainings"])
        summaries.append(ScheduleSummary(path.stem, get_state(data, runner), runner, data["paused"], data["devices"], len(data["trainings"]), done, None))

    return summaries


def schedule():
    """List the schedules, run one in the background, show its state, pause it or resume it.

    Usage: schedule list | run | status | pause | resume <schedule file>
    """
    parser = argparse.ArgumentParser(description="Run trainings one after another on the devices of a schedule file.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help=f"list the schedule files in {SCHEDULE_DIR}")

    for command, help_text in [("run", "start the schedule in the background"), ("status", "show the state of the schedule"), ("pause", "stop the running trainings and start nothing"), ("resume", "start the paused trainings again, then the others")]:
        commands.add_parser(command, help=help_text).add_argument("file", type=Path, help="schedule file")

    args = parser.parse_args()

    if args.command == "list":
        print(f"{'name':24s} {'runner':11s} {'paused':6s} {'done':>7s}")

        for s in list_schedules():
            print(f"{s.name:24s} {'running' if s.runner else 'not running':11s} {str(s.paused).lower():6s} {f'{s.done}/{s.total}':>7s}" + (f"  error: {s.error}" if s.error else ""))

    elif args.command == "run":
        if load_schedule(args.file)["paused"]:
            raise ValueError(f"{args.file} is paused, resume it instead")

        if not start_runner(args.file):
            raise ValueError(f"{args.file} is already running")

        print(f"Started: {args.file}")

    elif args.command == "status":
        data = load_schedule(args.file)
        pid_path = Path(args.file).with_suffix(".pid")
        runner = f"running, pid {read_pid(pid_path)['pid']}" if find_process(pid_path) else "not running"
        print(f"{args.file}\n├─ runner   {runner}\n├─ paused   {str(data['paused']).lower()}\n└─ devices  {', '.join(data['devices'])}\n")
        print(f"{'config':32s} {'status':8s} {'attempts':>8s} {'epoch':>9s}")

        for t in data["trainings"]:
            output_dir = RUNS_DIR / t["config"]
            epoch = "-"

            if output_dir.is_dir():
                progress = read_status(output_dir)
                epoch = f"{progress.epoch}/{progress.epochs}"

            print(f"{t['config']:32s} {t['status']:8s} {t['attempts']:>8d} {epoch:>9s}")

    elif args.command == "pause":
        pause_schedule(args.file)
        print(f"Paused: {args.file}")

    elif args.command == "resume":
        resume_schedule(args.file)
        print(f"Resumed: {args.file}")

    else:
        raise ValueError(f"unknown command {args.command}")


def main():
    """Run a schedule until nothing is left to run, the way the background runner does.

    Usage: python -m runtools.schedule <schedule file>
    """
    path = Path(sys.argv[1])

    while step(path):
        time.sleep(CONFIG["interval"])

    print("Finished.")


if __name__ == "__main__":
    main()
