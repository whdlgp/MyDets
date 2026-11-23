from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
import argparse
import codecs
import csv
import re
import sys
import time

from runtools.processes import check_name, find_process, read_pid, start_process, stop_process
from shared.output_directory import OutputDirectory
from shared.settings import read_config

RUNS_DIR = Path("runs")
CONFIG_DIRS = [Path("configs/user"), Path("configs")]


@dataclass
class TrainStatus:
    """State and progress of a training, read from its output directory."""
    name: str
    state: str
    epoch: int
    epochs: int
    best_map: float | None
    elapsed: float
    device: str | None
    model: str


def read_log(output: OutputDirectory) -> list[dict[str, float]]:
    """Read log.csv, one record per finished epoch, empty when there is none."""
    if not output.log.exists():
        return []

    with output.log.open(newline="") as f:
        rows = list(csv.DictReader(f))

    # the training rewrites the whole file every epoch, so the last row may be cut while it writes
    return [{k: float(v) for k, v in row.items()} for row in rows if None not in row.values() and "" not in row.values()]


def read_status(output_dir: Path) -> TrainStatus:
    """Read the state and the progress of a training.

    Args:
        output_dir: output directory of the training.

    Returns:
        Status, with the state training, done, failed, stopped or new.
    """
    output = OutputDirectory(output_dir)
    config = read_config(output.config) if output.config.exists() else {}
    log = read_log(output)
    info = read_pid(output.pid)

    # a pid file left without its process means the training ended without the stop button
    if find_process(output.pid):
        state = "training"
    elif output.result.exists():
        state = "done"
    elif info is not None:
        state = "failed"
    elif output.last.exists():
        state = "stopped"
    else:
        state = "new"

    model = config.get("model", {})
    model_name = " · ".join(model[block]["type"] for block in ["backbone", "neck", "head"] if block in model)
    best_map = max((row["map50_95"] for row in log), default=None)
    epochs = config.get("train", {}).get("epochs", 0)
    return TrainStatus(output.path.name, state, len(log), epochs, best_map, sum(row["time"] for row in log), info["device"] if info else None, model_name)


def list_statuses() -> list[TrainStatus]:
    """Read the status of every training in runs/."""
    if not RUNS_DIR.is_dir():
        return []

    return [read_status(path) for path in sorted(RUNS_DIR.iterdir()) if (path / "config.yaml").exists() or (path / "train.pid").exists()]


def list_busy_devices() -> dict[str, str]:
    """Return the devices that running trainings use, with the training name of each."""
    busy = {}

    for path in sorted(RUNS_DIR.iterdir()) if RUNS_DIR.is_dir() else []:
        output = OutputDirectory(path)

        if find_process(output.pid):
            busy[read_pid(output.pid)["device"]] = path.name

    return busy


def find_config(name: str) -> Path | None:
    """Return the config file of a name in configs/user/ or configs/, None when there is none."""
    check_name(name)
    return next((path for folder in CONFIG_DIRS if (path := folder / f"{name}.yaml").exists()), None)


def start_train(config_path: Path, device: str, schedule: str | None = None, debug: bool = False) -> None:
    """Start train on a config, detached from the caller so that it keeps going when the caller stops.

    Args:
        config_path: config to train, whose last.pt is resumed if there is one.
        device: cuda:<index> or cpu, refused when a running training uses it.
        schedule: name of the schedule that starts this training, which then cannot be stopped alone.
        debug: whether to show where a NaN first occurs, which is much slower.
    """
    if not Path(config_path).exists():
        raise ValueError(f"no config {config_path}")

    if not re.fullmatch(r"cpu|cuda:\d+", device):
        raise ValueError(f"unknown device {device}, expected cuda:<index> or cpu")

    output = OutputDirectory.from_config(config_path)
    busy = list_busy_devices()

    if find_process(output.pid):
        raise ValueError(f"{output.path.name} is already running")

    if device in busy:
        raise ValueError(f"{device} is in use by {busy[device]}")

    output.path.mkdir(parents=True, exist_ok=True)
    command = ["-m", "tasks.train", str(config_path), "--device", device]

    if debug:
        command.append("--debug")

    start_process(command, output.console, output.pid, {"device": device, **({"schedule": schedule} if schedule else {})})


def resume_train(name: str, device: str) -> None:
    """Start the training of a name again from its config, which continues from last.pt when there is one.

    Args:
        name: training name, the folder name in runs/.
        device: cuda:<index> or cpu.
    """
    config_path = find_config(name)

    if config_path is None:
        raise ValueError(f"no config {name}.yaml in {' or '.join(str(folder) for folder in CONFIG_DIRS)}")

    start_train(config_path, device)


def stop_train(name: str) -> bool:
    """Stop the training of a name with its children and remove its pid file.

    Args:
        name: training name, the folder name in runs/.

    Returns:
        Whether it was running.
    """
    pid_path = OutputDirectory(RUNS_DIR / check_name(name)).pid
    running = find_process(pid_path) is not None

    schedule = read_pid(pid_path).get("schedule") if running else None

    if schedule:
        raise ValueError(f"{name} belongs to schedule {schedule}, pause the schedule instead")

    stop_process(pid_path)
    return running


def choose_device(device: str | None) -> str:
    """Return the given device, or the first gpu when available and cpu otherwise.

    Args:
        device: cuda:<index> or cpu, None for the default.
    """
    if device is not None:
        return device

    # the default device needs torch, which the other commands do not load
    from runtools.devices import default_device

    return default_device()


def train():
    """Start a training on a config in the background, which continues from last.pt when there is one.

    Usage: train configs\\<config>.yaml [--device cuda:1] [--debug]
    """
    parser = argparse.ArgumentParser(description="Start a training in the background.")
    parser.add_argument("config", type=Path, help="config file, such as configs\\<config>.yaml")
    parser.add_argument("--device", help="cuda:<index> or cpu, the first gpu when available by default")
    parser.add_argument("--debug", action="store_true", help="show where a NaN first occurs, which is much slower")
    args = parser.parse_args()
    device = choose_device(args.device)
    start_train(args.config, device, debug=args.debug)
    output = OutputDirectory.from_config(args.config)
    print(f"Started: {output.path} on {device}, pid {read_pid(output.pid)['pid']}")


def follow_log(name: str) -> None:
    """Print the recent output of a training and follow it until the training ends, or until interrupted.

    Args:
        name: training name, the folder name in runs/.
    """
    output = OutputDirectory(RUNS_DIR / check_name(name))

    if not output.path.is_dir():
        raise ValueError(f"no training {name} in {RUNS_DIR}")

    info = read_pid(output.pid) if find_process(output.pid) else None
    print(f"{name}: running on {info['device']}, pid {info['pid']}. Ctrl+C closes only this viewer.\n" if info else f"{name}: not running\n")
    position = max(output.console.stat().st_size - 4000, 0) if output.console.exists() else 0
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    try:
        while True:
            # the process is checked before the file is read, so that its last output is not missed
            running = find_process(output.pid) is not None

            if output.console.exists():
                with output.console.open("rb") as f:
                    f.seek(position)
                    data = f.read()

                position += len(data)
                sys.stdout.write(decoder.decode(data))
                sys.stdout.flush()

            if not running:
                break

            time.sleep(0.5)
    except KeyboardInterrupt:
        return

    print("\nFinished.")


def runs():
    """List the trainings in runs/, show the status of one, follow the output of one, stop one or resume one.

    Usage: runs list | status <name> | log <name> | stop <name> | resume <name> [--device cuda:1]
    """
    parser = argparse.ArgumentParser(description="Manage the trainings in runs/.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the trainings with their state")
    status_parser = commands.add_parser("status", help="show the state and the progress of a training")
    status_parser.add_argument("name", help="training name, the folder name in runs/")
    log_parser = commands.add_parser("log", help="show the output of a training as it grows, until it ends")
    log_parser.add_argument("name", help="training name, the folder name in runs/")
    stop_parser = commands.add_parser("stop", help="stop a training and its child processes")
    stop_parser.add_argument("name", help="training name, the folder name in runs/")
    resume_parser = commands.add_parser("resume", help="start a stopped training again, from last.pt when there is one")
    resume_parser.add_argument("name", help="training name, the folder name in runs/")
    resume_parser.add_argument("--device", help="cuda:<index> or cpu, the first gpu when available by default")
    args = parser.parse_args()

    if args.command == "list":
        statuses = list_statuses()
        print(f"{'name':32s} {'state':9s} {'epoch':>9s} {'mAP50-95':>9s}  device")

        for s in statuses:
            best = f"{s.best_map:.3f}" if s.best_map is not None else "-"
            print(f"{s.name:32s} {s.state:9s} {f'{s.epoch}/{s.epochs}':>9s} {best:>9s}  {s.device or '-'}")

    elif args.command == "status":
        path = RUNS_DIR / check_name(args.name)

        if not path.is_dir():
            raise ValueError(f"no training {args.name} in {RUNS_DIR}")

        s = read_status(path)
        best = f"{s.best_map:.3f}" if s.best_map is not None else "-"
        print(f"{s.name}\n├─ state    {s.state}\n├─ epoch    {s.epoch}/{s.epochs}\n├─ mAP50-95 {best}\n├─ elapsed  {timedelta(seconds=int(s.elapsed))}\n├─ device   {s.device or '-'}\n└─ model    {s.model or '-'}")

    elif args.command == "log":
        follow_log(args.name)

    elif args.command == "stop":
        print(f"Stopped: {args.name}" if stop_train(args.name) else f"Not running: {args.name}")

    elif args.command == "resume":
        device = choose_device(args.device)
        resume_train(args.name, device)
        print(f"Started: {RUNS_DIR / args.name} on {device}, pid {read_pid(OutputDirectory(RUNS_DIR / args.name).pid)['pid']}")

    else:
        raise ValueError(f"unknown command {args.command}")
