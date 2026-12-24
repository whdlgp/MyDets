from pathlib import Path
from typing import Callable
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from ruamel.yaml import YAML
import psutil

from supervisor.process import CONFIG as PROCESS_CONFIG, Devices, ProcessInfo, Processes, Trainings
from tests.engine.fake_dataset import CONFIG as FAKE_CONFIG, make_dataset

CONFIG = {
    "prefix": f"supervisor_test_{os.getpid()}",
    "timeout": 300,
    "long": "import time; time.sleep(120)",
    "parent": "import subprocess, sys, time; child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); print(child.pid); time.sleep(120)",
    "stop_timeout": 5,
    "base_config": "configs/fake.yaml",
    "images": {"train": 10, "val": 10}
}


def wait_for(condition: Callable[[], object], timeout: float = CONFIG["timeout"]) -> None:
    """Wait until a condition is true, and fail after a timeout.

    Args:
        condition: function that returns a true value when the wait is over.
        timeout: seconds to wait. Defaults to CONFIG["timeout"].
    """
    deadline = time.monotonic() + timeout

    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.1)


def info(name: str) -> ProcessInfo:
    """Return the ProcessInfo of a name."""
    return next(i for i in Processes().list() if i.name == name)


def read_console(name: str) -> str:
    """Read the console file of a process as text, empty when there is none yet."""
    path = Path(PROCESS_CONFIG["processes_dir"]) / f"{name}.log"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def is_alive(pid: int) -> bool:
    """Tell whether a process runs, a zombie that waits to be reaped not counted."""
    return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE


def write_config(name: str, dataset_dir: Path, epochs: int) -> None:
    """Write a config of a short training on the cpu in the configs directory, from the base config.

    Args:
        name: config name.
        dataset_dir: dataset of the training, which may not exist to make the training fail.
        epochs: number of epochs.
    """
    yaml = YAML()
    config = yaml.load(Path(CONFIG["base_config"]))
    config["train"].update({"dataset_dir": str(dataset_dir), "epochs": epochs, "warmup_epochs": 1, "freeze_epochs": 0, "num_workers": 0})
    config["train"]["transforms"] = [{"epochs": [0, epochs], "transforms": config["train"]["transforms"][0]["transforms"]}]

    with (Path(PROCESS_CONFIG["configs_dir"]) / f"{name}.yaml").open("w") as file:
        yaml.dump(config, file)


def clean_up() -> None:
    """Stop the processes of the tests and delete every file they made, whose names have the prefix."""
    prefix = CONFIG["prefix"]
    processes = Processes()

    for item in processes.list():
        if prefix in item.name:
            processes.stop(item.name)

    for key, pattern in [("processes_dir", f"*{prefix}*"), ("schedules_dir", f"{prefix}*"), ("configs_dir", f"{prefix}*"), ("runs_dir", f"{prefix}*")]:
        for path in Path(PROCESS_CONFIG[key]).glob(pattern):
            wait_for(lambda: delete(path))


def delete(path: Path) -> bool:
    """Delete a file or a directory, and tell whether it is gone.

    On windows the real python under the python of a virtual environment ends a moment after it, and holds its console file until then.
    """
    try:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    except PermissionError:
        return False

    return True


def main():
    """Run the tests with names that have a prefix, and delete what they made.

    Usage: uv run python -m tests.supervisor.process
    """
    try:
        test_processes()
        test_devices()

        with tempfile.TemporaryDirectory() as tmp:
            test_trainings(Path(tmp))
    finally:
        clean_up()

    assert not [i for i in Processes().list() if CONFIG["prefix"] in i.name]
    print("\nok")


def test_processes() -> None:
    """Start, stop and list plain commands."""
    processes = Processes()
    root = processes.root
    normal, on_cpu, busy, parent, reused, detached = [f"{CONFIG['prefix']}_{s}" for s in ["normal", "on_cpu", "busy", "parent", "reused", "detached"]]

    # a command runs to its end, with its output and errors in the console file
    processes.start(normal, ["-c", "import sys, time; print('hello'); print('한글'); print('error', file=sys.stderr); time.sleep(1)"])
    assert info(normal).running
    wait_for(lambda: not info(normal).running)
    assert read_console(normal).splitlines() == ["hello", "한글", "error"]
    assert (root / f"{normal}.json").exists() and not list(root.glob(f"{normal}*.tmp"))
    print(f"normal: ended, console {read_console(normal).splitlines()}")

    # starting again appends the output, on a new line after a run that ended in the middle of one
    processes.start(normal, ["-c", "print('again')"])
    wait_for(lambda: not info(normal).running)
    assert read_console(normal).splitlines()[-1] == "again"
    processes.start(normal, ["-c", "print('cut', end='')"])
    wait_for(lambda: not info(normal).running)
    processes.start(normal, ["-c", "print('after')"])
    wait_for(lambda: not info(normal).running)
    assert read_console(normal).splitlines()[-3:] == ["again", "cut", "after"]

    # the device is appended to the command
    processes.start(on_cpu, ["-c", "import sys; print(sys.argv)"], "cpu")
    wait_for(lambda: not info(on_cpu).running)
    assert "'--device', 'cpu'" in read_console(on_cpu)
    assert info(on_cpu).owner is None and info(on_cpu).device == "cpu" and info(on_cpu).command == ["-c", "import sys; print(sys.argv)"]

    # refused requests change nothing
    processes.start(busy, ["-c", CONFIG["long"]], "cpu")
    before = sorted(p.name for p in root.iterdir())
    refused = [
        lambda: processes.start("", ["-c", "pass"]),
        lambda: processes.start("..", ["-c", "pass"]),
        lambda: processes.start("a/b", ["-c", "pass"]),
        lambda: processes.start(busy, ["-c", "pass"]),
        lambda: processes.start(f"{CONFIG['prefix']}_other", ["-c", "pass"], "cpu"),
        lambda: processes.stop(f"{CONFIG['prefix']}_none"),
        lambda: processes.stop(f"../{busy}")
    ]

    for call in refused:
        try:
            call()
            raise AssertionError("a wrong request was accepted")
        except ValueError as error:
            print(f"refused: {error}")

    assert sorted(p.name for p in root.iterdir()) == before

    # stop ends the process and deletes its state file, also for one that ended already
    pid = json.loads((root / f"{busy}.json").read_text())["pid"]
    processes.stop(busy)
    assert not is_alive(pid) and not (root / f"{busy}.json").exists()

    # stop also ends the children of the process, such as data loader workers
    processes.start(parent, ["-c", CONFIG["parent"]])
    wait_for(lambda: read_console(parent).strip())
    child = int(read_console(parent))
    assert is_alive(child)
    processes.stop(parent)
    wait_for(lambda: not is_alive(child), CONFIG["stop_timeout"])
    processes.stop(normal)
    assert not (root / f"{normal}.json").exists()
    print("stop: the process, its child and the state file are gone")

    # a state file with the id of another process is not running
    processes.start(reused, ["-c", "pass"])
    wait_for(lambda: not info(reused).running)
    record = json.loads((root / f"{reused}.json").read_text())
    record["pid"] = os.getpid()
    (root / f"{reused}.json").write_text(json.dumps(record))
    assert not info(reused).running
    print("pid reuse: not running")

    # the process goes on when the caller ends
    code = f"from supervisor.process import Processes; Processes().start({detached!r}, ['-c', 'import time; time.sleep(3)'])"
    subprocess.run([sys.executable, "-c", code], check=True)
    assert info(detached).running
    wait_for(lambda: not info(detached).running)
    print("detach: still running after the caller ended")
    clean_up()


def test_devices() -> None:
    """Check the devices of the machine, the ones in use and the available ones."""
    devices = Devices()
    holder = f"{CONFIG['prefix']}_holder"
    names = devices.list()
    assert names[-1] == "cpu" and len(set(names)) == len(names)
    assert "cpu" not in devices.busy() and "cpu" in devices.available()
    Processes().start(holder, ["-c", CONFIG["long"]], "cpu")

    # a device in use stays in the list but leaves the available ones
    assert devices.busy()["cpu"] == holder and "cpu" not in devices.available()
    assert devices.list() == names
    Processes().stop(holder)
    assert "cpu" not in devices.busy() and "cpu" in devices.available()
    print(f"devices: {names}")
    clean_up()


def test_trainings(tmp_dir: Path) -> None:
    """Run real trainings on the cpu and check their states.

    Args:
        tmp_dir: temporary directory for the dataset.
    """
    FAKE_CONFIG["images"] = CONFIG["images"]
    make_dataset(tmp_dir / "data")
    processes = Processes()
    trainings = Trainings()
    runs_dir = Path(PROCESS_CONFIG["runs_dir"])
    good, broken, long, owner = [f"{CONFIG['prefix']}_{s}" for s in ["good", "broken", "long", "owner"]]
    write_config(good, tmp_dir / "data", 1)
    write_config(broken, tmp_dir / "missing", 1)
    write_config(long, tmp_dir / "data", 50)
    assert trainings.state(good) == "new"

    try:
        trainings.start(f"{CONFIG['prefix']}_nothing", "cpu")
        raise AssertionError("a missing config was started")
    except ValueError as error:
        print(f"refused: {error}")

    # a training that ends with a result is done, in the runs directory
    trainings.start(good, "cpu")
    assert trainings.state(good) == "training" and info(good).command[-2:] == ["--runs-dir", str(runs_dir)]
    wait_for(lambda: trainings.state(good) != "training")
    assert trainings.state(good) == "done" and (runs_dir / good / "result.json").exists()

    try:
        trainings.start(good, "cpu")
        raise AssertionError("a done training was started")
    except ValueError as error:
        print(f"refused: {error}")

    # a training that ends without a result is failed
    trainings.start(broken, "cpu")
    wait_for(lambda: trainings.state(broken) != "training")
    assert trainings.state(broken) == "failed" and "Traceback" in read_console(broken)

    # a training that a running process started can not be stopped alone
    processes.start(owner, ["-c", CONFIG["long"]])
    trainings.start(long, "cpu", owner)
    assert info(long).owner == owner

    try:
        trainings.stop(long)
        raise AssertionError("a training of a running owner was stopped")
    except ValueError as error:
        print(f"refused: {error}")

    # a stopped training with a last.pt is stopped
    wait_for(lambda: (runs_dir / long / "last.pt").exists())
    processes.stop(owner)
    trainings.stop(long)
    assert trainings.state(long) == "stopped"

    listed = {t.name: (t.state, t.device) for t in trainings.list() if t.name.startswith(CONFIG["prefix"])}
    assert listed == {good: ("done", "cpu"), broken: ("failed", "cpu"), long: ("stopped", None)}
    print(f"trainings: {listed}")

    # delete refuses a path, a missing training and one whose prediction runs, and changes nothing
    predict = f"predict.{good}"
    processes.start(predict, ["-c", CONFIG["long"]])
    before = sorted(runs_dir.rglob("*"))

    for name in ["", "..", f"{good}/..", f"{CONFIG['prefix']}_nothing", good]:
        try:
            trainings.delete(name)
            raise AssertionError(f"{name!r} was deleted")
        except ValueError as error:
            print(f"refused: {error}")

    assert sorted(runs_dir.rglob("*")) == before
    processes.stop(predict)
    wait_for(lambda: delete(processes.root / f"{predict}.log"))

    # delete removes only that training with its process files, and its config stays
    others = [path for path in before if path.relative_to(runs_dir).parts[0] != good]
    trainings.delete(good)
    trainings.delete(broken)
    assert sorted(runs_dir.rglob("*")) == others and trainings.state(good) == trainings.state(broken) == "new"
    assert not list(processes.root.glob(f"*{good}.*")) and (Path(PROCESS_CONFIG["configs_dir"]) / f"{good}.yaml").exists()
    print("delete: the output and the process files are gone, the config and the other trainings stay")


if __name__ == "__main__":
    main()
