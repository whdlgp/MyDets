from pathlib import Path
import json
import os
import subprocess
import sys

import psutil


def check_name(name: str) -> str:
    """Return a folder name as it is, refusing a path that leaves the folder it is looked up in.

    Args:
        name: folder name, such as the name of a training or a dataset.

    Returns:
        The same name.
    """
    if name in ("", ".", "..") or Path(name).name != name:
        raise ValueError(f"invalid name {name}, expected a folder name without a path")

    return name


def read_pid(pid_path: Path) -> dict | None:
    """Read a pid file, the process id, creation time and device that the process starter saved, None without one."""
    return json.loads(pid_path.read_text()) if pid_path.exists() else None


def find_process(pid_path: Path) -> psutil.Process | None:
    """Return the process of a pid file, None when it is not running."""
    info = read_pid(pid_path)

    if info is None or not psutil.pid_exists(info["pid"]):
        return None

    try:
        process = psutil.Process(info["pid"])

        # another process may have taken the id after the process ended, and on linux an ended child stays as a zombie until its parent exits
        if abs(process.create_time() - info["create_time"]) >= 1 or process.status() == psutil.STATUS_ZOMBIE:
            return None
    except psutil.NoSuchProcess:
        return None

    return process


def start_process(arguments: list[str], console: Path, pid_path: Path, extra: dict) -> None:
    """Start a python script of the project detached from the caller, with its output in a console file.

    Args:
        arguments: arguments of python, such as -m and a module name, or a script and its arguments.
        console: file that gets the output of the script.
        pid_path: file that keeps the process id and creation time, to find the process again later.
        extra: other values kept in the pid file, such as the device.
    """
    # the child writes at once, in utf-8 on windows, and the progress bars less often
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "TQDM_MININTERVAL": "5"}
    detach = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}

    # the child keeps its own handle of the console file
    with console.open("a", encoding="utf-8") as stdout:
        process = subprocess.Popen([sys.executable, *arguments], stdout=stdout, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, **detach)

    info = {"pid": process.pid, "create_time": psutil.Process(process.pid).create_time(), **extra}
    pid_path.write_text(json.dumps(info))


def stop_process(pid_path: Path) -> None:
    """Stop the process of a pid file with its children, such as data loader workers, and remove the pid file."""
    process = find_process(pid_path)

    if process is not None:
        processes = [*process.children(recursive=True), process]

        for p in processes:
            p.terminate()

        psutil.wait_procs(processes, timeout=10)

    pid_path.unlink(missing_ok=True)
