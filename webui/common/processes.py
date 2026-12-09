from datetime import datetime
from pathlib import Path

from supervisor.process import CONFIG as PROCESS_CONFIG, ProcessInfo, Processes


def find_process(name: str) -> ProcessInfo | None:
    """Return the process of a name that has a state file, None when it has none."""
    return next((info for info in Processes().list() if info.name == name), None)


def elapsed_seconds(info: ProcessInfo) -> int:
    """Return the seconds since a process started."""
    return int((datetime.now().astimezone() - datetime.fromisoformat(info.started)).total_seconds())


def output_path(name: str) -> Path:
    """Return the file that a process writes its output to."""
    return Path(PROCESS_CONFIG["processes_dir"]) / f"{name}.log"


def output_size(name: str) -> int:
    """Return the size of the output of a process, 0 when it has none, to read only what comes after it."""
    path = output_path(name)
    return path.stat().st_size if path.exists() else 0


def read_output(name: str, start: int = 0, lines: int | None = None) -> str:
    """Return the output of a process, as a terminal shows it.

    Args:
        name: process name.
        start: byte offset to read from, such as the size before the last start. Defaults to 0.
        lines: number of last lines to return. None for all of them.

    Returns:
        The output, empty when there is none.
    """
    path = output_path(name)

    if not path.exists():
        return ""

    with path.open("rb") as file:
        file.seek(start)
        text = file.read().decode("utf-8", errors="replace")

    # keep each line after its last carriage return, as for a progress bar
    shown = [line.rsplit("\r", 1)[-1] for line in text.replace("\r\n", "\n").removesuffix("\n").split("\n")]
    return "\n".join(shown[-lines:] if lines else shown)
