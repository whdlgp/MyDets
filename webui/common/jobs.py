from collections.abc import Callable
from typing import Any

from nicegui import ui

from webui.common.components import run_command
from webui.common.processes import elapsed_seconds, find_process, output_size, read_output
from webui.common.watch import Watcher

CONFIG = {
    "lines": 40
}


class Job:
    """Engine command run as a background process, shown with its elapsed time and its output."""

    def __init__(self, process: str, on_finished: Callable[[], Any] | None = None) -> None:
        """Draw the state of the command, which goes on when the page closes and shows again on a new page.

        Args:
            process: process name of the command, such as predict.<training name>.
            on_finished: function called when the command ends. None for nothing.
        """
        self.process = process
        self.on_finished = on_finished
        info = find_process(process)
        self.running = info is not None and info.running
        self.waiting = False
        self.offset = 0

        with ui.column().classes("w-full gap-2"):
            with ui.row().classes("items-center gap-2"):
                self.spinner = ui.spinner(size="18px")
                self.icon = ui.icon("check_circle", size="18px").classes("muted")
                self.status = ui.label("Not run yet").classes("muted")

            self.console = ui.label().classes("console w-full max-h-72")

        self.spinner.set_visibility(self.running)
        self.icon.set_visibility(False)
        self.console.set_visibility(False)
        Watcher(self.read, self.show)

    def run(self, command: Callable[[], Any], done: str) -> None:
        """Start the command and show what it writes from now on.

        Args:
            command: function that starts the process, refused with ValueError.
            done: message shown when it starts.
        """
        offset = output_size(self.process)

        if run_command(command, done):
            self.offset = offset
            self.waiting = True

    def read(self) -> tuple[bool, int, str]:
        """Return whether the command runs, its elapsed seconds and its output since the start."""
        info = find_process(self.process)
        running = info is not None and info.running
        elapsed = elapsed_seconds(info) if running else 0
        return running, elapsed, read_output(self.process, self.offset, CONFIG["lines"])

    def show(self, state: tuple[bool, int, str]) -> None:
        """Draw the state that read returned, and report the end of the command."""
        running, elapsed, output = state

        # it ended if this page started it or saw it run, and it no longer runs
        ended = not running and (self.waiting or self.running)
        self.running = running

        if not running and not ended and not self.console.visible:
            return

        self.spinner.set_visibility(running)
        self.icon.set_visibility(not running)
        self.status.set_text(f"Running · {elapsed}s" if running else "Finished")
        self.console.set_visibility(True)
        self.console.set_text(output or "Waiting for output…")

        if ended:
            self.waiting = False

            if self.on_finished:
                self.on_finished()
