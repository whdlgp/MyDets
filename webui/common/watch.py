from collections.abc import Callable
from typing import Any

from nicegui import run, ui

CONFIG = {
    "interval": 1
}


class Watcher:
    """Reads a value every second in a worker thread, and calls on_change only when it changed."""

    def __init__(self, read: Callable[[], Any], on_change: Callable[[Any], Any], initial: Any = None) -> None:
        """Start watching.

        Drawing only on a change keeps buttons from being replaced under the pointer.

        Args:
            read: function that returns the value, such as the rows of a log.csv.
            on_change: function called with the new value.
            initial: value already drawn, so that the first read draws only when it differs. None for nothing drawn.
        """
        self.read = read
        self.on_change = on_change
        self.last = initial
        ui.timer(CONFIG["interval"], self.check)

    async def check(self) -> None:
        """Read the value and call on_change when it changed."""
        self.show(await run.io_bound(self.read))

    def refresh(self) -> None:
        """Read and draw now, such as after a button changed what is watched."""
        self.show(self.read())

    def show(self, value: Any) -> None:
        """Call on_change with a value that differs from the last one."""
        if value != self.last:
            self.last = value
            self.on_change(value)
