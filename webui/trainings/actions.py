from collections.abc import Callable
from typing import Any

from nicegui import ui

from supervisor.process import Trainings
from webui.common.components import confirm, danger_button, icon_button, run_command
from webui.common.devices import device_menu


class TrainingActions:
    """Stop button of a running training, or start menu of one that can start and delete button."""

    def __init__(self, name: str, state: str, on_done: Callable[[], Any], primary: bool = True) -> None:
        """Draw the button that fits the state.

        Args:
            name: training name.
            state: state of the training.
            on_done: function called after the training started or stopped.
            primary: whether the start button is filled, which a button in a list row is not. Defaults to True.
        """
        self.name = name
        self.on_done = on_done

        if state == "training":
            danger_button("Stop", "stop", self.ask_stop)
        elif state in ("new", "stopped", "failed"):
            device_menu("Start" if state == "new" else "Resume", self.start, primary)

        if state != "training":
            icon_button("delete_outline", "Delete", self.ask_delete)

    def start(self, device: str) -> None:
        """Start the training on a device."""
        if run_command(lambda: Trainings().start(self.name, device), f"Started {self.name} on {device}"):
            self.on_done()

    def ask_stop(self) -> None:
        """Ask before stopping the training."""
        confirm(f"Stop {self.name}? It resumes from its last epoch when it starts again.", "Stop", self.stop)

    def stop(self) -> None:
        """Stop the training."""
        if run_command(lambda: Trainings().stop(self.name), f"Stopped {self.name}"):
            self.on_done()

    def ask_delete(self) -> None:
        """Ask before deleting the training."""
        confirm(f"Delete {self.name}? This can not be undone. Its weights and results are deleted, its config stays.", "Delete", self.delete)

    def delete(self) -> None:
        """Delete the training and go to the list, since its page is gone."""
        if run_command(lambda: Trainings().delete(self.name)):
            ui.navigate.to("/trainings")
