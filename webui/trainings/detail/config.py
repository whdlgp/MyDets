from nicegui import ui

from webui.common.components import Section, code_view, empty_state, primary_button, secondary_button
from webui.common.config_editor import ConfigEditor
from webui.common.runs import read_run_config
from webui.common.watch import Watcher


class ConfigPanel:
    """Config that a training used, which can be copied to train a variation."""

    def __init__(self, name: str) -> None:
        """Draw the panel, which waits for the copy of the config of a training that is starting.

        Args:
            name: training name.
        """
        self.name = name
        self.text = read_run_config(name)
        section = Section("Config", "config.yaml copied when the training started")

        with section.actions:
            secondary_button("Open", "visibility", self.open)
            primary_button("Copy to a new config", "content_copy", self.copy)

        with section:
            self.view = ui.column().classes("w-full")

        self.draw(self.text)
        Watcher(lambda: read_run_config(name), self.draw, self.text)

    def draw(self, text: str | None) -> None:
        """Draw the config, or that it has not been copied yet."""
        self.text = text
        self.view.clear()

        with self.view:
            if text is None:
                empty_state("hourglass_empty", "Not copied yet", "The config is copied when the training starts.")
            else:
                code_view(text)

    def open(self) -> None:
        """Show the config in the editor, read only."""
        if self.text:
            ConfigEditor(self.name, self.text, editable=False, new=False)

    def copy(self) -> None:
        """Open the config as a new config to edit, going to the configs page once it is saved."""
        if self.text:
            ConfigEditor(f"{self.name}_copy", self.text, editable=True, new=True, on_saved=self.open_configs)

    def open_configs(self, name: str) -> None:
        """Go to the configs page, where the saved copy is."""
        ui.navigate.to("/configs")
