from dataclasses import dataclass
from pathlib import Path

from nicegui import ui

from supervisor.process import CONFIG as PROCESS_CONFIG, find_config
from webui.common.components import Table, confirm, empty_state, icon_button, menu_button, page_header, pill, run_command, secondary_button, stop_click
from webui.common.config_editor import ConfigEditor
from webui.common.configs import delete_config, is_editable, list_configs, read_config, summarize
from webui.common.layout import frame
from webui.common.watch import Watcher

CONFIG = {
    "columns": [
        ("Name", "minmax(220px, 1fr)"),
        ("Model", "minmax(260px, 2fr)"),
        ("", "110px"),
        ("", "250px")
    ]
}


@dataclass
class ConfigRow:
    """One config as the list shows it."""
    name: str
    summary: str
    editable: bool
    preset: bool


def read_rows() -> list[ConfigRow]:
    """Read every config with what the list shows of it."""
    return [ConfigRow(name, summarize(read_config(name)), is_editable(name), find_config(name).parent == Path(PROCESS_CONFIG["configs_dir"])) for name in list_configs()]


class ConfigsPage:
    """Every config, editable until it is trained and copied always, each opening the config editor."""

    def __init__(self) -> None:
        """Draw the page and keep the list up to date."""
        self.rows = read_rows()

        with page_header("Configs", "A preset or a trained config is not changed: copy it to train a variation"):
            menu_button("New config", "add", list_configs, self.copy, "Start from", primary=True)

        self.table = ui.column().classes("card w-full gap-0 overflow-x-auto")
        self.draw()
        self.watcher = Watcher(read_rows, self.update, self.rows)

    def update(self, rows: list[ConfigRow]) -> None:
        """Draw the list again with new rows."""
        self.rows = rows
        self.draw()

    def draw(self) -> None:
        """Draw a row per config."""
        self.table.clear()

        with self.table:
            if not self.rows:
                empty_state("tune", "No configs", "Put a config in configs/ to start.")
                return

            table = Table(CONFIG["columns"])

            for row in self.rows:
                self.draw_row(table, row)

    def draw_row(self, table: Table, row: ConfigRow) -> None:
        """Draw one config, which opens the editor on a click."""
        with table.row(lambda: self.open(row)):
            ui.label(row.name).classes("font-semibold mono text-[13px] truncate")
            ui.label(row.summary).classes("text-[13px] muted truncate")

            if row.editable:
                pill("editable", "accent")
            elif row.preset:
                pill("preset", "warn")
            else:
                pill("trained", "warn")

            with stop_click(ui.row().classes("justify-end gap-2 no-wrap")):
                secondary_button("Edit" if row.editable else "View", "edit" if row.editable else "visibility", lambda: self.open(row))
                secondary_button("Copy", "content_copy", lambda: self.copy(row.name))
                icon_button("delete_outline", "Delete", lambda: self.ask_delete(row.name)).set_enabled(not row.preset)

    def open(self, row: ConfigRow) -> None:
        """Open a config in the editor, read only once it is trained."""
        ConfigEditor(row.name, read_config(row.name), editable=row.editable, new=False, on_saved=self.saved)

    def copy(self, name: str) -> None:
        """Open a copy of a config as a new config."""
        ConfigEditor(f"{name}_copy", read_config(name), editable=True, new=True, on_saved=self.saved)

    def ask_delete(self, name: str) -> None:
        """Ask before deleting a config."""
        confirm(f"Delete {name}? This can not be undone. The results of its training stay.", "Delete", lambda: self.delete(name))

    def delete(self, name: str) -> None:
        """Delete a config."""
        if run_command(lambda: delete_config(name), f"Deleted {name}"):
            self.watcher.refresh()

    def saved(self, name: str) -> None:
        """Draw the list now, after a config was saved."""
        self.watcher.refresh()


@ui.page("/configs")
def configs_page() -> None:
    """List the configs."""
    with frame("/configs"):
        ConfigsPage()
