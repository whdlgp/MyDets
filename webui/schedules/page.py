from nicegui import ui

from supervisor.schedule import ScheduleInfo, Schedules
from webui.common.components import Dialog, Table, confirm, danger_button, empty_state, icon_button, multi_select, page_header, primary_button, progress_bar, run_command, secondary_button, state_pill, stop_click, text_button
from webui.common.configs import list_configs
from webui.common.devices import list_all_devices
from webui.common.layout import frame
from webui.common.watch import Watcher
import webui.schedules.detail.page  # noqa: F401, registers the page of a schedule

CONFIG = {
    "columns": [
        ("Status", "110px"),
        ("Name", "minmax(160px, 1fr)"),
        ("Devices", "minmax(140px, 1fr)"),
        ("Trainings", "200px"),
        ("", "150px")
    ]
}


class SchedulesPage:
    """Every schedule with the progress of its trainings, each opening its page."""

    def __init__(self) -> None:
        """Draw the page and keep the list up to date."""
        self.infos = Schedules().list()

        with page_header("Schedules", "Trainings run one after another on chosen devices"):
            primary_button("New schedule", "add", NewScheduleDialog)

        self.table = ui.column().classes("card w-full gap-0 overflow-x-auto")
        self.draw()
        self.watcher = Watcher(Schedules().list, self.update, self.infos)

    def update(self, infos: list[ScheduleInfo]) -> None:
        """Draw the list again with new schedules."""
        self.infos = infos
        self.draw()

    def draw(self) -> None:
        """Draw a row per schedule."""
        self.table.clear()

        with self.table:
            if not self.infos:
                empty_state("event_repeat", "No schedules yet", "A schedule trains its configs in order on its devices.")
                return

            table = Table(CONFIG["columns"])

            for info in self.infos:
                self.draw_row(table, info)

    def draw_row(self, table: Table, info: ScheduleInfo) -> None:
        """Draw one schedule, which opens its page on a click."""
        done = info.states.count("done")

        with table.row(lambda: ui.navigate.to(f"/schedules/{info.name}")):
            state_pill("running" if info.running else "stopped")
            ui.label(info.name).classes("font-semibold truncate")
            ui.label(", ".join(info.devices)).classes("mono text-xs muted")

            with ui.row().classes("items-center gap-2 no-wrap"):
                progress_bar(done / len(info.states))
                ui.label(f"{done} / {len(info.states)} done").classes("text-xs muted")

            with stop_click(ui.row().classes("justify-end no-wrap")):
                if info.running:
                    danger_button("Stop", "stop", lambda: self.ask_stop(info.name))
                else:
                    secondary_button("Start", "play_arrow", lambda: self.start(info.name))
                    icon_button("delete_outline", "Delete", lambda: self.ask_delete(info.name))

    def start(self, name: str) -> None:
        """Start a schedule."""
        if run_command(lambda: Schedules().start(name), f"Started {name}"):
            self.watcher.refresh()

    def ask_stop(self, name: str) -> None:
        """Ask before stopping a schedule and its trainings."""
        confirm(f"Stop {name} and its trainings? They resume when it starts again.", "Stop", lambda: self.stop(name))

    def stop(self, name: str) -> None:
        """Stop a schedule and its trainings."""
        if run_command(lambda: Schedules().stop(name), f"Stopped {name}"):
            self.watcher.refresh()

    def ask_delete(self, name: str) -> None:
        """Ask before deleting a schedule."""
        confirm(f"Delete {name}? This can not be undone. Its trainings stay.", "Delete", lambda: self.delete(name))

    def delete(self, name: str) -> None:
        """Delete a schedule."""
        if run_command(lambda: Schedules().delete(name), f"Deleted {name}"):
            self.watcher.refresh()


class NewScheduleDialog:
    """Name, devices and configs of a new schedule, which opens once it is saved."""

    def __init__(self) -> None:
        """Draw the window and open it."""
        devices = list_all_devices()

        with Dialog("New schedule", "The order of the trainings can be changed on its page", "w-[460px]") as self.dialog:
            self.name = ui.input("Name").classes("w-full")
            self.devices = multi_select(devices, "Devices", devices[:1]).classes("w-full")
            self.configs = multi_select(list_configs(), "Configs, in the order they train", []).classes("w-full")

        with self.dialog.buttons:
            text_button("Cancel", self.dialog.close)
            primary_button("Save", "save", self.save)

        self.dialog.open()

    def save(self) -> None:
        """Save the schedule and open its page, refusing a name that a schedule has."""
        name = self.name.value.strip()

        if any(info.name == name for info in Schedules().list()):
            ui.notify(f"{name} already exists", type="negative")
            return

        if run_command(lambda: Schedules().save(name, self.devices.value, self.configs.value), f"Saved {name}"):
            ui.navigate.to(f"/schedules/{name}")
            self.dialog.close()


@ui.page("/schedules")
def schedules_page() -> None:
    """List the schedules."""
    with frame("/schedules"):
        SchedulesPage()
