from nicegui import ui

from supervisor.schedule import ScheduleInfo, Schedules
from webui.common.components import Section, confirm, danger_button, empty_state, icon_button, menu_button, multi_select, page_header, primary_button, progress_bar, run_command, state_pill
from webui.common.configs import list_configs
from webui.common.devices import list_all_devices
from webui.common.layout import frame
from webui.common.processes import read_output
from webui.common.runs import read_progress
from webui.common.watch import Watcher

CONFIG = {
    "console_lines": 200
}


def find_schedule(name: str) -> ScheduleInfo | None:
    """Return a schedule by name, None when there is no such schedule."""
    return next((info for info in Schedules().list() if info.name == name), None)


def read_fractions(configs: list[str]) -> dict[str, float]:
    """Return the finished part of the training of each config, from 0 to 1."""
    fractions = {}

    for config in configs:
        progress = read_progress(config)
        fractions[config] = progress.fraction if progress else 0.0

    return fractions


class SchedulePage:
    """One schedule: its trainings in order, editable and saved also while it runs, and its output."""

    def __init__(self, name: str) -> None:
        """Draw the page.

        Args:
            name: schedule name.
        """
        self.name = name
        info = find_schedule(name)

        if info is None:
            empty_state("search_off", f"No schedule {name}")
            return

        # the edit stays until it is saved, while the states and the progress keep updating
        self.configs = list(info.configs)
        self.states = dict(zip(info.configs, info.states))
        self.fractions = read_fractions(self.configs)
        self.running = info.running
        self.bars = {}

        self.header = ui.column().classes("w-full gap-1")
        self.draw_header()
        self.draw_trainings(info.devices)
        self.draw_output()
        self.watcher = Watcher(self.read, self.update, (info, self.fractions))

    def draw_header(self) -> None:
        """Draw the name, the state and the start or stop button."""
        self.header.clear()

        with self.header, page_header(self.name, "Trainings run in order on the chosen devices", ("Schedules", "/schedules"), "running" if self.running else "stopped"):
            if self.running:
                danger_button("Stop", "stop", self.ask_stop)
            else:
                primary_button("Start", "play_arrow", self.start)

    def draw_trainings(self, devices: list[str]) -> None:
        """Draw the trainings of the edit with the devices and the buttons to change them."""
        section = Section("Trainings", "In the order they start, stopped ones resume first")

        with section.actions:
            primary_button("Save", "save", self.save)

        with section:
            self.items = ui.column().classes("w-full gap-2")

            with ui.row().classes("w-full items-end gap-4"):
                self.devices = multi_select(list_all_devices(), "Devices", devices).classes("w-80")
                menu_button("Add config", "add", list_configs, self.add)

        self.draw_items()

    def draw_output(self) -> None:
        """Draw the output of the schedule process."""
        with Section("Output", "Output of the schedule process"):
            self.console = ui.label().classes("console w-full max-h-96")

        Watcher(lambda: read_output(f"schedule.{self.name}", lines=CONFIG["console_lines"]), self.show_output)

    def draw_items(self) -> None:
        """Draw the trainings of the edit in order, with their state and progress."""
        self.items.clear()
        self.bars = {}

        with self.items:
            if not self.configs:
                ui.label("No trainings. Add a config.").classes("muted")

            for index, config in enumerate(self.configs):
                self.draw_item(index, config)

    def draw_item(self, index: int, config: str) -> None:
        """Draw one training of the schedule with its buttons."""
        with ui.row().classes("box w-full items-center gap-4 no-wrap"):
            ui.label(str(index + 1)).classes("box-kind w-5")
            ui.link(config, f"/trainings/{config}").classes("item-link font-semibold w-56 truncate")
            state_pill(self.states.get(config, "new"))
            self.bars[config] = progress_bar(self.fractions.get(config, 0.0), "grow")
            icon_button("arrow_upward", "Move up", lambda: self.move(index, -1)).set_enabled(index > 0)
            icon_button("arrow_downward", "Move down", lambda: self.move(index, 1)).set_enabled(index < len(self.configs) - 1)
            icon_button("delete_outline", "Remove", lambda: self.remove(index))

    # updates

    def read(self) -> tuple[ScheduleInfo | None, dict[str, float]]:
        """Read the schedule and the progress of the trainings of the edit."""
        return find_schedule(self.name), read_fractions(self.configs)

    def update(self, view: tuple[ScheduleInfo | None, dict[str, float]]) -> None:
        """Draw the new states, progress and running state, keeping the edit and the buttons under the pointer."""
        info, self.fractions = view

        if info is None:
            return

        states = dict(zip(info.configs, info.states))

        if states != self.states:
            self.states = states
            self.draw_items()

        for config, bar in self.bars.items():
            bar.set_value(self.fractions.get(config, 0.0))

        if info.running != self.running:
            self.running = info.running
            self.draw_header()

    def show_output(self, output: str) -> None:
        """Draw the output of the schedule."""
        self.console.set_text(output or "No output yet")

    # edit

    def add(self, config: str) -> None:
        """Add a config at the end, once."""
        if config not in self.configs:
            self.configs.append(config)
            self.draw_items()

    async def move(self, index: int, step: int) -> None:
        """Move a training up or down."""
        self.configs[index], self.configs[index + step] = self.configs[index + step], self.configs[index]
        await self.redraw_items()

    async def remove(self, index: int) -> None:
        """Remove a training."""
        del self.configs[index]
        await self.redraw_items()

    async def redraw_items(self) -> None:
        """Draw the trainings again after a button of one of them was clicked."""
        # removing the element with the focus makes the browser scroll away, so the focus is dropped first
        await ui.run_javascript("document.activeElement?.blur()")
        self.draw_items()

    def save(self) -> None:
        """Save the edit, which a running schedule reads at its next check."""
        run_command(lambda: Schedules().save(self.name, self.devices.value, self.configs), f"Saved {self.name}")

    # actions

    def start(self) -> None:
        """Start the schedule."""
        if run_command(lambda: Schedules().start(self.name), f"Started {self.name}"):
            self.watcher.refresh()

    def ask_stop(self) -> None:
        """Ask before stopping the schedule and its trainings."""
        confirm(f"Stop {self.name} and its trainings? They resume when it starts again.", "Stop", self.stop)

    def stop(self) -> None:
        """Stop the schedule and its trainings."""
        if run_command(lambda: Schedules().stop(self.name), f"Stopped {self.name}"):
            self.watcher.refresh()


@ui.page("/schedules/{name}")
def schedule_page(name: str) -> None:
    """Show one schedule."""
    with frame("/schedules"):
        SchedulePage(name)
