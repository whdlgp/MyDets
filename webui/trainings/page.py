from dataclasses import dataclass

from nicegui import ui

from supervisor.process import Trainings
from webui.common.components import Dialog, Table, chip, empty_state, format_seconds, page_header, progress_bar, run_command, state_pill, stop_click
from webui.common.configs import list_configs, read_config, summarize
from webui.common.devices import device_menu
from webui.common.layout import frame
from webui.common.runs import read_history, read_progress, read_run_config
from webui.common.watch import Watcher
from webui.trainings.actions import TrainingActions
import webui.trainings.detail.page  # noqa: F401, registers the page of a training

CONFIG = {
    "states": ["training", "stopped", "done", "failed", "new"],
    "columns": [
        ("Status", "110px"),
        ("Name", "minmax(160px, 1.4fr)"),
        ("Model", "minmax(200px, 2fr)"),
        ("Device", "70px"),
        ("Progress", "150px"),
        ("Best mAP", "80px"),
        ("Time", "80px"),
        ("", "110px")
    ]
}


@dataclass
class TrainingRow:
    """One training as the list shows it."""
    name: str
    state: str
    device: str
    summary: str
    epoch: int
    epochs: int
    best_map: float | None
    seconds: float


def read_rows() -> list[TrainingRow]:
    """Read every training with what the list shows of it."""
    rows = []

    for info in Trainings().list():
        text = read_run_config(info.name)
        summary = summarize(text) if text else "—"
        progress = read_progress(info.name)
        epoch, epochs = (progress.epoch, progress.epochs) if progress else (0, 0)
        history = read_history(info.name)
        best_map = max((row["map50_95"] for row in history), default=None)
        seconds = sum(row["time"] for row in history)
        rows.append(TrainingRow(info.name, info.state, info.device or "—", summary, epoch, epochs, best_map, seconds))

    return rows


class TrainingsPage:
    """Every training with its state and progress, filtered by state, each opening its page."""

    def __init__(self) -> None:
        """Draw the page and keep the list up to date."""
        self.filter = "all"
        self.rows = read_rows()

        with page_header("Trainings", "Every training in runs/, with its progress"):
            device_menu("New training", StartDialog)

        self.chips = ui.row().classes("gap-2")
        self.table = ui.column().classes("card w-full gap-0 overflow-x-auto")
        self.watcher = Watcher(read_rows, self.update, self.rows)
        self.draw()

    def update(self, rows: list[TrainingRow]) -> None:
        """Draw the list again with new rows."""
        self.rows = rows
        self.draw()

    def choose_filter(self, state: str) -> None:
        """Show only the trainings of a state, or all of them."""
        self.filter = state
        self.draw()

    def draw(self) -> None:
        """Draw the filter chips and the rows of the chosen state."""
        self.draw_chips()
        self.table.clear()

        with self.table:
            if not self.rows:
                empty_state("model_training", "No trainings yet", "Start one from a config with New training.")
                return

            table = Table(CONFIG["columns"])

            for row in self.rows:
                if self.filter in ("all", row.state):
                    self.draw_row(table, row)

    def draw_chips(self) -> None:
        """Draw a chip per state that has trainings, with its count."""
        counts = {"all": len(self.rows)}

        for state in CONFIG["states"]:
            count = sum(row.state == state for row in self.rows)

            if count:
                counts[state] = count

        self.chips.clear()

        with self.chips:
            for state, count in counts.items():
                chip(state, count, state == self.filter, lambda state=state: self.choose_filter(state))

    def draw_row(self, table: Table, row: TrainingRow) -> None:
        """Draw one training, which opens its page on a click."""
        with table.row(lambda: ui.navigate.to(f"/trainings/{row.name}")):
            state_pill(row.state)
            ui.label(row.name).classes("font-semibold truncate")
            ui.label(row.summary).classes("text-[13px] muted truncate")
            ui.label(row.device).classes("mono text-xs")

            with ui.row().classes("items-center gap-2 no-wrap"):
                progress_bar(row.epoch / row.epochs if row.epochs else 0, "w-20")
                ui.label(f"{row.epoch}/{row.epochs}").classes("text-xs muted")

            ui.label("—" if row.best_map is None else f"{row.best_map:.3f}").classes("mono")
            ui.label(format_seconds(row.seconds)).classes("text-[13px] muted")

            with stop_click(ui.row().classes("justify-end no-wrap")):
                TrainingActions(row.name, row.state, self.watcher.refresh, primary=False)


class StartDialog:
    """Choice of a config that has not finished a training, to train on a device."""

    def __init__(self, device: str) -> None:
        """Draw the choice and open it.

        Args:
            device: device to train on.
        """
        self.device = device
        states = {info.name: info.state for info in Trainings().list()}
        startable = [name for name in list_configs() if states.get(name, "new") in ("new", "stopped", "failed")]

        with Dialog(f"New training on {device}", "Configs that have not finished a training", "w-[520px]") as self.dialog:
            if not startable:
                empty_state("tune", "No config to train", "Make one on the Configs page.")

            for name in startable:
                with ui.row().classes("list-row clickable w-full items-center no-wrap").on("click", lambda name=name: self.start(name)):
                    with ui.column().classes("gap-0 grow min-w-0 overflow-hidden"):
                        ui.label(name).classes("font-semibold")
                        ui.label(summarize(read_config(name))).classes("text-[13px] muted truncate")

                    state_pill(states.get(name, "new"))

        self.dialog.open()

    def start(self, name: str) -> None:
        """Start the training of a config and open its page."""
        if run_command(lambda: Trainings().start(name, self.device)):
            ui.navigate.to(f"/trainings/{name}")
            self.dialog.close()


@ui.page("/")
@ui.page("/trainings")
def trainings_page() -> None:
    """List the trainings."""
    with frame("/trainings"):
        TrainingsPage()
