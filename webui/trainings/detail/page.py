from dataclasses import dataclass

from nicegui import ui

from supervisor.process import Trainings
from webui.common.components import empty_state, page_header
from webui.common.configs import summarize
from webui.common.layout import frame
from webui.common.runs import read_run_config
from webui.common.watch import Watcher
from webui.trainings.actions import TrainingActions
from webui.trainings.detail.config import ConfigPanel
from webui.trainings.detail.export import ExportPanel
from webui.trainings.detail.monitor import MonitorPanel
from webui.trainings.detail.predict import PredictPanel
from webui.trainings.detail.results import ResultsPanel

# panels of a training, a new panel is a class that takes the training name and one more line
PANELS = [
    ("Monitor", "show_chart", MonitorPanel),
    ("Results", "emoji_events", ResultsPanel),
    ("Predict", "image_search", PredictPanel),
    ("Export", "ios_share", ExportPanel),
    ("Config", "description", ConfigPanel)
]


@dataclass
class Header:
    """What the header of a training shows."""
    state: str
    summary: str


def read_header(name: str) -> Header | None:
    """Return the state of a training and the line under its name, None when there is no such training."""
    info = next((info for info in Trainings().list() if info.name == name), None)

    if info is None:
        return None

    text = read_run_config(name)
    summary = summarize(text) if text else "Starting…"

    if info.device:
        summary = f"{summary} · {info.device}"

    return Header(info.state, summary)


class TrainingPage:
    """One training: its header with the stop or resume button, and its panels."""

    def __init__(self, name: str) -> None:
        """Draw the page.

        Args:
            name: training name.
        """
        self.name = name
        header = read_header(name)

        if header is None:
            empty_state("search_off", f"No training {name}", "It has not started, or its output was removed.")
            return

        self.header = ui.column().classes("w-full gap-1")
        self.draw_header(header)
        self.watcher = Watcher(lambda: read_header(name), self.draw_header, header)

        with ui.tabs() as tabs:
            for title, icon, _ in PANELS:
                ui.tab(title, icon=icon)

        with ui.tab_panels(tabs, value=PANELS[0][0]).classes("w-full"):
            for title, _, panel in PANELS:
                with ui.tab_panel(title).classes("gap-4"):
                    panel(name)

    def draw_header(self, header: Header | None) -> None:
        """Draw the name, the state, the summary of the config and the button of the training."""
        if header is None:
            return

        self.header.clear()

        with self.header, page_header(self.name, header.summary, ("Trainings", "/trainings"), header.state):
            TrainingActions(self.name, header.state, self.refresh)

    def refresh(self) -> None:
        """Draw the header now, after its button changed the training."""
        self.watcher.refresh()


@ui.page("/trainings/{name}")
def training_page(name: str) -> None:
    """Show one training."""
    with frame("/trainings"):
        TrainingPage(name)
