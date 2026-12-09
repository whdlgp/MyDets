from nicegui import ui

from webui.common.components import Section, StatCard, format_seconds
from webui.common.processes import read_output
from webui.common.runs import Progress, read_history, read_progress
from webui.common.theme import color
from webui.common.watch import Watcher

CONFIG = {
    "console_lines": 30,
    "charts": [
        ("Loss", ["train_loss", "val_loss"]),
        ("mAP", ["map50", "map50_95"])
    ],
    "stats": ["train_loss", "val_loss", "map50", "map50_95"]
}


def make_chart(keys: list[str]) -> dict:
    """Make the options of an empty line chart of log.csv columns, in the colors of the theme."""
    axis = {"lineStyle": {"color": color("border-strong")}}
    label = {"color": color("text-2")}

    return {
        "color": [color("accent"), color("chart-2")],
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 0, "right": 0, "icon": "roundRect", "itemHeight": 3, "textStyle": label},
        "grid": {"left": 44, "right": 12, "top": 30, "bottom": 28},
        "xAxis": {"type": "category", "data": [], "axisLine": axis, "axisLabel": label},
        "yAxis": {"type": "value", "scale": True, "splitLine": {"lineStyle": {"color": color("border")}}, "axisLabel": label},
        "series": [{"type": "line", "name": key, "data": [], "showSymbol": False, "lineStyle": {"width": 2}} for key in keys]
    }


class MonitorPanel:
    """Progress, latest values, curves and console output of a training, updated while it trains."""

    def __init__(self, name: str) -> None:
        """Draw the panel and keep it up to date.

        Args:
            name: training name.
        """
        self.name = name
        self.draw_progress()
        self.draw_stats()
        self.draw_charts()
        self.draw_console()
        Watcher(self.read, self.show)

    def draw_progress(self) -> None:
        """Draw the progress bar with the epoch, the step and the times."""
        with ui.row().classes("card w-full p-5 items-center gap-10 no-wrap"):
            with ui.column().classes("grow gap-2"):
                with ui.row().classes("w-full justify-between"):
                    self.epoch = ui.label("Waiting for the first epoch").classes("font-semibold")
                    self.step = ui.label().classes("muted")

                self.bar = ui.linear_progress(0, show_value=False, size="8px")

            self.elapsed = self.draw_time("Elapsed")
            self.remaining = self.draw_time("Remaining")
            self.per_epoch = self.draw_time("Per epoch")

    def draw_time(self, label: str) -> ui.label:
        """Draw a time with its label, returning the label of the time."""
        with ui.column().classes("gap-0"):
            ui.label(label).classes("stat-label")
            return ui.label("—").classes("mono font-semibold")

    def draw_stats(self) -> None:
        """Draw a card per metric of the last epoch."""
        with ui.grid(columns=4).classes("w-full gap-4"):
            self.stats = {key: StatCard(key) for key in CONFIG["stats"]}

    def draw_charts(self) -> None:
        """Draw the loss and the mAP curves."""
        self.charts = []

        with ui.grid(columns=2).classes("w-full gap-4"):
            for title, keys in CONFIG["charts"]:
                with Section(title):
                    self.charts.append(ui.echart(make_chart(keys)).classes("w-full h-64"))

    def draw_console(self) -> None:
        """Draw the output of the training, its last lines or all of it."""
        section = Section("Console", "Output of the training process")

        with section.actions:
            self.all_lines = ui.switch("All lines", on_change=self.show_now)

        with section:
            self.console = ui.label().classes("console w-full max-h-96")

    def read(self) -> tuple[list[dict[str, float]], Progress | None, str]:
        """Read the epochs, the live state and the output."""
        lines = None if self.all_lines.value else CONFIG["console_lines"]
        return read_history(self.name), read_progress(self.name), read_output(self.name, lines=lines)

    def show_now(self) -> None:
        """Draw at once, after the console switch changed."""
        self.show(self.read())

    def show(self, values: tuple[list[dict[str, float]], Progress | None, str]) -> None:
        """Draw what read returned."""
        history, progress, output = values
        self.console.set_text(output or "No output yet")

        if progress and progress.epochs:
            self.show_progress(progress, history)

        if history:
            self.show_stats(history)
            self.show_charts(history)

    def show_progress(self, progress: Progress, history: list[dict[str, float]]) -> None:
        """Draw the epoch, the step, the bar and the times."""
        self.epoch.set_text(f"Epoch {progress.epoch} / {progress.epochs}")
        self.step.set_text(f"{progress.phase} · step {progress.step} / {progress.steps}" if progress.phase == "TRAIN" else progress.phase)
        self.bar.set_value(progress.fraction)

        if not history:
            return

        elapsed = sum(row["time"] for row in history)
        per_epoch = elapsed / len(history)
        remaining = (progress.epochs - max(progress.fraction * progress.epochs, len(history))) * per_epoch
        self.elapsed.set_text(format_seconds(elapsed))
        self.remaining.set_text(format_seconds(remaining) if progress.phase != "DONE" else "—")
        self.per_epoch.set_text(f"{per_epoch:.0f}s")

    def show_stats(self, history: list[dict[str, float]]) -> None:
        """Draw the values of the last epoch, with the parts of the losses and the best of the mAPs."""
        last = history[-1]

        for key, card in self.stats.items():
            if key.endswith("loss"):
                parts = []

                # the parts of a loss are its columns with a suffix, such as train_loss_cls
                for column, value in last.items():
                    if column.startswith(key + "_"):
                        parts.append(f"{column.removeprefix(key + '_')} {value:.2f}")

                card.set(f"{last[key]:.3f}", " · ".join(parts))
            else:
                best = max(history, key=lambda row: row[key])
                card.set(f"{last[key]:.3f}", f"best {best[key]:.3f} at epoch {int(best['epoch'])}")

    def show_charts(self, history: list[dict[str, float]]) -> None:
        """Draw the curves of every epoch."""
        epochs = [int(row["epoch"]) for row in history]

        for chart in self.charts:
            chart.options["xAxis"]["data"] = epochs

            for series in chart.options["series"]:
                series["data"] = [round(row[series["name"]], 4) for row in history]

            chart.update()
