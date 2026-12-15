from nicegui import ui

from supervisor.process import Reports
from webui.common.components import Section, Table, code_view, empty_state
from webui.common.devices import device_menu
from webui.common.jobs import Job
from webui.common.runs import read_report, read_result
from webui.common.watch import Watcher

CONFIG = {
    "weights": {"best_val_loss": "best_loss.pt", "best_map50_95": "best_map.pt"},
    "metrics": ["val_loss", "map50", "map50_95"]
}


class ResultsPanel:
    """Best epochs of a finished training and its report."""

    def __init__(self, name: str) -> None:
        """Draw the panel and keep it up to date.

        Args:
            name: training name.
        """
        self.name = name

        with Section("Best weights", "The epoch that each best weights file was saved at", padded=False):
            self.best = ui.column().classes("w-full gap-0")

        report = Section("Report", "report.txt of engine.report")

        with report.actions:
            device_menu("Make report", self.make_report, primary=False)

        with report:
            self.report = ui.column().classes("w-full")
            self.job = Job(f"report.{name}", self.draw_report)

        result = read_result(name)
        self.draw_best(result)
        self.draw_report()
        Watcher(lambda: read_result(name), self.draw_best, result)

    def draw_best(self, result: dict[str, dict[str, float]] | None) -> None:
        """Draw a row per best weights file."""
        self.best.clear()

        with self.best:
            if result is None:
                empty_state("hourglass_empty", "No result yet", "The best epochs appear when the training finishes.")
                return

            table = Table([("Weights", "160px"), ("Epoch", "90px"), *[(metric, "1fr") for metric in CONFIG["metrics"]]])

            for key, record in result.items():
                with table.row():
                    ui.label(CONFIG["weights"].get(key, key)).classes("mono font-semibold")
                    ui.label(str(int(record["epoch"]))).classes("mono")

                    for metric in CONFIG["metrics"]:
                        ui.label(f"{record[metric]:.3f}").classes("mono")

    def draw_report(self) -> None:
        """Draw the report, or how to make it."""
        text = read_report(self.name)
        self.report.clear()

        with self.report:
            if text is None:
                ui.label("No report yet. Make one once the training has finished.").classes("muted")
            else:
                code_view(text)

    def make_report(self, device: str) -> None:
        """Make the report with engine.report, measuring the inference on the chosen device."""
        self.job.run(lambda: Reports().start(self.name, device), "Making the report")
