from nicegui import ui

from webui.tabs.common.texts import t
from webui.tabs.common.widgets import add_pill

TRAINING_STYLES = {"pending": "state-new", "running": "state-training", "paused": "state-stopped", "done": "state-done", "failed": "state-failed"}
PROGRESS_COLORS = {"pending": "grey-6", "running": "primary", "paused": "warning", "done": "positive", "failed": "negative"}


def add_schedule_monitor(shown: dict) -> None:
    """Add a row per training of the schedule with its state, failures, device and epochs.

    Args:
        shown: view of the schedule on the page, with the schedule and the progress of its trainings.
    """
    trainings = shown["view"]["schedule"]["trainings"]

    if not trainings:
        with ui.column().classes("card w-full items-center gap-2 py-12"):
            ui.label(t("schedules.no_trainings")).classes("text-sm muted")

        return

    columns = "120px minmax(200px, 2fr) 90px 90px 190px"

    with ui.column().classes("card w-full gap-0 overflow-x-auto"):
        with ui.grid(columns=columns).classes("w-full gap-x-4 list-head"):
            for key in ["status", "name", "attempts", "device", "progress"]:
                ui.label(t(f"column.{key}"))

        for training in trainings:
            name, status = training["config"], training["status"]
            progress = shown["view"]["progress"].get(name)

            with ui.grid(columns=columns).classes("w-full gap-x-4 items-center list-row"):
                add_pill(t(f"schedule.training.{status}"), TRAINING_STYLES[status])

                if progress is None:
                    ui.label(name).classes("font-semibold mono text-sm truncate")
                else:
                    ui.link(name, f"/train/{name}").classes("font-semibold mono text-sm truncate")

                ui.label(str(training["attempts"])).classes("mono text-sm")
                ui.label(progress[2] if progress and progress[2] else "—").classes("mono text-xs")

                with ui.row().classes("items-center gap-2 no-wrap"):
                    epoch, epochs = (progress[0], progress[1]) if progress else (0, 0)
                    ui.linear_progress(epoch / epochs if epochs else 0, show_value=False, size="6px").props(f"color={PROGRESS_COLORS[status]}").classes("w-20")
                    ui.label(f"{epoch} / {epochs}" if progress else "—").classes("text-xs muted")
