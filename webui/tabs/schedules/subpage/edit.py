from collections.abc import Callable
from pathlib import Path

from nicegui import ui

from runtools.schedule import load_schedule, update_schedule
from webui.bridge.configs import is_trained, list_configs
from webui.tabs.common.texts import t
from webui.tabs.common.widgets import add_pill
from webui.tabs.schedules.subpage.monitor import TRAINING_STYLES


def add_schedule_edit(path: Path, devices: list[tuple[str, str]], on_saved: Callable[[], None]) -> None:
    """Add the devices and the list of trainings of a schedule to edit, with the save and revert buttons.

    Args:
        path: schedule file.
        devices: (name, description) of every device.
        on_saved: function called after a save or a revert, which draws the schedule again from the file.
    """
    schedule = load_schedule(path)
    rows = [dict(training) for training in schedule["trainings"]]
    pending_again: list[str] = []
    known = [name for name, _ in devices]
    device_names = known + [name for name in schedule["devices"] if name not in known]
    rows_view = ui.refreshable(add_rows)

    def change(action: str, index: int) -> None:
        if action == "up":
            rows[index - 1], rows[index] = rows[index], rows[index - 1]
        elif action == "down":
            rows[index + 1], rows[index] = rows[index], rows[index + 1]
        elif action == "remove":
            del rows[index]
        elif action == "pending":
            rows[index] = {"config": rows[index]["config"], "status": "pending", "attempts": 0}
            pending_again.append(rows[index]["config"])
        else:
            raise ValueError(f"unknown action {action}")

        rows_view.refresh()
        reload_options()

    def reload_options() -> None:
        taken = [row["config"] for row in rows]
        config_select.set_options([entry.name for entry in list_configs() if entry.name not in taken and not is_trained(entry)])

    def add() -> None:
        if config_select.value is None:
            return

        rows.append({"config": config_select.value, "status": "pending", "attempts": 0})
        config_select.set_value(None)
        rows_view.refresh()
        reload_options()

    def save() -> None:
        try:
            update_schedule(path, device_select.value, [row["config"] for row in rows], pending_again)
        except ValueError as error:
            ui.notify(str(error), type="warning")
            return

        ui.notify(t("notify.schedule_saved"), type="positive")
        on_saved()

    with ui.column().classes("card w-full gap-0"):
        with ui.row().classes("card-head w-full"):
            ui.label(t("edit.devices")).classes("section-title")

        with ui.column().classes("w-full p-5"):
            device_select = ui.select(device_names, value=schedule["devices"], multiple=True).props("outlined dense use-chips").classes("w-full")

    with ui.column().classes("card w-full gap-0"):
        with ui.row().classes("card-head w-full items-center justify-between"):
            ui.label(t("edit.trainings")).classes("section-title")
            ui.label(t("edit.locked_hint")).classes("caption")

        rows_view(rows, change)

        with ui.row().classes("w-full items-center gap-3 p-5").classes("divider-top"):
            config_select = ui.select([], label=t("edit.add_config")).props("outlined dense").classes("w-80")
            ui.button(t("action.add"), icon="add", on_click=add).props("outline dense no-caps").classes("px-3")

        reload_options()

    with ui.row().classes("w-full justify-end gap-2"):
        ui.button(t("action.revert"), on_click=on_saved).props("outline no-caps")
        ui.button(t("action.save"), icon="save", on_click=save).props("unelevated no-caps")


def add_rows(rows: list[dict], on_change: Callable[[str, int], None]) -> None:
    """Add a row per training with the buttons that move, remove or make it pending again, locked while it runs or is done.

    Args:
        rows: trainings with config, status and attempts, in the order shown.
        on_change: function called with the action (up, down, remove or pending) and the index of a row.
    """
    if not rows:
        ui.label(t("edit.empty")).classes("text-sm muted p-5")
        return

    columns = "50px 120px minmax(200px, 1fr) 70px 220px"

    for index, row in enumerate(rows):
        with ui.grid(columns=columns).classes("w-full gap-x-4 items-center list-row"):
            ui.label(str(index + 1)).classes("mono muted")
            add_pill(t(f"schedule.training.{row['status']}"), TRAINING_STYLES[row["status"]])
            ui.label(row["config"]).classes("font-semibold mono text-sm truncate")
            ui.label(str(row["attempts"])).classes("mono text-sm")

            with ui.row().classes("gap-1 no-wrap justify-end"):
                if row["status"] in ("running", "done"):
                    ui.icon("lock", size="18px").classes("faint")
                else:
                    if row["status"] == "failed":
                        ui.button(t("action.reset"), on_click=lambda i=index: on_change("pending", i)).props("flat dense no-caps").classes("px-2")

                    up = ui.button(icon="arrow_upward", on_click=lambda i=index: on_change("up", i)).props("flat round dense").tooltip(t("action.move_up"))
                    down = ui.button(icon="arrow_downward", on_click=lambda i=index: on_change("down", i)).props("flat round dense").tooltip(t("action.move_down"))
                    up.set_enabled(index > 0)
                    down.set_enabled(index < len(rows) - 1)
                    ui.button(icon="delete", on_click=lambda i=index: on_change("remove", i)).props("flat round dense").tooltip(t("action.delete"))
