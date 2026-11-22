from nicegui import ui

from runtools.schedule import create_schedule, list_schedules
from webui.bridge.processes import list_devices
from webui.tabs.common.layout import add_frame, add_page_title
from webui.tabs.common.texts import t
from webui.tabs.common.widgets import Watcher, add_pill

STATE_STYLES = {"running": "state-training", "paused": "state-stopped", "idle": "state-new", "done": "state-done", "error": "state-failed"}


@ui.page("/schedules")
def schedules_page() -> None:
    """Show every schedule file in schedules/, with the button that makes a new one."""
    devices = list_devices()
    add_frame(devices, "/schedules")
    shown = {"summaries": list_schedules()}
    schedule_list = ui.refreshable(add_schedule_list)

    def update(summaries: list) -> None:
        shown["summaries"] = summaries
        schedule_list.refresh()

    with ui.column().classes("w-full max-w-[1280px] px-8 py-7 gap-5"):
        with add_page_title(t("schedules.title"), t("schedules.subtitle")):
            ui.button(t("action.new_schedule"), icon="add", on_click=lambda: open_new_dialog(devices)).props("unelevated no-caps")

        schedule_list(shown, devices)
        Watcher(list_schedules, shown["summaries"], update)


def add_schedule_list(shown: dict, devices: list[tuple[str, str]]) -> None:
    """Add a row per schedule, which opens the schedule on a click.

    Args:
        shown: summaries of the schedules on the page.
        devices: (name, description) of every device.
    """
    summaries = shown["summaries"]

    if not summaries:
        with ui.column().classes("card w-full items-center gap-3 py-16"):
            ui.icon("schedule", size="40px").classes("faint")
            ui.label(t("schedules.empty")).classes("text-lg font-semibold")
            ui.label(t("schedules.empty_hint")).classes("text-sm muted")
            ui.button(t("action.new_schedule"), icon="add", on_click=lambda: open_new_dialog(devices)).props("unelevated no-caps").classes("mt-2")

        return

    columns = "120px minmax(180px, 2fr) minmax(140px, 1fr) 170px"

    with ui.column().classes("card w-full gap-0 overflow-x-auto"):
        with ui.grid(columns=columns).classes("w-full gap-x-4 list-head"):
            for key in ["status", "name", "devices", "schedule_trainings"]:
                ui.label(t(f"column.{key}"))

        for summary in summaries:
            readable = summary.error is None
            row = ui.grid(columns=columns).classes(f"w-full gap-x-4 items-center list-row {'clickable' if readable else ''}")

            if readable:
                row.on("click", lambda name=summary.name: ui.navigate.to(f"/schedules/{name}"))

            with row:
                add_pill(t(f"schedule.state.{summary.state}"), STATE_STYLES[summary.state])
                ui.label(summary.name).classes(f"font-semibold truncate {'text-link' if readable else ''}")

                if not readable:
                    ui.label(summary.error).classes("text-xs text-warn truncate col-span-2").tooltip(summary.error)
                    continue

                ui.label(", ".join(summary.devices)).classes("mono text-xs truncate")

                with ui.row().classes("items-center gap-2 no-wrap"):
                    progress = summary.done / summary.total if summary.total else 0
                    ui.linear_progress(progress, show_value=False, size="6px").props("color=positive").classes("w-20")
                    ui.label(f"{summary.done} / {summary.total}").classes("text-xs muted")


def open_new_dialog(devices: list[tuple[str, str]]) -> None:
    """Open the dialog that makes an empty schedule file with a name and its devices and opens it.

    Args:
        devices: (name, description) of every device.
    """
    names = [name for name, _ in devices]

    with ui.dialog() as dialog, ui.column().classes("card w-[520px] max-w-[92vw] p-0 gap-0"):
        with ui.row().classes("card-head w-full items-center justify-between"):
            ui.label(t("schedules.new")).classes("text-lg font-semibold")
            ui.button(icon="close", on_click=dialog.close).props("flat round dense")

        with ui.column().classes("w-full gap-4 p-5"):
            ui.label(t("schedules.new_hint")).classes("text-sm muted")
            name_input = ui.input(t("schedules.name")).props("outlined dense").classes("w-full")
            device_select = ui.select(names, value=names[:1], multiple=True, label=t("schedules.devices")).props("outlined dense use-chips").classes("w-full")

        def create() -> None:
            try:
                path = create_schedule(name_input.value or "", device_select.value)
            except ValueError as error:
                ui.notify(str(error), type="warning")
                return

            dialog.close()
            ui.notify(t("notify.created", name=path.stem), type="positive")
            ui.navigate.to(f"/schedules/{path.stem}")

        with ui.row().classes("w-full justify-end gap-2 px-5 py-4").classes("divider-top"):
            ui.button(t("action.cancel"), on_click=dialog.close).props("flat no-caps")
            ui.button(t("action.create"), on_click=create).props("unelevated no-caps")

    dialog.open()
