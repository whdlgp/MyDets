from collections.abc import Callable
from pathlib import Path

from nicegui import ui

from runtools.processes import find_process
from runtools.runs import RUNS_DIR, read_status
from runtools.schedule import SCHEDULE_DIR, get_state, load_schedule, pause_schedule, resume_schedule, start_runner
from webui.bridge.processes import list_devices
from webui.tabs.common.layout import add_frame
from webui.tabs.common.texts import t
from webui.tabs.common.widgets import Watcher, add_pill
from webui.tabs.schedules.page import STATE_STYLES
from webui.tabs.schedules.subpage.edit import add_schedule_edit
from webui.tabs.schedules.subpage.monitor import add_schedule_monitor


@ui.page("/schedules/{name}")
def schedule_page(name: str) -> None:
    """Show one schedule, with its buttons and the monitor and edit tabs."""
    devices = list_devices()
    add_frame(devices, "/schedules")
    path = SCHEDULE_DIR / f"{name}.yaml"

    with ui.column().classes("w-full max-w-[1280px] px-8 py-7 gap-4"):
        ui.link(t("action.back_schedules"), "/schedules").classes("text-sm muted no-underline")

        if not path.exists():
            ui.label(t("schedules.missing", name=name)).classes("muted")
            return

        try:
            view = read_view(path)
        except ValueError as error:
            ui.label(t("schedules.broken", name=name, error=error)).classes("text-warn")
            return

        shown = {"view": view}
        header = ui.refreshable(add_schedule_header)
        monitor = ui.refreshable(add_schedule_monitor)
        edit = ui.refreshable(add_schedule_edit)

        def update(view: dict) -> None:
            shown["view"] = view
            header.refresh()
            monitor.refresh()

        header(path, shown, update)
        Watcher(lambda: read_view(path), view, update)

        with ui.tabs().classes("w-full divider-bottom").props("align=left no-caps dense") as tabs:
            monitor_tab = ui.tab("monitor", t("tab.monitor"))
            edit_tab = ui.tab("edit", t("tab.edit"))

        with ui.tab_panels(tabs, value=monitor_tab).classes("w-full bg-transparent").props("animated=false"):
            with ui.tab_panel(monitor_tab).classes("p-0 gap-4"):
                monitor(shown)

            with ui.tab_panel(edit_tab).classes("p-0 gap-4"):
                edit(path, devices, lambda: (update(read_view(path)), edit.refresh()))

        tabs.on_value_change(lambda e: edit.refresh() if e.value == "edit" else None)


def read_view(path: Path) -> dict:
    """Read a schedule with its state and the progress of its trainings.

    Args:
        path: schedule file.

    Returns:
        Dict with the schedule, its state and, for each training that has an output directory, (epoch, epochs, device).
    """
    schedule = load_schedule(path)
    runner = find_process(path.with_suffix(".pid")) is not None
    progress = {}

    for training in schedule["trainings"]:
        output_dir = RUNS_DIR / training["config"]

        if output_dir.is_dir():
            status = read_status(output_dir)
            progress[training["config"]] = (status.epoch, status.epochs, status.device)

    return {"schedule": schedule, "state": get_state(schedule, runner), "progress": progress}


def add_schedule_header(path: Path, shown: dict, on_change: Callable[[dict], None]) -> None:
    """Add the name, state and devices of a schedule with its start, pause or resume button.

    Args:
        path: schedule file.
        shown: view of the schedule on the page.
        on_change: function called with the new view after a button.
    """
    schedule, state = shown["view"]["schedule"], shown["view"]["state"]

    def act(action: Callable[[Path], object], key: str) -> None:
        try:
            action(path)
        except ValueError as error:
            ui.notify(str(error), type="warning")
            return

        ui.notify(t(key, name=path.stem), type="positive")
        on_change(read_view(path))

    with ui.row().classes("w-full items-start justify-between no-wrap"):
        with ui.column().classes("gap-1"):
            with ui.row().classes("items-center gap-3"):
                ui.label(path.stem).classes("text-2xl font-bold")
                add_pill(t(f"schedule.state.{state}"), STATE_STYLES[state])

            ui.label(", ".join(schedule["devices"])).classes("text-sm muted mono")

        with ui.row().classes("gap-2"):
            if state == "running":
                ui.button(t("action.pause"), icon="pause", on_click=lambda: act(pause_schedule, "notify.schedule_paused")).props("outline dense no-caps").classes("px-3")
            elif state == "paused":
                ui.button(t("action.resume"), icon="play_arrow", on_click=lambda: act(resume_schedule, "notify.schedule_resumed")).props("outline dense no-caps").classes("px-3")
            elif state == "idle":
                ui.button(t("action.start"), icon="play_arrow", on_click=lambda: act(start_runner, "notify.schedule_started")).props("unelevated dense no-caps").classes("px-3")
