from collections.abc import Iterator
from contextlib import contextmanager

from nicegui import app, ui

from webui.common.components import icon_button
from webui.common.devices import list_device_users
from webui.common.theme import add_theme, is_dark, toggle_dark
from webui.common.watch import Watcher
from webui.login.gate import PasswordGate

# tabs of the side menu, a new tab is a folder and one more line
TABS = [
    {"title": "Trainings", "path": "/trainings", "icon": "model_training", "module": "webui.trainings.page"},
    {"title": "Configs", "path": "/configs", "icon": "tune", "module": "webui.configs.page"},
    {"title": "Datasets", "path": "/datasets", "icon": "dataset", "module": "webui.datasets.page"},
    {"title": "Schedules", "path": "/schedules", "icon": "event_repeat", "module": "webui.schedules.page"}
]


class DevicePanel:
    """Devices of the machine in the side menu, each free or used by a process."""

    def __init__(self) -> None:
        """Draw the devices and keep them up to date."""
        ui.label("Devices").classes("nav-caption px-2")
        self.rows = ui.column().classes("w-full gap-1")
        devices = list_device_users()
        self.draw(devices)
        Watcher(list_device_users, self.draw, devices)

    def draw(self, devices: dict[str, str | None]) -> None:
        """Draw a row per device with the process that uses it."""
        self.rows.clear()

        with self.rows:
            for device, user in devices.items():
                with ui.row().classes("w-full items-center gap-2 px-2 py-1 no-wrap"):
                    ui.icon("circle", size="8px").style(f"color: var(--{'accent' if user else 'ok'})")
                    ui.label(device).classes("mono text-[13px]")
                    ui.space()
                    ui.label(user or "free").classes("text-xs muted truncate")


@contextmanager
def frame(active: str) -> Iterator[None]:
    """Draw the side menu around a page, and give the column of the page content.

    Args:
        active: path of the tab the page belongs to, such as /trainings.
    """
    add_theme()
    secure = any(middleware.cls is PasswordGate for middleware in app.user_middleware)

    with ui.left_drawer(value=True, fixed=True).classes("sidebar p-4 gap-1").props("width=232 behavior=desktop"):
        with ui.row().classes("items-center gap-2 px-2 pb-5"):
            ui.label("M").classes("logo")
            ui.label("MyDets").classes("text-base font-bold")

        for tab in TABS:
            with ui.link(target=tab["path"]).classes(f"nav-item {'active' if tab['path'] == active else ''}"):
                ui.icon(tab["icon"], size="20px")
                ui.label(tab["title"])

        ui.space()
        DevicePanel()

        with ui.row().classes("w-full items-center justify-between pt-3"):
            icon_button("light_mode" if is_dark() else "dark_mode", "Switch light and dark", toggle_dark)

            if secure:
                icon_button("logout", "Log out", lambda: ui.navigate.to("/logout"))

    with ui.column().classes("page"):
        yield
