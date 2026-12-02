from collections.abc import Callable
from functools import cache
from typing import Any

from nicegui import ui

from supervisor.process import Devices
from webui.common.components import MenuButton


@cache
def list_all_devices() -> list[str]:
    """List the devices of this machine, read with torch once since they do not change while the web ui runs."""
    return Devices().list()


def list_device_users() -> dict[str, str | None]:
    """Map every device to the process that uses it, or None when it is free, from the state files only."""
    busy = Devices().busy()
    return {device: busy.get(device) for device in list_all_devices()}


def device_menu(text: str, on_choose: Callable[[str], Any], primary: bool = True) -> MenuButton:
    """Draw a start button with a menu of the devices, where only the free ones can be chosen.

    Args:
        text: text of the button, such as Start or Resume.
        on_choose: function called with the chosen device.
        primary: whether the button is filled, which a button in a list row is not. Defaults to True.
    """
    def draw_items() -> None:
        ui.label("Run on").classes("nav-caption px-4 pt-3 pb-1")

        for device, user in list_device_users().items():
            with ui.menu_item(on_click=lambda device=device: on_choose(device)) as item, ui.row().classes("items-center gap-3 no-wrap"):
                ui.label(device).classes("mono font-medium w-16")
                ui.label(f"used by {user}" if user else "free").classes("text-sm muted")

            item.set_enabled(user is None)

    return MenuButton(text, "play_arrow", draw_items, primary)
