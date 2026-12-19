from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self

from nicegui import ui

CONFIG = {
    "state_tones": {
        "training": "accent",
        "running": "accent",
        "done": "ok",
        "stopped": "warn",
        "failed": "bad",
        "new": "grey",
        "downloading": "accent",
        "ready": "ok",
        "incomplete": "warn",
        "missing": "grey"
    }
}


# page

@contextmanager
def page_header(title: str, subtitle: str | None = None, back: tuple[str, str] | None = None, state: str | None = None) -> Iterator[ui.row]:
    """Draw the title of a page, and give the row on its right for the buttons of the page.

    Args:
        title: page title.
        subtitle: one line under the title. None for no line.
        back: (text, path) of a link back to the parent page. None for no link.
        state: state shown as a pill next to the title. None for no pill.
    """
    if back:
        ui.link(f"← {back[0]}", back[1]).classes("back-link")

    with ui.row().classes("w-full items-end justify-between no-wrap"):
        with ui.column().classes("gap-1 min-w-0"):
            with ui.row().classes("items-center gap-3 no-wrap"):
                ui.label(title).classes("page-title truncate")

                if state:
                    state_pill(state)

            if subtitle:
                ui.label(subtitle).classes("muted")

        with ui.row().classes("items-center gap-2 no-wrap") as actions:
            yield actions


class Section:
    """Card with a title, buttons beside the title and a body that its context fills."""

    def __init__(self, title: str, caption: str | None = None, padded: bool = True) -> None:
        """Draw the card.

        Args:
            title: title of the card.
            caption: one line under the title. None for no line.
            padded: whether the body has padding, which a table does not want. Defaults to True.
        """
        with ui.column().classes("card w-full gap-0"):
            with ui.row().classes("card-head w-full items-center justify-between no-wrap"):
                self.heading = ui.column().classes("gap-0")

                with self.heading:
                    ui.label(title).classes("card-title")

                    if caption:
                        ui.label(caption).classes("card-caption")

                self.actions = ui.row().classes("items-center gap-2 no-wrap")

            self.body = ui.column().classes("w-full card-body gap-4" if padded else "w-full gap-0")

    def __enter__(self) -> Self:
        self.body.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        self.body.__exit__(*args)


class Dialog:
    """Window with a title, a body that its context fills and buttons at the bottom, deleted once closed."""

    def __init__(self, title: str, caption: str | None = None, width: str = "w-[480px]") -> None:
        """Draw the window, closed until open is called.

        Args:
            title: title of the window.
            caption: one line under the title. None for no line.
            width: tailwind width class. Defaults to "w-[480px]".
        """
        # made at the page level, so that redrawing what opened it does not delete it
        with ui.context.client.layout, ui.dialog() as self.dialog, ui.card().classes(f"{width} p-0 gap-0"):
            with ui.column().classes("card-head w-full gap-0"):
                ui.label(title).classes("card-title")

                if caption:
                    ui.label(caption).classes("card-caption")

            self.body = ui.column().classes("card-body w-full gap-4")
            self.buttons = ui.row().classes("w-full justify-end gap-2 px-5 pb-5")

        self.dialog.on_value_change(self.delete_when_closed)

    def __enter__(self) -> Self:
        self.body.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        self.body.__exit__(*args)

    def open(self) -> None:
        """Show the window."""
        self.dialog.open()

    def close(self) -> None:
        """Close the window, which deletes it."""
        self.dialog.close()

    def delete_when_closed(self) -> None:
        """Delete the window once it is closed."""
        if not self.dialog.value:
            self.dialog.delete()


def empty_state(icon: str, title: str, hint: str | None = None) -> None:
    """Draw the centered message of a list or panel that has nothing to show yet.

    Args:
        icon: material icon name.
        title: what is missing.
        hint: how it appears. None for no hint.
    """
    with ui.column().classes("w-full items-center gap-2 py-12"):
        ui.icon(icon, size="36px").classes("faint")
        ui.label(title).classes("text-base font-semibold")

        if hint:
            ui.label(hint).classes("muted text-center")


def empty_card(icon: str, title: str, hint: str | None = None) -> None:
    """Draw an empty state on its own card, for a panel that has nothing to show yet.

    Args:
        icon: material icon name.
        title: what is missing.
        hint: how it appears. None for no hint.
    """
    with ui.column().classes("card w-full"):
        empty_state(icon, title, hint)


def banner(text: str, tone: str, icon: str = "info") -> None:
    """Draw a colored line of information.

    Args:
        text: the information.
        tone: accent, ok, warn or bad.
        icon: material icon name. Defaults to "info".
    """
    with ui.row().classes(f"banner tone-{tone} w-full items-center gap-2 no-wrap"):
        ui.icon(icon, size="18px")
        ui.label(text)


# values

def pill(text: str, tone: str = "grey", dot: bool = False) -> None:
    """Draw a small rounded label.

    Args:
        text: text of the label.
        tone: accent, ok, warn, bad or grey. Defaults to "grey".
        dot: whether a dot comes before the text. Defaults to False.
    """
    with ui.row().classes(f"pill tone-{tone}"):
        if dot:
            ui.element("span").classes("dot")

        ui.label(text)


def state_pill(state: str) -> None:
    """Draw the state of a training, a schedule or a dataset as a pill with a dot."""
    pill(state, CONFIG["state_tones"].get(state, "grey"), dot=True)


def chip(text: str, count: int, active: bool, on_click: Callable[[], Any]) -> None:
    """Draw a rounded filter button with a count, filled while it is the chosen filter."""
    with ui.row().classes(f"chip {'active' if active else ''}").on("click", on_click):
        ui.label(text)
        ui.label(str(count)).classes("opacity-60")


def progress_bar(fraction: float, width: str = "w-24") -> ui.linear_progress:
    """Draw a thin progress bar, from 0 to 1.

    Args:
        fraction: finished part.
        width: tailwind width class. Defaults to "w-24".
    """
    return ui.linear_progress(fraction, show_value=False, size="6px").classes(width)


def format_seconds(seconds: float) -> str:
    """Write seconds as h:mm:ss."""
    seconds = round(seconds)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class StatCard:
    """Card with a label, a large value and a note, whose value and note change."""

    def __init__(self, label: str) -> None:
        """Draw the card with no value yet."""
        with ui.column().classes("card p-4 gap-1"):
            ui.label(label).classes("stat-label")
            self.value = ui.label("—").classes("stat-value")
            self.note = ui.label("").classes("stat-note")

    def set(self, value: str, note: str | None = None) -> None:
        """Show a value and its note.

        Args:
            value: large value.
            note: small line under the value. None for no note.
        """
        self.value.set_text(value)
        self.note.set_text(note or "")


class Table:
    """Rows on a grid of fixed columns under a header."""

    def __init__(self, columns: list[tuple[str, str]]) -> None:
        """Draw the header.

        Args:
            columns: (title, css grid width) of each column, such as ("Name", "2fr").
        """
        self.template = " ".join(width for _, width in columns)

        with ui.grid().classes("w-full gap-x-4 list-head").style(f"grid-template-columns: {self.template}"):
            for title, _ in columns:
                ui.label(title)

    def row(self, on_click: Callable[[], Any] | None = None) -> ui.grid:
        """Add a row to fill with one element per column.

        Args:
            on_click: function called when the row is clicked. None for a row that is not clicked.
        """
        row = ui.grid().classes("w-full gap-x-4 list-row").style(f"grid-template-columns: {self.template}")

        if on_click:
            row.classes("clickable").on("click", on_click)

        return row


async def drop_focus() -> None:
    """Drop the focus before a redraw, since removing the element with the focus makes the browser scroll away."""
    await ui.run_javascript("document.activeElement?.blur()")


def stop_click(element: ui.element) -> ui.element:
    """Keep a click on the element from reaching a clickable row under it, such as a button in a row."""
    return element.on("click.stop", lambda: None)


def code_view(text: str) -> ui.label:
    """Draw text such as a yaml file or a report in a monospace box."""
    return ui.label(text).classes("code-view w-full")


# buttons

def primary_button(text: str, icon: str | None = None, on_click: Callable[[], Any] | None = None) -> ui.button:
    """Draw the main button of a place.

    Args:
        text: text of the button.
        icon: material icon name. None for no icon.
        on_click: function called when the button is clicked. None for nothing.
    """
    return ui.button(text, icon=icon, on_click=on_click)


def secondary_button(text: str, icon: str | None = None, on_click: Callable[[], Any] | None = None) -> ui.button:
    """Draw an outlined button for the other actions.

    Args:
        text: text of the button.
        icon: material icon name. None for no icon.
        on_click: function called when the button is clicked. None for nothing.
    """
    return ui.button(text, icon=icon, on_click=on_click).props("outline color=secondary").classes("btn-secondary")


def multi_select(options: list[str], label: str, value: list[str]) -> ui.select:
    """Draw a select of several options, shown as chips, such as the devices of a schedule."""
    return ui.select(options, label=label, value=value, multiple=True).props("use-chips")


def text_button(text: str, on_click: Callable[[], Any] | None = None) -> ui.button:
    """Draw a quiet button without a frame, such as Cancel.

    Args:
        text: text of the button.
        on_click: function called when the button is clicked. None for nothing.
    """
    return ui.button(text, on_click=on_click).props("flat color=grey-8")


def danger_button(text: str, icon: str | None = None, on_click: Callable[[], Any] | None = None) -> ui.button:
    """Draw an outlined red button for an action that stops or removes something.

    Args:
        text: text of the button.
        icon: material icon name. None for no icon.
        on_click: function called when the button is clicked. None for nothing.
    """
    return ui.button(text, icon=icon, on_click=on_click).props("outline color=negative")


def icon_button(icon: str, tooltip: str, on_click: Callable[[], Any] | None = None) -> ui.button:
    """Draw a round button with only an icon, explained by its tooltip.

    Args:
        icon: material icon name.
        tooltip: text shown when the pointer is on the button.
        on_click: function called when the button is clicked. None for nothing.
    """
    return ui.button(icon=icon, on_click=on_click).props("flat round dense color=grey-7").tooltip(tooltip)


class MenuButton:
    """Button with a menu whose items are made again each time it opens, so that they are never stale."""

    def __init__(self, text: str, icon: str, draw_items: Callable[[], Any], primary: bool = False) -> None:
        """Draw the button.

        Args:
            text: text of the button.
            icon: material icon name.
            draw_items: function that draws the menu items, called when the menu opens.
            primary: whether the button is filled, as the main button of a place. Defaults to False.
        """
        self.draw_items = draw_items
        self.button = primary_button(text, icon) if primary else secondary_button(text, icon)

        with self.button:
            self.menu = ui.menu().props("auto-close no-refocus").on_value_change(self.redraw)

    def redraw(self) -> None:
        """Draw the items again when the menu opens."""
        if not self.menu.value:
            return

        self.menu.clear()

        with self.menu:
            self.draw_items()


def menu_button(text: str, icon: str, options: Callable[[], list[str]], on_choose: Callable[[str], Any], caption: str | None = None, primary: bool = False) -> MenuButton:
    """Draw a button with a menu of options, such as the configs to add.

    Args:
        text: text of the button.
        icon: material icon name.
        options: function that returns the options, read when the menu opens.
        on_choose: function called with the chosen option.
        caption: small title over the options. None for no title.
        primary: whether the button is filled. Defaults to False.
    """
    def draw_items() -> None:
        if caption:
            ui.label(caption).classes("nav-caption px-4 pt-3 pb-1")

        for option in options():
            ui.menu_item(option, on_click=lambda option=option: on_choose(option))

    return MenuButton(text, icon, draw_items, primary)


# images

def image_view(path: Path, url: str) -> None:
    """Draw an image, or an empty frame when it does not exist yet.

    Args:
        path: image file, for its existence and its modification time.
        url: url of the image, which gets the time so that a redrawn image replaces the cached one.
    """
    if not path.exists():
        with ui.column().classes("image-empty w-full items-center justify-center"):
            ui.icon("image", size="28px")
            ui.label("No image yet")

        return

    # a plain img keeps the ratio of the image, where ui.image has a fixed one
    ui.element("img").props(f'src="{url}?v={path.stat().st_mtime_ns}"').classes("image-frame")


# messages

def run_command(command: Callable[[], Any], done: str | None = None) -> bool:
    """Run a command and show its refusal as a message instead of an error page.

    Args:
        command: command that raises ValueError when it is refused.
        done: message shown when it succeeds. None for no message.

    Returns:
        Whether the command succeeded.
    """
    try:
        command()
    except ValueError as error:
        ui.notify(str(error), type="negative", multi_line=True)
        return False

    if done:
        ui.notify(done, type="positive")

    return True


def confirm(question: str, action_text: str, on_yes: Callable[[], Any]) -> None:
    """Ask before an action that can not be undone, such as stopping a training.

    Args:
        question: question shown in the window.
        action_text: text of the button that confirms.
        on_yes: function run when the action is confirmed.
    """
    def yes() -> None:
        on_yes()
        dialog.close()

    with Dialog("Are you sure?", width="w-[420px]") as dialog:
        ui.label(question)

    with dialog.buttons:
        text_button("Cancel", dialog.close)
        ui.button(action_text, on_click=yes).props("color=negative")

    dialog.open()
