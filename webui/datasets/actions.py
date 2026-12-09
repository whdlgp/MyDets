from collections.abc import Callable
from typing import Any

from nicegui import ui

from supervisor.process import Datasets
from webui.common.components import Dialog, confirm, danger_button, primary_button, run_command, secondary_button, text_button


class DownloadDialog:
    """Long side of the images of a download, which then starts."""

    def __init__(self, name: str, start: Callable[[int | None], Any]) -> None:
        """Draw the window and open it.

        Args:
            name: dataset name.
            start: function that starts the download with the long side, None to keep the images as they are.
        """
        self.start = start

        with Dialog(f"Download {name}", "Shards extracted before are skipped, so a stopped download goes on") as self.dialog:
            self.long_side = ui.number("Long side in pixels, empty to keep the images", min=1, precision=0).classes("w-full")
            ui.label("Images with a longer side are shrunk, also the ones downloaded before.").classes("muted text-sm")

        with self.dialog.buttons:
            text_button("Cancel", self.dialog.close)
            primary_button("Download", "download", self.download)

        self.dialog.open()

    def download(self) -> None:
        """Start the download and close the window."""
        self.start(int(self.long_side.value) if self.long_side.value is not None else None)
        self.dialog.close()


class DatasetActions:
    """Stop button of a running download, or download button of a dataset that can be downloaded."""

    def __init__(self, name: str, state: str, downloadable: bool, start: Callable[[int | None], Any], on_done: Callable[[], Any], primary: bool = True) -> None:
        """Draw the button that fits the state.

        Args:
            name: dataset name.
            state: state of the dataset.
            downloadable: whether a source can download the dataset.
            start: function that starts the download with the long side of the images.
            on_done: function called after the download stopped.
            primary: whether the download button is filled, which a button in a list row is not. Defaults to True.
        """
        self.name = name
        self.on_done = on_done

        if state == "downloading":
            danger_button("Stop", "stop", self.ask_stop)
        elif downloadable and primary:
            primary_button("Download", "download", lambda: DownloadDialog(name, start))
        elif downloadable:
            secondary_button("Download", "download", lambda: DownloadDialog(name, start))

    def ask_stop(self) -> None:
        """Ask before stopping the download."""
        confirm(f"Stop the download of {self.name}? It goes on from the extracted shards when it starts again.", "Stop", self.stop)

    def stop(self) -> None:
        """Stop the download, which goes on from the extracted shards when it starts again."""
        if run_command(lambda: Datasets().stop(self.name), f"Stopped the download of {self.name}"):
            self.on_done()
