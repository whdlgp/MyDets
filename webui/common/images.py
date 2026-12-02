from collections.abc import Callable
from pathlib import Path
from typing import Any
import random
import tempfile
import uuid

from nicegui import events, ui

from webui.common.components import secondary_button

CONFIG = {
    "upload_dir": Path(tempfile.gettempdir()) / "mydets_webui_uploads"
}


class ImagePicker:
    """Image to run a command on: an uploaded one, or else one of the val images of the dataset."""

    def __init__(self, dataset_images: list[Path], on_change: Callable[[], Any] | None = None) -> None:
        """Draw the chosen image with the buttons to change it.

        Args:
            dataset_images: val images of the dataset of the training, used while no image is uploaded.
            on_change: function called after the image changed. None for nothing.
        """
        self.dataset_images = dataset_images
        self.on_change = on_change
        self.dataset_image = random.choice(dataset_images) if dataset_images else None
        self.uploaded = None

        with ui.row().classes("w-full items-center gap-4 no-wrap"):
            self.preview = ui.column().classes("w-28 shrink-0")

            with ui.column().classes("gap-2 grow min-w-0"):
                self.caption = ui.label().classes("text-sm truncate")

                with ui.row().classes("items-center gap-2"):
                    secondary_button("Other dataset image", "shuffle", self.shuffle)
                    secondary_button("Upload image", "upload", self.pick_file)

        # the uploader stays hidden, and the button opens its file dialog
        self.upload = ui.upload(auto_upload=True, on_upload=self.save_upload).props("accept=image/*").classes("hidden")

        self.show()

    @property
    def path(self) -> Path | None:
        """Return the chosen image, None when there is neither an upload nor a dataset image."""
        return self.uploaded or self.dataset_image

    def show(self) -> None:
        """Show the chosen image and where it comes from."""
        self.preview.clear()

        with self.preview:
            if self.path:
                ui.image(self.path).classes("w-28 h-20 rounded-lg image-frame").props("fit=contain")

        if self.uploaded:
            self.caption.set_text(f"Uploaded: {self.uploaded.name.split('_', 1)[1]}")
        elif self.dataset_image:
            self.caption.set_text(f"Dataset: {self.dataset_image.name}")
        else:
            self.caption.set_text("No dataset image, upload one")

    def shuffle(self) -> None:
        """Choose another val image of the dataset, dropping the upload."""
        self.uploaded = None

        if self.dataset_images:
            self.dataset_image = random.choice(self.dataset_images)

        self.report_change()

    def pick_file(self) -> None:
        """Open the file dialog of the browser to upload an image."""
        self.upload.run_method("pickFiles")

    async def save_upload(self, event: events.UploadEventArguments) -> None:
        """Keep an uploaded image under a unique name, so that the engine can read it and the browser does not show a cached one."""
        CONFIG["upload_dir"].mkdir(parents=True, exist_ok=True)
        path = CONFIG["upload_dir"] / f"{uuid.uuid4().hex[:8]}_{Path(event.file.name).name}"
        await event.file.save(path)
        self.uploaded = path
        self.upload.reset()
        self.report_change()

    def report_change(self) -> None:
        """Show the new image and report the change."""
        self.show()

        if self.on_change:
            self.on_change()
