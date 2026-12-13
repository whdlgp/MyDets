from pathlib import Path

from nicegui import ui
from ruamel.yaml import YAML

from supervisor.process import Predictions
from webui.common.components import Section, empty_card, image_view, primary_button, secondary_button
from webui.common.devices import list_device_users
from webui.common.images import ImagePicker
from webui.common.jobs import Job
from webui.common.runs import list_dataset_images, list_weights, output_dir, read_run_config, run_url
from webui.common.watch import Watcher

CONFIG = {
    "num_images": 16,
    "seed": 0
}


def list_free_devices() -> list[str]:
    """List the devices that no process uses."""
    return [device for device, user in list_device_users().items() if user is None]


class PredictPanel:
    """Detections of the best weights, on a grid of dataset images or on one chosen image."""

    def __init__(self, name: str) -> None:
        """Draw the panel, which waits for the first best weights of a training that has just started.

        Args:
            name: training name.
        """
        self.name = name
        self.weights = list_weights(name)
        self.view = ui.column().classes("w-full gap-4")

        if self.weights:
            self.build()
        else:
            with self.view:
                empty_card("image_search", "No weights yet", "Predictions are possible after the first epoch.")

        Watcher(lambda: list_weights(name), self.update_weights, self.weights)

    def build(self) -> None:
        """Draw the settings, the grid and the single image, once the training has weights."""
        self.view.clear()

        with self.view:
            self.draw_settings()
            self.draw_grid()
            self.draw_single()

        # made last, since its end draws the results of the sections
        with self.job_area:
            self.job = Job(f"predict.{self.name}", self.show_results)

        Watcher(list_free_devices, self.update_devices, self.device.options)

    def draw_settings(self) -> None:
        """Draw the weights, the number of images, the seed, the score threshold and the device, with the output of the last run."""
        free = list_free_devices()
        config = YAML(typ="safe").load(read_run_config(self.name))
        score_threshold = config.get("predict", {}).get("score_threshold")

        with Section("Settings", "Used by the grid and by the single image"):
            with ui.row().classes("w-full items-end gap-6"):
                with ui.column().classes("gap-1"):
                    ui.label("Weights").classes("stat-label")
                    self.weights_row = ui.row().classes("gap-4")

                self.num_images = ui.number("Images", value=CONFIG["num_images"], min=1, precision=0).classes("w-28")
                self.seed = ui.number("Seed", value=CONFIG["seed"], min=0, precision=0).classes("w-28")
                self.score_threshold = ui.number("Score", value=score_threshold, min=0, max=1, step=0.05, precision=2).classes("w-28")
                self.device = ui.select(free, label="Device", value=free[0] if free else None).classes("w-36")

            self.job_area = ui.column().classes("w-full")

        self.draw_weight_boxes()

    def draw_weight_boxes(self) -> None:
        """Draw a checkbox per weights file, all checked."""
        self.weights_row.clear()

        with self.weights_row:
            self.weight_boxes = {weights: ui.checkbox(weights, value=True).classes("mono") for weights in self.weights}

    def draw_grid(self) -> None:
        """Draw the grids of random val images, one per weights file."""
        section = Section("Dataset grid", "Random val images of the dataset, the same images for the same seed")

        with section.actions:
            secondary_button("New images", "shuffle", self.predict_new_grid)
            primary_button("Draw", "grid_view", self.predict_grid)

        with section:
            self.grid = ui.column().classes("w-full")

        self.show_images(self.grid, "grid")

    def draw_single(self) -> None:
        """Draw the chosen image and its detections."""
        section = Section("Single image", "An uploaded image, or else a val image of the dataset")

        with section.actions:
            primary_button("Predict", "image_search", self.predict_single)

        with section:
            self.picker = ImagePicker(list_dataset_images(self.name), self.show_single)
            self.single = ui.column().classes("w-full")

        self.show_single()

    # updates

    def update_weights(self, weights: list[str]) -> None:
        """Build the panel at the first weights, and offer the weights that appear later."""
        had_weights = bool(self.weights)
        self.weights = weights

        if not weights:
            return

        if not had_weights:
            self.build()
            return

        self.draw_weight_boxes()
        self.show_results()

    def update_devices(self, free: list[str]) -> None:
        """Offer the devices that are free now, keeping the chosen one while it is free."""
        value = self.device.value if self.device.value in free else next(iter(free), None)
        self.device.set_options(free, value=value)

    # runs

    def predict(self, input_path: Path | None) -> None:
        """Draw the detections of the chosen weights on an image or a folder of images."""
        weights = [name for name, box in self.weight_boxes.items() if box.value]

        if input_path is None or not weights or not self.device.value:
            ui.notify("Choose the weights, a free device and an image first", type="warning")
            return

        self.job.run(lambda: Predictions().start(self.name, str(input_path), weights, int(self.num_images.value), int(self.seed.value), self.score_threshold.value, self.device.value), f"Predicting with {', '.join(weights)}")

    def predict_grid(self) -> None:
        """Draw the grid of the current seed."""
        images = list_dataset_images(self.name)
        self.predict(images[0].parent if images else None)

    def predict_new_grid(self) -> None:
        """Draw the grid of the next seed, which picks other images."""
        self.seed.set_value(int(self.seed.value) + 1)
        self.predict_grid()

    def predict_single(self) -> None:
        """Draw the detections on the chosen image."""
        self.predict(self.picker.path)

    # results

    def show_results(self) -> None:
        """Draw the images of the grid and of the single image."""
        self.show_images(self.grid, "grid")
        self.show_single()

    def show_single(self) -> None:
        """Draw the detections of each weights file on the chosen image."""
        self.show_images(self.single, self.picker.path.stem if self.picker.path else "")

    def show_images(self, view: ui.column, stem: str) -> None:
        """Draw the predict images of a stem side by side, one per weights file, as engine.predict names them."""
        view.clear()

        with view, ui.grid(columns=len(self.weights)).classes("w-full gap-4"):
            for weights in self.weights:
                path = output_dir(self.name).predict / f"{stem}_{Path(weights).stem}.jpg"

                with ui.column().classes("gap-1"):
                    image_view(path, run_url(path))
                    ui.label(weights).classes("mono text-xs muted")
