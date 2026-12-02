from pathlib import Path

from nicegui import ui
from ruamel.yaml import YAML

from supervisor.process import Exports
from webui.common.components import Section, empty_card, image_view, primary_button
from webui.common.images import ImagePicker
from webui.common.jobs import Job
from webui.common.runs import list_dataset_images, list_onnx, list_weights, output_dir, read_run_config, run_url
from webui.common.watch import Watcher

CONFIG = {
    "opset": 19,
    "modes": {"fp16": "FP16", "int8_static": "INT8 static", "int8_dynamic": "INT8 dynamic"},
    "tools": {"verify": "Verify", "inference": "Inference"}
}


class ExportPanel:
    """Export of the best weights to onnx, quantization of the onnx files, and their verify and inference on an image."""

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
                empty_card("ios_share", "No weights yet", "Export is possible after the first epoch.")

        Watcher(lambda: list_weights(name), self.update_weights, self.weights)

    def build(self) -> None:
        """Draw the export, the quantization, the tools and the output, once the training has weights."""
        self.view.clear()

        with self.view:
            with ui.grid(columns=2).classes("w-full gap-4"):
                self.draw_export()
                self.draw_quantize()

            self.draw_tools()

            with Section("Output", "Output of the last onnx command"):
                self.job = Job(f"onnx.{self.name}", self.update_files)

        self.update_files()

    def draw_export(self) -> None:
        """Draw the choice of weights, input size, opset and simplify."""
        config = YAML(typ="safe").load(read_run_config(self.name))
        width, height = config["common"]["image_size"]
        section = Section("Export", "Save a best weights file as onnx")

        with section.actions:
            primary_button("Export", "ios_share", self.export)

        with section:
            with ui.row().classes("w-full items-end gap-4"):
                self.export_weights = ui.select(self.weights, label="Weights", value=self.weights[-1]).classes("w-40")
                self.size_mode = ui.toggle({"fixed": "Fixed size", "dynamic": "Dynamic"}, value="fixed", on_change=self.switch_size)

            with ui.row().classes("w-full items-end gap-4"):
                self.width = ui.number("Width", value=width, min=32, step=32, precision=0).classes("w-24")
                self.height = ui.number("Height", value=height, min=32, step=32, precision=0).classes("w-24")
                self.opset = ui.number("Opset", value=CONFIG["opset"], min=11, precision=0).classes("w-24")
                self.simplify = ui.checkbox("Simplify")

    def draw_quantize(self) -> None:
        """Draw the choice of an onnx file and a quantization mode."""
        section = Section("Quantize", "Convert an onnx file to FP16 or INT8")

        with section.actions:
            primary_button("Quantize", "compress", self.quantize)

        with section:
            self.quantize_file = ui.select([], label="ONNX file").classes("w-full")
            self.mode = ui.toggle(CONFIG["modes"], value="fp16")

    def draw_tools(self) -> None:
        """Draw the verify and the inference of an onnx file on an image, with the image they save."""
        section = Section("Verify and inference", "Compare an onnx file with its weights, or detect with it, on an image")

        with section.actions:
            primary_button("Run", "play_arrow", self.run_tool)

        with section:
            with ui.row().classes("w-full items-end gap-4"):
                self.tool_file = ui.select([], label="ONNX file", on_change=self.show_tool_image).classes("w-80")
                self.tool = ui.toggle(CONFIG["tools"], value="verify", on_change=self.show_tool_image)

            self.picker = ImagePicker(list_dataset_images(self.name), self.show_tool_image)
            self.tool_image = ui.column().classes("w-full max-w-2xl")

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

        self.export_weights.set_options(weights, value=self.export_weights.value)

    def update_files(self) -> None:
        """Offer the onnx files that exist, keeping the chosen ones, and draw the image of the last tool run."""
        files = [path.name for path in list_onnx(self.name)]

        for select in [self.quantize_file, self.tool_file]:
            value = select.value if select.value in files else next(iter(files), None)
            select.set_options(files, value=value)

        self.show_tool_image()

    def switch_size(self) -> None:
        """Let the size be typed only for a fixed size."""
        fixed = self.size_mode.value == "fixed"
        self.width.set_enabled(fixed)
        self.height.set_enabled(fixed)

    # runs

    def export(self) -> None:
        """Export the chosen weights with engine.onnx export."""
        dynamic = self.size_mode.value == "dynamic"
        size = None if dynamic else [int(self.width.value), int(self.height.value)]
        self.job.run(lambda: Exports().export(self.name, [self.export_weights.value], size, dynamic, int(self.opset.value), self.simplify.value), f"Exporting {self.export_weights.value}")

    def quantize(self) -> None:
        """Quantize the chosen onnx file with engine.onnx quantize."""
        if not self.quantize_file.value:
            ui.notify("Choose an onnx file first", type="warning")
            return

        self.job.run(lambda: Exports().quantize(self.name, self.quantize_file.value, self.mode.value), f"Quantizing to {CONFIG['modes'][self.mode.value]}")

    def run_tool(self) -> None:
        """Run verify or inference of the chosen onnx file on the chosen image."""
        if not self.tool_file.value or not self.picker.path:
            ui.notify("Choose an onnx file and an image first", type="warning")
            return

        command = Exports().verify if self.tool.value == "verify" else Exports().run
        self.job.run(lambda: command(self.name, self.tool_file.value, str(self.picker.path)), f"Running {self.tool.value}")

    # results

    def show_tool_image(self) -> None:
        """Draw the image that verify or inference saved for the chosen file and image, as engine.onnx names it."""
        self.tool_image.clear()

        if not self.tool_file.value or not self.picker.path:
            return

        path = output_dir(self.name).export / f"{self.picker.path.stem}_{Path(self.tool_file.value).stem}_{self.tool.value}.jpg"

        with self.tool_image:
            image_view(path, run_url(path))
