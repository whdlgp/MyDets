from pathlib import Path

from .wrapper import ExportWrapper


class Exporter:
    """Export a detector to onnx."""

    def __init__(self, torch_model: ExportWrapper) -> None:
        """Initialize the exporter.

        Args:
            torch_model: torch model to export, with the input normalization inside.
        """
        ...

    def export(
        self, path: Path, image_size: tuple[int, int],
        dynamic: bool = ..., opset: int = ..., simplify: bool = ...
    ) -> None:
        """Export to an onnx file.

        Args:
            path: onnx file to save, with the input, the image size, the strides and the head type as metadata.
            image_size: (width, height) of the input, or of the trace when dynamic.
            dynamic: dynamic batch size and input size. Defaults to False.
            opset: onnx opset version. Defaults to 19.
            simplify: simplify the graph with onnxsim. Defaults to False.
        """
        ...
