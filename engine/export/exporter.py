from pathlib import Path
import json

import onnx
import onnxsim
import torch

from .wrapper import ExportWrapper


def find_dynamic_axes(torch_model: ExportWrapper, image_size: tuple[int, int]) -> dict[str, dict[int, str]]:
    """Find the axes of the input and the outputs that change with the batch size and the input size.

    Args:
        torch_model: torch model to export.
        image_size: (width, height) of the export, compared with batch 2 at a larger size of multiples of the largest stride.

    Returns:
        Dynamic axes of each input and output name, in the form torch.onnx.export takes.
    """
    width, height = image_size
    stride = max(torch_model.detector.head.in_strides)
    device = torch_model.mean.device
    small = torch.zeros(1, 3, height, width, device=device)
    large = torch.zeros(2, 3, height + stride, width + 2 * stride, device=device)

    with torch.no_grad():
        small_outputs = torch_model.outputs(small)
        large_outputs = torch_model.outputs(large)

    axes = {"images": {0: "batch", 2: "height", 3: "width"}}

    # the batch axis goes from 1 to 2, the other changed axes follow the input size
    for name, small_output in small_outputs.items():
        large_output = large_outputs[name]
        changed = [i for i in range(small_output.dim()) if small_output.shape[i] != large_output.shape[i]]
        output_axes = {}

        for i in changed:
            is_batch = (small_output.shape[i], large_output.shape[i]) == (1, 2)
            output_axes[i] = "batch" if is_batch else f"{name}_{i}"

        if output_axes:
            axes[name] = output_axes

    return axes


class Exporter:
    """Export a detector to onnx."""

    def __init__(self, torch_model: ExportWrapper) -> None:
        """Initialize the exporter.

        Args:
            torch_model: torch model to export, with the input normalization inside.
        """
        self.torch_model = torch_model

    def export(
        self, path: Path, image_size: tuple[int, int],
        dynamic: bool = False, opset: int = 19, simplify: bool = False
    ) -> None:
        """Export to an onnx file.

        Args:
            path: onnx file to save, with the input, the image size, the strides and the head type as metadata.
            image_size: (width, height) of the input, or of the trace when dynamic.
            dynamic: dynamic batch size and input size. Defaults to False.
            opset: onnx opset version. Defaults to 19.
            simplify: simplify the graph with onnxsim. Defaults to False.
        """
        width, height = image_size
        head = self.torch_model.detector.head
        images = torch.zeros(1, 3, height, width, device=self.torch_model.mean.device)

        # the output names are the keys of the head outputs
        with torch.no_grad():
            output_names = list(self.torch_model.outputs(images))

        dynamic_axes = find_dynamic_axes(self.torch_model, image_size) if dynamic else None

        # export
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            self.torch_model, (images,), str(path),
            input_names=["images"], output_names=output_names, dynamic_axes=dynamic_axes,
            opset_version=opset, do_constant_folding=True, dynamo=False
        )
        onnx_model = onnx.load(str(path))

        if simplify:
            onnx_model, is_valid = onnxsim.simplify(onnx_model)

            if not is_valid:
                raise ValueError(f"onnxsim could not check the simplified graph of {path.name}")

        # metadata
        metadata = {
            "input": "images: RGB pixel values in [0, 255], float32, (batch, 3, height, width), normalized inside",
            "image_size": "dynamic" if dynamic else json.dumps(image_size),
            "strides": json.dumps(head.in_strides),
            "head": type(head).__name__
        }
        onnx.helper.set_model_props(onnx_model, metadata)
        onnx.checker.check_model(onnx_model)
        onnx.save(onnx_model, str(path))
