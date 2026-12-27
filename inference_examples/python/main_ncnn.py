from pathlib import Path
import argparse
import importlib.util
import math
import shutil
import subprocess

import ncnn
import numpy as np
import onnx
from onnx import numpy_helper

from mydets_inference import ImageFile, Backend, Detector, Drawer


# ==========================================================
# Custom kernels
# operators of DFINEDecoderLike that ncnn does not have
# ==========================================================
class Kernel(ncnn.Layer):
    """Operator that ncnn does not have, computed on the cpu with numpy."""

    # names of the values that are read from the model
    parameters = []

    def __init__(self) -> None:
        """Initialize the kernel."""
        super().__init__()
        self.one_blob_only = False

    def load_param(self, param_dict: ncnn.ParamDict) -> int:
        """Read the values of the parameters, None when the model has no value."""
        for index, name in enumerate(self.parameters):
            value = param_dict.get(index, math.nan)
            setattr(self, name, None if math.isnan(value) else value)

        return 0

    def forward(self, inputs: list[ncnn.Mat], outputs: list[ncnn.Mat], option: ncnn.Option) -> int:
        """Compute the outputs, called by ncnn."""
        results = self.compute(*[np.array(blob) for blob in inputs])

        for output, result in zip(outputs, results):
            result = np.ascontiguousarray(result, dtype=np.float32)
            output.clone_from(ncnn.Mat(result), option.blob_allocator)

        return 0

    def compute(self, *inputs: np.ndarray) -> list[np.ndarray]:
        """Compute the outputs from the inputs."""
        raise NotImplementedError

    def fill(self, values: tuple[np.ndarray, ...]) -> list[np.ndarray | float]:
        """Return the values with the constants of the parameters in their places."""
        values = iter(values)
        constants = [getattr(self, name) for name in self.parameters]
        return [next(values) if constant is None else constant for constant in constants]


# query selection: best class score of every candidate
class ReduceMax(Kernel):
    """Maximum over an axis."""

    parameters = ["axes", "keepdims"]

    def compute(self, data: np.ndarray) -> list[np.ndarray]:
        """Return the maximum."""
        return [data.max(axis=int(self.axes), keepdims=self.keepdims != 0)]


# query selection and score estimator: number of values that TopK selects
class Constant(Kernel):
    """Constant number."""

    parameters = ["expr"]

    def compute(self) -> list[np.ndarray]:
        """Return the number."""
        return [np.array([self.expr])]


# query selection: candidates with the best scores
# score estimator: largest values of the box distributions
class TopK(Kernel):
    """Largest or smallest values and their indices."""

    parameters = ["axis", "largest"]

    def compute(self, data: np.ndarray, count: np.ndarray) -> list[np.ndarray]:
        """Return the values and the indices."""
        axis = int(self.axis)
        order = np.argsort(data if self.largest == 0 else -data, axis=axis, kind="stable")
        indices = np.take(order, range(int(count.item())), axis=axis)
        return [np.take_along_axis(data, indices, axis=axis), indices]


# query selection: features of the selected candidates
class GatherElements(Kernel):
    """Values at the index of every element."""

    parameters = ["axis"]

    def compute(self, data: np.ndarray, indices: np.ndarray) -> list[np.ndarray]:
        """Return the values."""
        return [np.take_along_axis(data, indices.astype(np.int64), axis=int(self.axis))]


# query selection: anchors of the selected candidates
class Gather(Kernel):
    """Slices at the indices."""

    parameters = ["axis"]

    def compute(self, data: np.ndarray, indices: np.ndarray) -> list[np.ndarray]:
        """Return the slices."""
        return [np.take(data, indices.astype(np.int64), axis=int(self.axis))]


# inverse sigmoid of the boxes: values too close to 0 or 1
class Compare(Kernel):
    """Comparison of input and other, where one of them can be a constant."""

    parameters = ["input", "other"]
    operator = None

    def compute(self, *values: np.ndarray) -> list[np.ndarray]:
        """Return 1 where the comparison holds, 0 elsewhere."""
        first, second = self.fill(values)
        return [self.operator(first, second)]


class Greater(Compare):
    """Whether input is greater than other."""

    operator = np.greater


class Less(Compare):
    """Whether input is less than other."""

    operator = np.less


# inverse sigmoid of the boxes: limit the values too close to 0 or 1
class Where(Kernel):
    """Input where the condition holds and other elsewhere, where both can be a constant."""

    parameters = ["input", "other"]

    def compute(self, condition: np.ndarray, *values: np.ndarray) -> list[np.ndarray]:
        """Return the selected values."""
        first, second = self.fill(values)
        return [np.where(condition != 0, first, second)]


# operator names in the ncnn file
KERNELS = {
    "ReduceMax": ReduceMax,
    "pnnx.Expression": Constant,
    "TopK": TopK,
    "GatherElements": GatherElements,
    "Gather": Gather,
    "torch.gt": Greater,
    "torch.lt": Less,
    "torch.where": Where
}


# ==========================================================
# Inference
# ==========================================================
class NcnnBackend(Backend):
    """Run a model on ncnn."""

    def __init__(self, device: str, dynamic_size: tuple[int, int]) -> None:
        """Initialize the backend.

        Args:
            device: "vulkan" or "cpu".
            dynamic_size: (width, height) to convert with when the input size of the onnx file is dynamic.
        """
        self.device = device
        self.dynamic_size = dynamic_size

    def build(self, onnx_path: Path) -> None:
        """Convert the onnx file to the model format of ncnn, saved in build/ncnn."""
        folder = Path("build/ncnn")
        folder.mkdir(parents=True, exist_ok=True)
        self.tmp_path = folder / f"{onnx_path.stem}_tmp.onnx"
        self.param_path = folder / f"{onnx_path.stem}.ncnn.param"
        self.bin_path = folder / f"{onnx_path.stem}.ncnn.bin"

        self.prepare(onnx_path)
        self.convert()
        self.restore()

    def prepare(self, onnx_path: Path) -> None:
        """Save a copy of the onnx file, with the parts that pnnx cannot read changed."""
        model = onnx.load(onnx_path)
        graph = model.graph
        self.output_ranks = {output.name: len(output.type.tensor_type.shape.dim) for output in graph.output}

        # ncnn needs a fixed input size
        width, height = self.dynamic_size

        for dim, value in zip(graph.input[0].type.tensor_type.shape.dim, (1, 3, height, width)):
            dim.dim_value = dim.dim_value or value

        # pnnx crashes when a required output is unused
        used = {name for node in graph.node for name in node.input} | set(self.output_ranks)

        for node in graph.node:
            required = onnx.defs.get_schema(node.op_type).min_output

            for name in node.output[:required]:
                if name not in used:
                    graph.output.append(onnx.ValueInfoProto(name=name))

        # pnnx loses a single axis, so write it twice
        constants = {tensor.name: tensor for tensor in graph.initializer}
        constants |= {node.output[0]: node.attribute[0].t for node in graph.node if node.op_type == "Constant"}

        for node in graph.node:
            if node.op_type.startswith("Reduce") and node.op_type not in KERNELS and len(node.input) == 2:
                axes = numpy_helper.to_array(constants[node.input[1]])

                if axes.size == 1:
                    node.input[1] = f"{node.name}_axes"
                    graph.initializer.append(numpy_helper.from_array(axes.repeat(2), node.input[1]))

        onnx.save(model, self.tmp_path)

    def convert(self) -> None:
        """Convert the saved onnx file with pnnx, the converter of ncnn."""
        # the python functions of pnnx need PyTorch, its program does not
        package = Path(importlib.util.find_spec("pnnx").origin).parent
        program = shutil.which("pnnx", path=str(package))
        command = [program, str(self.tmp_path), "fp16=0", f"ncnnparam={self.param_path}", f"ncnnbin={self.bin_path}"]
        result = subprocess.run(command, capture_output=True, text=True, errors="replace")

        if result.returncode != 0:
            raise SystemExit(f"pnnx cannot convert the onnx file\n{result.stderr}")

    def restore(self) -> None:
        """Write the parameters of the custom kernels, which pnnx leaves out of the ncnn file."""
        pnnx_path = self.tmp_path.with_suffix(".pnnx.param")
        operators = {line.split()[1]: line.split()[2:] for line in pnnx_path.read_text().splitlines()[2:]}
        lines = self.param_path.read_text().splitlines()

        for i, line in enumerate(lines[2:], start=2):
            kind, name = line.split()[:2]

            if kind not in KERNELS:
                continue

            values = dict(field.split("=", 1) for field in operators[name] if "=" in field)
            shapes = [value for key, value in values.items() if key.startswith("#")]

            for index, parameter in enumerate(KERNELS[kind].parameters):
                if parameter not in values:
                    continue

                value = float(values[parameter])

                # ncnn has no batch axis, so count the axis from the last
                if parameter in ("axis", "axes") and value >= 0:
                    value -= shapes[0].count(",") + 1

                lines[i] += f" {index}={value:e}"

        self.param_path.write_text("\n".join(lines) + "\n")

    def load(self) -> None:
        """Load the model on the device, and exit when it cannot use vulkan."""
        if self.device == "vulkan" and ncnn.get_gpu_count() == 0:
            raise SystemExit("ncnn cannot use vulkan, run with --device cpu")

        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = self.device == "vulkan"

        # the custom kernels crash in the light mode
        self.net.opt.lightmode = False

        # ncnn does not keep the kernels alive
        self.kernels = []

        for name, kernel in KERNELS.items():
            self.net.register_custom_layer(name, lambda kernel=kernel: self.create_kernel(kernel), lambda layer: None)

        if self.net.load_param(str(self.param_path)) != 0 or self.net.load_model(str(self.bin_path)) != 0:
            raise SystemExit("ncnn cannot load the model")

        if self.device == "vulkan":
            print(f"Running on {ncnn.get_gpu_info(ncnn.get_default_gpu_index()).device_name()}")
        else:
            print("Running on CPU")

    def create_kernel(self, kernel: type[Kernel]) -> Kernel:
        """Create a custom kernel, called by ncnn."""
        self.kernels.append(kernel())
        return self.kernels[-1]

    def run(self, model_input: np.ndarray) -> dict[str, np.ndarray]:
        """Run the model and return its raw outputs by name."""
        image = np.ascontiguousarray(model_input[0])
        extractor = self.net.create_extractor()
        extractor.input("in0", ncnn.Mat(image))
        outputs = {}

        for i, (name, rank) in enumerate(self.output_ranks.items()):
            output = np.array(extractor.extract(f"out{i}")[1])

            # ncnn leaves out the batch axis
            outputs[name] = output.reshape((1,) * (rank - output.ndim) + output.shape)

        return outputs


# ==========================================================
# Main
# ==========================================================
def read_arguments() -> argparse.Namespace:
    """Read the arguments of the command line."""
    parser = argparse.ArgumentParser(description="Detect the objects of an image with ncnn.")
    parser.add_argument("onnx_path", type=Path, help="onnx file exported by MyDets")
    parser.add_argument("names_path", type=Path, help="names.txt of the training")
    parser.add_argument("image_path", type=Path, help="image to detect the objects of")
    parser.add_argument("--device", choices=["vulkan", "cpu"], default="vulkan", help="device of the inference")
    parser.add_argument("--score", type=float, default=0.3, help="minimum score of the detections")
    parser.add_argument("--size", type=int, nargs=2, default=[512, 512], help="width and height of the input of a dynamic onnx, multiples of 32")
    return parser.parse_args()


def main():
    """Detect the objects of an image with ncnn, draw them and measure the time.

    Usage: uv run main_ncnn.py <onnx_path> <names_path> <image_path> [--device vulkan | cpu] [--score SCORE] [--size WIDTH HEIGHT]
    Saved in the current directory as <image name>_ncnn.jpg.
    """
    args = read_arguments()
    names = args.names_path.read_text(encoding="utf-8").splitlines()
    image = ImageFile(args.image_path).read()
    dynamic_size = tuple(args.size)

    # detect
    detector = Detector(
        args.onnx_path, NcnnBackend(args.device, dynamic_size),
        score_threshold=args.score, dynamic_size=dynamic_size
    )
    detections = detector.detect(image)

    # draw
    out_path = Path(f"{args.image_path.stem}_ncnn.jpg")
    ImageFile(out_path).save(Drawer(names).draw(image, detections))
    print(f"Saved: {out_path}")

    # measure
    preprocess, inference, postprocess = detector.measure(image)
    print(f"preprocess: {preprocess:.1f} ms")
    print(f"inference: {inference:.1f} ms")
    print(f"postprocess: {postprocess:.1f} ms")


if __name__ == "__main__":
    main()