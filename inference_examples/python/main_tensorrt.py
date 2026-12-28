from pathlib import Path
from typing import Any
import argparse

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart

from mydets_inference import ImageFile, Backend, Detector, Drawer


class TensorrtBackend(Backend):
    """Run a model on tensorrt."""

    def __init__(self, dynamic_size: tuple[int, int]) -> None:
        """Initialize the backend, and exit when it cannot use cuda.

        Args:
            dynamic_size: (width, height) to convert with when the input size of the onnx file is dynamic.
        """
        self.dynamic_size = dynamic_size
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.device_name = self.call_cuda(cudart.cudaGetDeviceProperties(0)).name.decode()

    def build(self, onnx_path: Path) -> None:
        """Convert the onnx file to the model format of tensorrt, saved in build/tensorrt."""
        folder = Path("build/tensorrt")
        folder.mkdir(parents=True, exist_ok=True)
        self.engine_path = folder / f"{onnx_path.stem}.engine"

        # read the onnx file
        builder = trt.Builder(self.logger)
        network = builder.create_network()
        parser = trt.OnnxParser(network, self.logger)

        if not parser.parse(onnx_path.read_bytes()):
            raise SystemExit("tensorrt cannot read the onnx file")

        # fix the input size
        image = network.get_input(0)

        if -1 in tuple(image.shape):
            width, height = self.dynamic_size
            image.shape = (1, 3, height, width)

        # convert
        print("Building the engine, this can take minutes")
        engine = builder.build_serialized_network(network, builder.create_builder_config())

        if engine is None:
            raise SystemExit("tensorrt cannot convert the onnx file")

        self.engine_path.write_bytes(engine)

    def load(self) -> None:
        """Load the model on the device, and allocate the inputs and the outputs."""
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(self.engine_path.read_bytes())
        self.context = self.engine.create_execution_context()
        self.stream = self.call_cuda(cudart.cudaStreamCreate())
        self.addresses = {}
        self.outputs = {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            array = np.empty(shape, trt.nptype(self.engine.get_tensor_dtype(name)))

            self.addresses[name] = self.call_cuda(cudart.cudaMalloc(array.nbytes))
            self.context.set_tensor_address(name, self.addresses[name])

            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                self.outputs[name] = array

        print(f"Running on {self.device_name}")

    def run(self, model_input: np.ndarray) -> dict[str, np.ndarray]:
        """Run the model and return its raw outputs by name."""
        image = np.ascontiguousarray(model_input)
        to_device = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
        to_host = cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost

        self.call_cuda(cudart.cudaMemcpy(self.addresses["images"], image.ctypes.data, image.nbytes, to_device))
        self.context.execute_async_v3(self.stream)
        self.call_cuda(cudart.cudaStreamSynchronize(self.stream))

        for name, output in self.outputs.items():
            self.call_cuda(cudart.cudaMemcpy(output.ctypes.data, self.addresses[name], output.nbytes, to_host))

        return self.outputs

    @staticmethod
    def call_cuda(result: tuple) -> Any:
        """Return the value of a cuda function, and exit when it failed."""
        error, *values = result

        if error != cudart.cudaError_t.cudaSuccess:
            raise SystemExit(f"cuda failed with {error.name}")

        return values[0] if values else None


def read_arguments() -> argparse.Namespace:
    """Read the arguments of the command line."""
    parser = argparse.ArgumentParser(description="Detect the objects of an image with tensorrt.")
    parser.add_argument("onnx_path", type=Path, help="onnx file exported by MyDets")
    parser.add_argument("names_path", type=Path, help="names.txt of the training")
    parser.add_argument("image_path", type=Path, help="image to detect the objects of")
    parser.add_argument("--score", type=float, default=0.3, help="minimum score of the detections")
    parser.add_argument("--size", type=int, nargs=2, default=[512, 512], help="width and height of the input of a dynamic onnx, multiples of 32")
    return parser.parse_args()


def main():
    """Detect the objects of an image with tensorrt, draw them and measure the time.

    Usage: uv run main_tensorrt.py <onnx_path> <names_path> <image_path> [--score SCORE] [--size WIDTH HEIGHT]
    Saved in the current directory as <image name>_tensorrt.jpg.
    """
    args = read_arguments()
    names = args.names_path.read_text(encoding="utf-8").splitlines()
    image = ImageFile(args.image_path).read()
    dynamic_size = tuple(args.size)

    # detect
    detector = Detector(
        args.onnx_path, TensorrtBackend(dynamic_size),
        score_threshold=args.score, dynamic_size=dynamic_size
    )
    detections = detector.detect(image)

    # draw
    out_path = Path(f"{args.image_path.stem}_tensorrt.jpg")
    ImageFile(out_path).save(Drawer(names).draw(image, detections))
    print(f"Saved: {out_path}")

    # measure
    preprocess, inference, postprocess = detector.measure(image)
    print(f"preprocess: {preprocess:.1f} ms")
    print(f"inference: {inference:.1f} ms")
    print(f"postprocess: {postprocess:.1f} ms")


if __name__ == "__main__":
    main()
