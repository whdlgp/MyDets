from pathlib import Path
import argparse

import numpy as np
import onnxruntime as ort

from mydets_inference import ImageFile, Backend, Detector, Drawer


class OnnxRuntimeBackend(Backend):
    """Run a model on onnxruntime."""

    def __init__(self, device: str) -> None:
        """Initialize the backend.

        Args:
            device: "cuda" or "cpu".
        """
        self.device = device

    def build(self, onnx_path: Path) -> None:
        """Convert the onnx file to the model format of onnxruntime."""
        # onnxruntime uses the onnx format itself
        self.onnx_path = onnx_path

    def load(self) -> None:
        """Load the model on the device, and exit when it cannot use cuda."""
        provider = {"cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}[self.device]

        # load the cuda and cudnn libraries of the python packages
        if self.device == "cuda":
            ort.preload_dlls()

        self.session = ort.InferenceSession(self.onnx_path, providers=[provider])
        self.output_names = [output.name for output in self.session.get_outputs()]

        # onnxruntime falls back to the cpu without an error
        if provider not in self.session.get_providers():
            raise SystemExit("onnxruntime cannot use cuda, run with --device cpu")

        print(f"Running on {self.session.get_providers()[0]}")

    def run(self, model_input: np.ndarray) -> dict[str, np.ndarray]:
        """Run the model and return its raw outputs by name."""
        outputs = self.session.run(self.output_names, {"images": model_input})
        return dict(zip(self.output_names, outputs))


def read_arguments() -> argparse.Namespace:
    """Read the arguments of the command line."""
    parser = argparse.ArgumentParser(description="Detect the objects of an image with onnxruntime.")
    parser.add_argument("onnx_path", type=Path, help="onnx file exported by MyDets")
    parser.add_argument("names_path", type=Path, help="names.txt of the training")
    parser.add_argument("image_path", type=Path, help="image to detect the objects of")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="device of the inference")
    parser.add_argument("--score", type=float, default=0.3, help="minimum score of the detections")
    parser.add_argument("--size", type=int, nargs=2, default=[512, 512], help="width and height of the input of a dynamic onnx, multiples of 32")
    return parser.parse_args()


def main():
    """Detect the objects of an image with onnxruntime, draw them and measure the time.

    Usage: uv run main_onnxruntime.py <onnx_path> <names_path> <image_path> [--device cuda | cpu] [--score SCORE] [--size WIDTH HEIGHT]
    Saved in the current directory as <image name>_onnxruntime.jpg.
    """
    args = read_arguments()
    names = args.names_path.read_text(encoding="utf-8").splitlines()
    image = ImageFile(args.image_path).read()

    # detect
    detector = Detector(
        args.onnx_path, OnnxRuntimeBackend(args.device),
        score_threshold=args.score, dynamic_size=tuple(args.size)
    )
    detections = detector.detect(image)

    # draw
    out_path = Path(f"{args.image_path.stem}_onnxruntime.jpg")
    ImageFile(out_path).save(Drawer(names).draw(image, detections))
    print(f"Saved: {out_path}")

    # measure
    preprocess, inference, postprocess = detector.measure(image)
    print(f"preprocess: {preprocess:.1f} ms")
    print(f"inference: {inference:.1f} ms")
    print(f"postprocess: {postprocess:.1f} ms")


if __name__ == "__main__":
    main()