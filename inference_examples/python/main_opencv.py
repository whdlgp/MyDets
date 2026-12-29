from pathlib import Path
import argparse

import cv2
import numpy as np

from mydets_inference import ImageFile, Backend, Detector, Drawer


class OpencvBackend(Backend):
    """Run a model on the dnn module of opencv."""

    def build(self, onnx_path: Path) -> None:
        """Convert the onnx file to the model format of opencv."""
        # opencv uses the onnx format itself
        self.onnx_path = onnx_path

    def load(self) -> None:
        """Load the model."""
        self.net = cv2.dnn.readNetFromONNX(self.onnx_path, cv2.dnn.ENGINE_AUTO)
        self.output_names = self.net.getUnconnectedOutLayersNames()

    def run(self, model_input: np.ndarray) -> dict[str, np.ndarray]:
        """Run the model and return its raw outputs by name."""
        self.net.setInput(model_input)
        outputs = self.net.forward(self.output_names)
        return dict(zip(self.output_names, outputs))


def read_arguments() -> argparse.Namespace:
    """Read the arguments of the command line."""
    parser = argparse.ArgumentParser(description="Detect the objects of an image with opencv.")
    parser.add_argument("onnx_path", type=Path, help="onnx file exported by MyDets")
    parser.add_argument("names_path", type=Path, help="names.txt of the training")
    parser.add_argument("image_path", type=Path, help="image to detect the objects of")
    parser.add_argument("--score", type=float, default=0.3, help="minimum score of the detections")
    parser.add_argument("--size", type=int, nargs=2, default=[512, 512], help="width and height of the input of a dynamic onnx, multiples of 32")
    return parser.parse_args()


def main():
    """Detect the objects of an image with opencv, draw them and measure the time.

    Usage: uv run main_opencv.py <onnx_path> <names_path> <image_path> [--score SCORE] [--size WIDTH HEIGHT]
    Saved in the current directory as <image name>_opencv.jpg.
    """
    args = read_arguments()
    names = args.names_path.read_text(encoding="utf-8").splitlines()
    image = ImageFile(args.image_path).read()

    # detect
    detector = Detector(
        args.onnx_path, OpencvBackend(),
        score_threshold=args.score, dynamic_size=tuple(args.size)
    )
    detections = detector.detect(image)

    # draw
    out_path = Path(f"{args.image_path.stem}_opencv.jpg")
    ImageFile(out_path).save(Drawer(names).draw(image, detections))
    print(f"Saved: {out_path}")

    # measure
    preprocess, inference, postprocess = detector.measure(image)
    print(f"preprocess: {preprocess:.1f} ms")
    print(f"inference: {inference:.1f} ms")
    print(f"postprocess: {postprocess:.1f} ms")


if __name__ == "__main__":
    main()