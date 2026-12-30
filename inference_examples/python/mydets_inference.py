from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Self
import json
import math
import time

import cv2
import numpy as np


# ==========================================================
# Model information
# ==========================================================


@dataclass
class ModelInfo:
    """Metadata that MyDets writes in an onnx file, with input_size as (width, height)."""

    input_size: tuple[int, int]
    strides: list[int]
    head: str

    @classmethod
    def read(cls, onnx_path: Path, dynamic_size: tuple[int, int]) -> Self:
        """Read the metadata of an onnx file.

        Args:
            onnx_path: onnx file exported by MyDets.
            dynamic_size: (width, height) to use when the input size of the onnx file is dynamic.
        """
        metadata = {}

        # an onnx file is a protobuf message, with the metadata in the field 14 as pairs of a key and a value
        for pair in cls.read_fields(onnx_path.read_bytes(), 14):
            key, value = cls.read_fields(pair, 1)[0], cls.read_fields(pair, 2)[0]
            metadata[key.decode()] = value.decode()

        is_dynamic = metadata["image_size"] == "dynamic"
        input_size = dynamic_size if is_dynamic else tuple(json.loads(metadata["image_size"]))
        return cls(input_size, json.loads(metadata["strides"]), metadata["head"])

    @classmethod
    def read_fields(cls, message: bytes, number: int) -> list[bytes]:
        """Read the values of a field in a protobuf message.

        Args:
            message: bytes of the message.
            number: number of the field, which must hold a string or a message.
        """
        values = []
        position = 0

        while position < len(message):
            tag, position = cls.read_integer(message, position)
            value, position = cls.read_integer(message, position)

            # the type is in the lower 3 bits, where 2 is a string or a message and the integer is its length
            if tag & 7 == 2:
                if tag >> 3 == number:
                    values.append(message[position:position + value])

                position += value

        return values

    @staticmethod
    def read_integer(message: bytes, position: int) -> tuple[int, int]:
        """Read an integer in a protobuf message, stored as 7 bits per byte.

        Args:
            message: bytes of the message.
            position: position of the first byte.

        Returns:
            Integer, and the position after it.
        """
        value, shift = 0, 0

        while message[position] >= 0x80:
            value |= (message[position] & 0x7F) << shift
            position += 1
            shift += 7

        return value | message[position] << shift, position + 1


# ==========================================================
# Preprocessing
# ==========================================================


class Preprocess:
    """Preprocessing steps of an image."""

    @staticmethod
    def letterbox(image: np.ndarray, input_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Resize an image keeping its aspect ratio, and pad it with gray to the input size.

        Args:
            image: BGR image.
            input_size: (width, height) of the model input.

        Returns:
            Padded image, and the scale and the offset that the image got, each as (x, y, x, y).
        """
        width, height = input_size
        image_height, image_width = image.shape[:2]

        if width * image_height < height * image_width:
            new_width, new_height = width, image_height * width // image_width
        else:
            new_width, new_height = image_width * height // image_height, height

        left, top = (width - new_width) // 2, (height - new_height) // 2
        padded = np.full((height, width, 3), 128, np.uint8)
        padded[top:top + new_height, left:left + new_width] = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

        scale = np.array([new_width / image_width, new_height / image_height] * 2)
        offset = np.array([left, top] * 2)
        return padded, scale, offset

    @staticmethod
    def to_nchw(image: np.ndarray) -> np.ndarray:
        """Convert a BGR image to RGB float32 of shape (1, 3, height, width)."""
        rgb = image[:, :, ::-1]
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)


# ==========================================================
# Inference
# ==========================================================


class Backend(ABC):
    """Interface of a backend that runs the model."""

    @abstractmethod
    def build(self, onnx_path: Path) -> None:
        """Convert an onnx file to the model format of the backend.

        Args:
            onnx_path: onnx file exported by MyDets.
        """

    @abstractmethod
    def load(self) -> None:
        """Load the converted model on the device."""

    @abstractmethod
    def run(self, model_input: np.ndarray) -> dict[str, np.ndarray]:
        """Run the model and return its raw outputs by name.

        Args:
            model_input: RGB float32 of shape (1, 3, height, width), with values in [0, 255].
        """


# ==========================================================
# Postprocessing
# ==========================================================


class Postprocess:
    """Postprocessing steps of the model outputs."""

    @staticmethod
    def decode_rtmdet(
        model_outputs: dict[str, np.ndarray], info: ModelInfo,
        score_threshold: float, nms_iou: float = 0.65, max_detections: int = 300
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode the outputs of RTMDetSepNormLike, whose points predict the distances to the four sides of their box.

        Args:
            model_outputs: raw outputs by name, with a batch size of 1.
            info: metadata of the onnx file.
            score_threshold: scores of the detections must be above it.
            nms_iou: IoU threshold of the class-wise NMS. Defaults to 0.65.
            max_detections: maximum number of detections. Defaults to 300.

        Returns:
            Boxes as xyxy in pixels of the model input of shape (N, 4), scores and labels of shape (N,), from the highest score.
        """
        width, height = info.input_size
        boxes, logits, labels = [], [], []

        # the threshold before the sigmoid
        logit_threshold = math.log(score_threshold / (1 - score_threshold))

        for i, stride in enumerate(info.strides):
            cls, reg = model_outputs[f"cls_{i}"][0], model_outputs[f"reg_{i}"][0]

            # decode only the points above the threshold
            level_labels, rows, columns = np.nonzero(cls > logit_threshold)
            points = np.stack([columns, rows], axis=1) * stride
            distances = reg[:, rows, columns].T

            boxes.append(np.concatenate([points - distances[:, :2], points + distances[:, 2:]], axis=1))
            logits.append(cls[level_labels, rows, columns])
            labels.append(level_labels)

        boxes = np.clip(np.concatenate(boxes), 0, [width, height, width, height])
        scores = 1 / (1 + np.exp(-np.concatenate(logits)))
        labels = np.concatenate(labels)

        # boxes without area are not objects
        valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        boxes, scores, labels = boxes[valid], scores[valid], labels[valid]

        keep = Postprocess.nms(boxes, scores, labels, nms_iou)[:max_detections]
        return boxes[keep], scores[keep], labels[keep]

    @staticmethod
    def decode_dfine(
        model_outputs: dict[str, np.ndarray], info: ModelInfo,
        score_threshold: float, max_detections: int = 300
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode the outputs of DFINEDecoderLike, whose queries predict one box each, without NMS.

        Args:
            model_outputs: raw outputs by name, with a batch size of 1.
            info: metadata of the onnx file.
            score_threshold: scores of the detections must be above it.
            max_detections: maximum number of detections. Defaults to 300.

        Returns:
            Boxes as xyxy in pixels of the model input of shape (N, 4), scores and labels of shape (N,), from the highest score.
        """
        width, height = info.input_size
        scores = 1 / (1 + np.exp(-model_outputs["logits"][0]))
        queries, labels = np.nonzero(scores > score_threshold)
        scores = scores[queries, labels]

        # highest scores
        order = np.argsort(-scores, kind="stable")[:max_detections]
        queries, labels, scores = queries[order], labels[order], scores[order]

        # normalized cxcywh to xyxy in pixels
        centers, sizes = model_outputs["boxes"][0, queries, :2], model_outputs["boxes"][0, queries, 2:]
        boxes = np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1) * [width, height, width, height]
        return boxes, scores, labels

    @staticmethod
    def decode_mytiny(
        model_outputs: dict[str, np.ndarray], info: ModelInfo,
        score_threshold: float, nms_iou: float = 0.65, max_detections: int = 300
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode the outputs of MyTinyHead, whose cells predict the objectness, the box and the classes of one object each.

        Args:
            model_outputs: raw outputs by name, with a batch size of 1.
            info: metadata of the onnx file.
            score_threshold: scores of the detections must be above it.
            nms_iou: IoU threshold of the class-wise NMS. Defaults to 0.65.
            max_detections: maximum number of detections. Defaults to 300.

        Returns:
            Boxes as xyxy in pixels of the model input of shape (N, 4), scores and labels of shape (N,), from the highest score.
        """
        width, height = info.input_size
        obj, raw, cls = model_outputs["obj"][0, 0], model_outputs["boxes"][0], model_outputs["cls"][0]

        # objectness times the probability of the best class
        exponentials = np.exp(cls - cls.max(axis=0))
        probabilities = exponentials / exponentials.sum(axis=0)
        cell_scores = probabilities.max(axis=0) / (1 + np.exp(-obj))

        # decode only the cells above the threshold
        rows, columns = np.nonzero(cell_scores > score_threshold)
        scores = cell_scores[rows, columns]
        labels = probabilities.argmax(axis=0)[rows, columns]

        # offset of the center in the cell and normalized size to xyxy in pixels
        picked = 1 / (1 + np.exp(-raw[:, rows, columns].T))
        cells = np.stack([columns, rows], axis=1)
        centers = (cells + picked[:, :2]) / obj.shape[::-1]
        sizes = picked[:, 2:]
        boxes = np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1) * [width, height, width, height]

        keep = Postprocess.nms(boxes, scores, labels, nms_iou)[:max_detections]
        return boxes[keep], scores[keep], labels[keep]

    @staticmethod
    def nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_threshold: float) -> list[int]:
        """Keep the highest score among the overlapping boxes of a class.

        Args:
            boxes: xyxy boxes of shape (N, 4).
            scores: scores of shape (N,).
            labels: labels of shape (N,).
            iou_threshold: boxes overlap when their IoU is above it.

        Returns:
            Indices of the kept boxes, from the highest score.
        """
        areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
        order = np.argsort(-scores, kind="stable")
        keep = []

        while len(order) > 0:
            best, rest = order[0], order[1:]
            keep.append(best)

            # iou of the best box with the rest
            top_left = np.maximum(boxes[best, :2], boxes[rest, :2])
            bottom_right = np.minimum(boxes[best, 2:], boxes[rest, 2:])
            intersections = np.clip(bottom_right - top_left, 0, None).prod(axis=1)
            ious = intersections / (areas[best] + areas[rest] - intersections)

            # drop the overlapping boxes of the same class
            order = rest[(ious <= iou_threshold) | (labels[rest] != labels[best])]

        return keep

    @staticmethod
    def restore_boxes(boxes: np.ndarray, scale: np.ndarray, offset: np.ndarray, original_size: tuple[int, int]) -> np.ndarray:
        """Move the boxes from the model input back to the original image.

        Args:
            boxes: xyxy boxes of shape (N, 4), in pixels of the model input.
            scale: scale of the letterbox.
            offset: offset of the letterbox.
            original_size: (width, height) of the original image, where the boxes are cut.
        """
        width, height = original_size
        return np.clip((boxes - offset) / scale, 0, [width, height, width, height])


# decoding of each head name in the metadata
DECODERS = {
    "RTMDetSepNormLike": Postprocess.decode_rtmdet,
    "DFINEDecoderLike": Postprocess.decode_dfine,
    "MyTinyHead": Postprocess.decode_mytiny
}


# ==========================================================
# Detection
# ==========================================================


@dataclass
class Detection:
    """Detected object, with its box as (x1, y1, x2, y2) in pixels of the original image."""

    box: np.ndarray
    score: float
    label: int
    

class Detector:
    """Detect objects with an onnx file exported by MyDets, on any backend."""

    def __init__(self, onnx_path: Path, backend: Backend, score_threshold: float = 0.3, dynamic_size: tuple[int, int] = (512, 512)) -> None:
        """Initialize the detector, and convert and load the model on the backend.

        Args:
            onnx_path: onnx file exported by MyDets.
            backend: backend that runs the model.
            score_threshold: scores of the detections must be above it, between 0 and 1 exclusive. Defaults to 0.3.
            dynamic_size: (width, height) of the input when it is dynamic in the onnx file, multiples of the strides. Defaults to (512, 512).
        """
        self.info = ModelInfo.read(onnx_path, dynamic_size)
        self.decode = DECODERS[self.info.head]
        self.score_threshold = score_threshold

        self.backend = backend
        self.backend.build(onnx_path)
        self.backend.load()

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Detect the objects of a BGR image, from the highest score."""
        height, width = image.shape[:2]
        model_input, scale, offset = self.preprocess(image)
        model_outputs = self.backend.run(model_input)
        return self.postprocess(model_outputs, scale, offset, original_size=(width, height))

    def preprocess(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert a BGR image to the model input.

        Args:
            image: BGR image.

        Returns:
            Model input, and the scale and the offset of the letterbox.
        """
        padded, scale, offset = Preprocess.letterbox(image, self.info.input_size)
        return Preprocess.to_nchw(padded), scale, offset

    def postprocess(self, model_outputs: dict[str, np.ndarray], scale: np.ndarray, offset: np.ndarray, original_size: tuple[int, int]) -> list[Detection]:
        """Convert the model outputs to detections on the original image.

        Args:
            model_outputs: raw outputs by name.
            scale: scale of the letterbox.
            offset: offset of the letterbox.
            original_size: (width, height) of the original image.
        """
        boxes, scores, labels = self.decode(model_outputs, self.info, self.score_threshold)
        boxes = Postprocess.restore_boxes(boxes, scale, offset, original_size)
        detections = []
        for box, score, label in zip(boxes, scores, labels):
            if box[2] > box[0] and box[3] > box[1]:
                detections.append(Detection(box, score, label))

        return detections

    def measure(self, image: np.ndarray, warmup_runs: int = 5, timed_runs: int = 50) -> tuple[float, float, float]:
        """Measure the median time of each step of the detection.

        Args:
            image: BGR image.
            warmup_runs: runs before the measurement. Defaults to 5.
            timed_runs: measured runs. Defaults to 50.

        Returns:
            Milliseconds of the preprocessing, the inference and the postprocessing.
        """
        height, width = image.shape[:2]
        times = []

        for _ in range(warmup_runs + timed_runs):
            start = time.perf_counter()
            model_input, scale, offset = self.preprocess(image)
            preprocessed = time.perf_counter()
            model_outputs = self.backend.run(model_input)
            inferred = time.perf_counter()
            self.postprocess(model_outputs, scale, offset, original_size=(width, height))
            postprocessed = time.perf_counter()
            times.append([preprocessed - start, inferred - preprocessed, postprocessed - inferred])

        preprocess, inference, postprocess = np.median(times[warmup_runs:], axis=0) * 1000
        return preprocess, inference, postprocess


# ==========================================================
# Image input and output
# ==========================================================


class ImageFile:
    """Image file read and saved as a BGR array, also at non-ascii paths on windows."""

    def __init__(self, path: Path) -> None:
        """Initialize the image file.

        Args:
            path: image file to read, or to save to.
        """
        self.path = path

    def read(self) -> np.ndarray:
        """Read the image as BGR."""
        image = cv2.imdecode(np.fromfile(self.path, np.uint8), cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError(f"cannot read image {self.path}")

        return image

    def save(self, image: np.ndarray) -> None:
        """Save a BGR image in the format of the file suffix."""
        cv2.imencode(self.path.suffix, image)[1].tofile(self.path)


class Drawer:
    """Draw detections on images."""

    def __init__(self, names: list[str]) -> None:
        """Initialize the drawer.

        Args:
            names: class names.
        """
        self.names = names

    def draw(self, image: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Draw the boxes with their class and score on a copy of a BGR image."""
        drawn = image.copy()

        # line and text sizes follow the image size
        thickness = max(round(max(image.shape[:2]) / 300), 1)
        font, font_scale = cv2.FONT_HERSHEY_SIMPLEX, 0.4 * thickness

        for detection in detections:
            x1, y1, x2, y2 = [round(value) for value in detection.box]
            hsv = np.uint8([[[detection.label * 180 // len(self.names), 200, 255]]])
            color = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].tolist()
            text = f"{self.names[detection.label]} {detection.score:.2f}"
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            top = max(y1 - text_height - baseline, 0)

            cv2.rectangle(drawn, (x1, y1), (x2, y2), color, thickness)
            cv2.rectangle(drawn, (x1, top), (x1 + text_width, top + text_height + baseline), color, -1)
            cv2.putText(drawn, text, (x1, top + text_height), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

        return drawn
