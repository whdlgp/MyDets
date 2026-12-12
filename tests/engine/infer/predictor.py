from contextlib import redirect_stdout
from pathlib import Path
import io
import tempfile

import numpy as np
import torch

from engine.common.checkpoint import Checkpoint
from engine.common.dataset import DetectionDataset
from engine.common.device import Device
from engine.common.evaluator import Evaluator
from engine.common.output import OutputDirectory
from engine.common.transforms import Compose
from engine.infer.predictor import Predictor
from engine.models.builder import Builder
from tests.engine.fake_dataset import make_dataset
from tests.engine.training.trainer import CONFIG, MEAN, STD, build

EPOCHS = 40


def main():
    """Train a detector on the fake dataset, then detect its val images with a predictor on the cpu and the default device.

    Usage: uv run python -m tests.engine.infer.predictor
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "fake"
        make_dataset(root)

        # a trained detector, saved as the best weights of a training
        directory = Path(tmp) / "run"
        trainer, _ = build(root, directory, EPOCHS, Device("cpu"))
        print(f"training a detector for {EPOCHS} epochs on the cpu to predict with, without showing its output, please wait...")

        with redirect_stdout(io.StringIO()):
            trainer.fit()

        paths = OutputDirectory(directory)
        weights = Checkpoint(paths.best_map).load()
        print(f"trained {EPOCHS} epochs, best weights in {paths.best_map.name}\n")

        dataset = DetectionDataset(root / "val")
        transform = Compose.build([], (320, 320), MEAN, STD)

        for device in dict.fromkeys([torch.device("cpu"), Device().torch_device]):
            # a new detector with the weights loaded, in train mode so that the predictor has to change it
            model = Builder().build(CONFIG["model"], 3).to(device)
            model.load_state_dict(weights)
            model.train()
            predictor = Predictor(model, transform, device)
            print(f"device {device}: model in eval mode {not model.training}")
            assert not model.training

            # the result is the decoded output of the model for the transformed image, cut at the image border
            image = dataset[0][0]
            detections = predictor.predict(image)
            empty = np.zeros((0, 5), np.float32)
            images, _ = transform([(image, empty, empty)])

            with torch.no_grad():
                expected = model.head.decode(model(images.to(device)))[0]

            best = detections.scores.argmax()
            print(f"image 0 {image.shape}: {len(detections.scores)} detections, best score {detections.scores[best]:.3f} class {detections.labels[best]} box {[round(v, 3) for v in detections.boxes[best].tolist()]}")
            assert torch.allclose(detections.convert("xyxy"), expected.convert("xyxy").clamp(0, 1), atol=1e-6) and torch.equal(detections.scores, expected.scores) and torch.equal(detections.labels, expected.labels)

            # the boxes are normalized to the image
            assert (detections.boxes[:, :2] >= 0).all() and (detections.boxes[:, :2] <= 1).all()

            # the detections of every val image against its ground truth
            evaluator = Evaluator(3)

            for sample in (dataset[i] for i in range(len(dataset))):
                _, targets = transform([sample])
                evaluator.update([predictor.predict(sample[0])], targets, (320, 320))

            result = evaluator.compute()
            print(f"mAP of {len(dataset)} val images: {result}")
            assert result["map50"] > 0.3

            # a wide image letterboxed into the square input, whose boxes come back to the image without the padding
            letterbox = Compose.build([{"type": "Letterbox"}], (320, 320), MEAN, STD)
            wide = np.concatenate([image, image], axis=1)
            detections = Predictor(model, letterbox, device).predict(wide)
            images, _ = letterbox([(wide, empty, empty)])

            with torch.no_grad():
                raw = model.head.decode(model(images.to(device)))[0].convert("xyxy")

            # the 640x320 image becomes 320x160 with 80 rows of padding above and below
            expected = ((raw - raw.new_tensor([0, 0.25, 0, 0.25])) / raw.new_tensor([1, 0.5, 1, 0.5])).clamp(0, 1)
            expected = expected[(expected[:, 2] > expected[:, 0]) & (expected[:, 3] > expected[:, 1])]
            print(f"wide image {wide.shape}: {len(detections.scores)} detections mapped back to the image")
            assert torch.allclose(detections.convert("xyxy"), expected, atol=1e-5)
            print()

    print("ok")


if __name__ == "__main__":
    main()
