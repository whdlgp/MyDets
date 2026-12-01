from pathlib import Path
import tempfile

import torch
from torch import nn

from engine.common.evaluator import Evaluator
from engine.common.loader import Loader
from engine.common.transforms import Compose
from engine.models.backbone.basic import BasicBackbone
from engine.models.base import Detector
from engine.models.builder import Builder
from engine.training.optimizer import Optimizer
from tests.engine.fake_dataset import make_dataset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CONFIG = {
    "backbone": {"type": "BasicBackbone"},
    "neck": {"type": "BasicNeck"},
    "head": {"type": "BasicHead"}
}
EPOCHS = 40


def evaluate(detector: Detector, loader: Loader) -> dict[str, float]:
    """Compute the mAP of a detector over a loader."""
    detector.eval()
    evaluator = Evaluator(3)

    with torch.no_grad():
        for images, targets in loader:
            evaluator.update(detector.head.decode(detector(images)), targets, (320, 320))

    return evaluator.compute()


def main():
    # a frozen backbone stays in eval mode with no gradients, even when the model trains, and unfreezing restores both
    backbone = BasicBackbone()
    backbone.freeze()
    backbone.train()
    batch_norm = next(m for m in backbone.modules() if isinstance(m, nn.BatchNorm2d))
    before = batch_norm.running_mean.clone()
    backbone(torch.randn(4, 3, 64, 64) + 3)
    print(f"frozen: training {backbone.training}, trainable parameters {sum(p.requires_grad for p in backbone.parameters())}, running mean changed {not torch.equal(before, batch_norm.running_mean)}")
    assert not backbone.training and not any(p.requires_grad for p in backbone.parameters()) and torch.equal(before, batch_norm.running_mean)
    backbone.freeze(False)
    backbone.train()
    backbone(torch.randn(4, 3, 64, 64) + 3)
    print(f"unfrozen: training {backbone.training}, trainable parameters {sum(p.requires_grad for p in backbone.parameters())}, running mean changed {not torch.equal(before, batch_norm.running_mean)}")
    assert backbone.training and all(p.requires_grad for p in backbone.parameters()) and not torch.equal(before, batch_norm.running_mean)

    # the detector connects the parts, so its output is the head output of the neck output of the backbone
    torch.manual_seed(0)
    detector = Builder().build(CONFIG, 3).eval()
    images = torch.randn(2, 3, 64, 96)
    outputs = detector(images)
    expected = detector.head(detector.neck(detector.backbone(images)))
    print("detector outputs", {name: tuple(value.shape) for name, value in outputs.items()})
    assert all(torch.equal(outputs[name], expected[name]) for name in outputs)

    # the detector learns: the loss falls and the mAP on the val split rises
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "fake"
        make_dataset(root)
        plain = Compose.build([], (320, 320), MEAN, STD)
        train = Loader(root / "train", plain, 10, True, 0, False)
        val = Loader(root / "val", plain, 10, False, 0, False)
        detector = Builder().build(CONFIG, 3)
        optimizer = Optimizer(detector, 0.003, 0.0)
        start = evaluate(detector, val)
        print(f"\nbefore training: mAP {start}")
        losses = []

        for epoch in range(EPOCHS):
            detector.train()
            total = 0.0

            for images, targets in train:
                loss = detector.head.loss(detector(images), targets, {"epoch": epoch})
                optimizer.zero_grad()
                loss["loss"].backward()
                optimizer.step()
                total += loss["loss"].item()

            losses.append(total / len(train))

            if (epoch + 1) % 10 == 0:
                print(f"epoch {epoch + 1}: loss {losses[-1]:.3f}, val mAP {evaluate(detector, val)}")

        end = evaluate(detector, val)

    print(f"\nloss {losses[0]:.3f} -> {losses[-1]:.3f}, val map50 {start['map50']:.3f} -> {end['map50']:.3f}")
    assert losses[-1] < losses[0] * 0.5 and end["map50"] > 0.3 and end["map50"] > start["map50"]


if __name__ == "__main__":
    main()
