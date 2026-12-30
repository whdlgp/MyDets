import torch

from engine.common.structures import Targets
from engine.models.head.mytinyhead import MyTinyHead


def make_perfect(targets: list[Targets], num_classes: int, size: int) -> dict[str, torch.Tensor]:
    """Make the raw outputs that predict the targets, which must be in different cells."""
    outputs = {
        "obj": torch.full((len(targets), 1, size, size), -12.0),
        "boxes": torch.zeros(len(targets), 4, size, size),
        "cls": torch.zeros(len(targets), num_classes, size, size)
    }

    for i, target in enumerate(targets):
        for (cx, cy, w, h), label in zip(target.boxes.tolist(), target.labels.tolist()):
            column, row = int(cx * size), int(cy * size)
            outputs["obj"][i, 0, row, column] = 12.0
            outputs["boxes"][i, :, row, column] = torch.tensor([cx * size - column, cy * size - row, w, h]).logit()
            outputs["cls"][i, label, row, column] = 20.0

    return outputs


def check_head() -> None:
    """Check the outputs, the loss and the decoding of the head."""
    head = MyTinyHead([256], [64], 3)
    outputs = head([torch.randn(2, 256, 7, 5)])
    print("outputs", {name: tuple(value.shape) for name, value in outputs.items()})
    assert [tuple(v.shape) for v in outputs.values()] == [(2, 1, 7, 5), (2, 4, 7, 5), (2, 3, 7, 5)]

    # outputs that predict the targets have almost no loss, and are decoded to the targets
    targets = [
        Targets(torch.tensor([[0.2, 0.3, 0.25, 0.4], [0.7, 0.6, 0.5, 0.3]]), torch.tensor([0, 2])),
        Targets(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long))
    ]
    perfect = make_perfect(targets, 3, 7)
    losses = head.loss(perfect, targets, {})
    detections = head.decode(perfect)
    print("losses", {name: round(value.item(), 6) for name, value in losses.items()})
    print("detections", detections[0].boxes.tolist(), detections[0].labels.tolist())
    order = detections[0].labels.argsort()
    assert losses["loss"] < 1e-4 and len(detections[1].labels) == 0
    assert torch.allclose(detections[0].boxes[order], targets[0].boxes, atol=1e-5) and detections[0].labels[order].tolist() == [0, 2]

    # the last of the objects in a cell is the only one
    shared = [Targets(torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.51, 0.51, 0.6, 0.6]]), torch.tensor([1, 2]))]
    single = [Targets(shared[0].boxes[1:], shared[0].labels[1:])]
    raw = {name: torch.randn(1, channels, 7, 7) for name, channels in [("obj", 1), ("boxes", 4), ("cls", 3)]}
    assert head.loss(raw, shared, {}) == head.loss(raw, single, {})

    # a batch without objects has a loss with a gradient
    losses = head.loss(head([torch.randn(1, 256, 7, 7)]), targets[1:], {})
    losses["loss"].backward()
    print("without objects", {name: round(value.item(), 6) for name, value in losses.items()})
    assert losses["box"] == 0 and losses["cls"] == 0 and head.pred.weight.grad is not None

    # several feature maps are not accepted
    try:
        MyTinyHead([256, 256], [32, 64], 3)
    except ValueError as error:
        print("several feature maps:", error)
    else:
        raise AssertionError("several feature maps were accepted")


def main():
    """Check the MyTinyHead head.

    Usage: uv run python -m tests.engine.models.head.mytinyhead
    """
    check_head()


if __name__ == "__main__":
    main()
