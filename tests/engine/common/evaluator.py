from pathlib import Path
import json
import socket
import tempfile

import torch
from torch import distributed as dist
from torch.multiprocessing import spawn

from engine.common.evaluator import Evaluator
from engine.common.structures import Detections, Targets

IMAGE_SIZE = (320, 240)


def make_targets(boxes: list[list[float]], labels: list[int], ignore_boxes: list[list[float]] | None = None, ignore_labels: list[int] | None = None) -> Targets:
    """Build the ground truth of one image from normalized cxcywh boxes."""
    return Targets(torch.tensor(boxes).reshape(-1, 4), torch.tensor(labels), {"ignore_boxes": torch.tensor(ignore_boxes or []).reshape(-1, 4), "ignore_labels": torch.tensor(ignore_labels or [], dtype=torch.long)})


def make_detections(boxes: list[list[float]], scores: list[float], labels: list[int]) -> Detections:
    """Build the detections of one image from normalized cxcywh boxes."""
    return Detections(torch.tensor(boxes).reshape(-1, 4), torch.tensor(scores), torch.tensor(labels, dtype=torch.long))


def make_image(index: int) -> tuple[Detections, Targets]:
    """Return the detections and the ground truth of an image, where every third object is missed and every other image has a wrong class."""
    gen = torch.Generator().manual_seed(index)
    count = 1 + index % 3
    centers = torch.rand(count, 2, generator=gen) * 0.5 + 0.25
    sizes = torch.rand(count, 2, generator=gen) * 0.2 + 0.1
    boxes = torch.cat([centers, sizes], dim=1)
    labels = torch.arange(count) % 2
    shifted = boxes + torch.tensor([0.02, 0.0, 0.0, 0.0])
    keep = torch.arange(count) % 3 != 2
    wrong = (labels + index % 2) % 2
    scores = torch.rand(count, generator=gen)
    return Detections(shifted[keep], scores[keep], wrong[keep]), Targets(boxes, labels, {"ignore_boxes": torch.zeros(0, 4), "ignore_labels": torch.zeros(0, dtype=torch.long)})


def evaluate_part(rank: int, world_size: int, port: int, out_dir: Path) -> None:
    """Add every world_size-th image, compute in distributed mode and save the result."""
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    evaluator = Evaluator(2)

    for index in range(rank, 10, world_size):
        detections, targets = make_image(index)
        evaluator.update([detections], [targets], IMAGE_SIZE)

    (out_dir / f"rank{rank}.json").write_text(json.dumps(evaluator.compute()))
    dist.destroy_process_group()


def free_port() -> int:
    """Return a free local port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    # the same boxes as the ground truth score 1.0
    box = [0.5, 0.5, 0.25, 0.25]
    evaluator = Evaluator(2)
    evaluator.update([make_detections([box], [0.9], [0]), make_detections([box, [0.2, 0.3, 0.1, 0.1]], [0.8, 0.7], [1, 0])], [make_targets([box], [0]), make_targets([box, [0.2, 0.3, 0.1, 0.1]], [1, 0])], IMAGE_SIZE)
    perfect = evaluator.compute()
    print("detections equal to the ground truth:", perfect)
    assert perfect == {"map50": 1.0, "map50_95": 1.0}

    # a box shifted by 16% of its width has IoU 0.72, which passes the thresholds 0.50 to 0.70 only
    width = 0.25
    shift = width * (1 - 0.72) / (1 + 0.72)
    evaluator = Evaluator(1)
    evaluator.update([make_detections([[0.5 + shift, 0.5, width, 0.25]], [0.9], [0])], [make_targets([[0.5, 0.5, width, 0.25]], [0])], IMAGE_SIZE)
    shifted = evaluator.compute()
    print("detections with IoU 0.72:", shifted)
    assert shifted["map50"] == 1.0 and abs(shifted["map50_95"] - 0.5) < 1e-6

    # without detections the mAP is zero
    evaluator = Evaluator(2)
    evaluator.update([make_detections([], [], [])], [make_targets([box], [0])], IMAGE_SIZE)
    empty = evaluator.compute()
    print("no detections:", empty)
    assert empty == {"map50": 0.0, "map50_95": 0.0}

    # a detection on an ignored region is not a false positive, even when it scores higher than the true one
    ignore = [0.8, 0.8, 0.2, 0.2]
    evaluator = Evaluator(1)
    evaluator.update([make_detections([ignore, box], [0.95, 0.9], [0, 0])], [make_targets([box], [0], [ignore], [0])], IMAGE_SIZE)
    ignored = evaluator.compute()
    print("detection on an ignored region ranked first:", ignored)
    assert ignored == {"map50": 1.0, "map50_95": 1.0}

    # the same detection on a region that is not ignored is a false positive
    evaluator = Evaluator(1)
    evaluator.update([make_detections([ignore, box], [0.95, 0.9], [0, 0])], [make_targets([box], [0])], IMAGE_SIZE)
    not_ignored = evaluator.compute()
    print("same detection without the ignored region:", not_ignored)
    assert not_ignored["map50"] < 1.0

    # batches added one by one give the same result as a single update
    detections, targets = zip(*[make_image(i) for i in range(10)])
    once, split = Evaluator(2), Evaluator(2)
    once.update(list(detections), list(targets), IMAGE_SIZE)

    for d, t in zip(detections, targets):
        split.update([d], [t], IMAGE_SIZE)

    print("10 images, one update:", once.compute(), "ten updates:", split.compute())
    assert once.compute() == split.compute()

    # the batches of two processes are gathered into the same result as one process
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        spawn(evaluate_part, args=(2, free_port(), out_dir), nprocs=2)
        results = [json.loads((out_dir / f"rank{rank}.json").read_text()) for rank in range(2)]

    print("2 processes:", results, "1 process:", once.compute())
    assert results[0] == results[1] == once.compute()


if __name__ == "__main__":
    main()
