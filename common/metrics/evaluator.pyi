from common.core.structures import Detections, Targets


class Evaluator:
    """Mean average precision of detections over a dataset, computed by faster-coco-eval."""

    num_classes: int

    def __init__(self, num_classes: int) -> None:
        """Initialize the evaluator.

        Args:
            num_classes: number of object classes.
        """
        ...

    def update(self, detections: list[Detections], targets: list[Targets], image_size: tuple[int, int]) -> None:
        """Add the detections and the ground truth of one batch.

        Args:
            detections: detections of each image.
            targets: ground truth of each image, with the ignored boxes in extras.
            image_size: (width, height) of the input images.
        """
        ...

    def compute(self) -> dict[str, float]:
        """Compute the mAP over all added batches.

        In distributed evaluation, the batches of every process are gathered first.

        Returns:
            mAP at IoU 0.5 under "map50", and averaged over IoU 0.5 to 0.95 under "map50_95".
        """
        ...
