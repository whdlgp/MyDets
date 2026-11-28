from dataclasses import dataclass


@dataclass
class EpochRecord:
    """Losses, mAP and time of one epoch.

    Attributes:
        epoch: 1-based epoch.
        time: seconds the epoch took.
        train_loss: mean total loss of the train images.
        val_loss: mean total loss of the val images.
        map50: mAP at IoU 0.5.
        map50_95: mAP averaged over IoU 0.5 to 0.95.
        train_parts: mean of each part of the train loss, such as {"box": 0.3}.
        val_parts: mean of each part of the val loss, in the same form as train_parts.
    """

    epoch: int
    time: float
    train_loss: float
    val_loss: float
    map50: float
    map50_95: float
    train_parts: dict[str, float]
    val_parts: dict[str, float]

