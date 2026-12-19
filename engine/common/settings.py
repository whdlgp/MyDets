from dataclasses import dataclass, field


@dataclass
class CommonSettings:
    """Settings of the common section, read by training, prediction and the report.

    Attributes:
        image_size: (width, height) of the model input, multiples of the model strides.
        mean: mean of each RGB channel, for pixel values in [0, 1].
        std: standard deviation of each RGB channel, for pixel values in [0, 1].
    """

    image_size: list[int] = field(default_factory=lambda: [416, 416])
    mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


@dataclass
class TrainSettings:
    """Settings of the train section.

    Attributes:
        dataset_dir: darknet-format dataset with names.txt and the train and val splits.
        transforms: train stages contiguous from epoch 0 to epochs, each as {"epochs": [first, end], "transforms": transforms in order}, with each transform as {"type": class name, "args": constructor arguments}.
        val_transforms: val transforms in order, in the same form as the transforms of a stage.
        init_weights: weights file to start from, such as runs/<name>/best_map.pt, empty to start from scratch.
        batch_size: number of images per batch.
        num_workers: number of data loader processes.
        epochs: number of epochs.
        warmup_epochs: epochs of linear learning rate warmup.
        flat_epochs: epochs at the peak learning rate after the warmup.
        min_lr_epochs: last epochs at the minimum learning rate.
        min_lr_ratio: minimum learning rate as a ratio of the peak, reached by the cosine decay.
        freeze_epochs: first epochs with the backbone frozen.
        lr: peak learning rate of AdamW.
        weight_decay: weight decay of AdamW, not applied to norms and biases.
        backbone_lr_ratio: learning rate of backbone as a ratio of lr.
        clip_grad_norm: maximum norm of the gradients, no clipping when 0.
        ema: evaluate and save the EMA weights.
        ema_decay: maximum decay of the EMA.
        ema_warmup_steps: updates over which the EMA decay grows.
        amp: bfloat16 mixed precision, off when the gpu has no bfloat16.
        seed: random seed.
    """

    dataset_dir: str
    transforms: list[dict]
    val_transforms: list[dict]
    init_weights: str = ""
    batch_size: int = 16
    num_workers: int = 8
    epochs: int = 100
    warmup_epochs: int = 3
    flat_epochs: int = 0
    min_lr_epochs: int = 0
    min_lr_ratio: float = 0.0
    freeze_epochs: int = 0
    lr: float = 0.001
    weight_decay: float = 0.05
    backbone_lr_ratio: float = 1.0
    clip_grad_norm: float = 0.0
    ema: bool = True
    ema_decay: float = 0.9998
    ema_warmup_steps: int = 2000
    amp: bool = True
    seed: int = 0


@dataclass
class PredictSettings:
    """Settings of the predict section.

    Attributes:
        transforms: prediction transforms in order, in the same form as the val transforms.
        score_threshold: minimum score of the drawn boxes.
    """

    transforms: list[dict]
    score_threshold: float = 0.3
