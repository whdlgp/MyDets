<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo-light.svg" alt="MyDets" width="320">
</picture>

# MyDets

My object detection framework aiming to be copyleft-free

## Why

- I needed a detection framework I can build my own way, without license worries
- Popular detection codebases are often copyleft (GPL, AGPL)
- I don't like projects like Ultralytics
  - They use the YOLO name as their own, with no real respect for its authors
  - AGPL for everyone, a paid license for commercial use
- I don't like heavy frameworks
  - Too many layers to follow
  - Their own package tools to install

## Goals

- No copyleft code
- Swappable backbone, neck and head
- Faithful to the original structures

## Components

| Part | Implementations |
| --- | --- |
| Backbone | timm models |
| Neck | PAN, BiFPN, CSPNeXtPAFPN, HybridEncoder |
| Head | YOLOX, TOOD, RTMDet, RetinaNet |

- I respect the original authors as much as I can
- Each part follows its original implementation as closely as possible
- Checked against the official code
- Small differences may remain

## Setup

Install [uv](https://docs.astral.sh/uv/)

```
pip install uv
```

If pip does not work, use the official installer

```
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Install the dependencies

```
uv sync
```

Supported devices

| Device | Status |
| --- | --- |
| NVIDIA GPU (Windows, Linux) | Supported, tested |
| CPU (Windows, Linux) | Supported, slow for training |
| AMD GPU (Linux) | Not blocked by the code, not tested yet |

- Uses the first GPU when available, the CPU otherwise
- `--device` picks one, such as `cuda:1` or `cpu`

## Usage

Use Web UI or Command line.  
- Both share `configs/`, `data/` and `runs/`.
- they see the same trainings.

Web UI: [docs/webui.md](docs/webui.md)
```
uv run webui/app.py
```

Command line: [docs/cli.md](docs/cli.md)
```
uv run mydets.py train voc configs/convnext_tiny_pan_yolox_voc.yaml
```

## Example runs

- Model: ConvNeXt-T, PAN and YOLOX, input 416×416
- Configs: `convnext_tiny_pan_yolox_voc` and `convnext_tiny_pan_yolox_coco`
- mAP: on the val split, by pycocotools

| Train → val | Epochs | Best epoch | mAP50-95 | mAP50 | Time |
| --- | --- | --- | --- | --- | --- |
| VOC 07+12 → 07 test | 100 | 67 | 0.594 | 0.829 | 9.4 h |
| COCO 2017 train → val | 24 | 24 | 0.364 | 0.551 | 13.8 h |

<img src="assets/runs/voc.png" alt="VOC run" width="720">

<img src="assets/runs/coco.png" alt="COCO run" width="720">

<sub>Loss and mAP per epoch, and `best_map.pt` on 16 random val images. VOC above, COCO below.</sub>

Still looking for better settings.

## References

Thanks to the authors of the works below.

| Algorithm | Title | Link |
| --- | --- | --- |
| RetinaNet | Focal Loss for Dense Object Detection | https://arxiv.org/abs/1708.02002 |
| YOLOX | YOLOX: Exceeding YOLO Series in 2021 | https://arxiv.org/abs/2107.08430 |
| TOOD | TOOD: Task-aligned One-stage Object Detection | https://arxiv.org/abs/2108.07755 |
| RTMDet, CSPNeXtPAFPN | RTMDet: An Empirical Study of Designing Real-Time Object Detectors | https://arxiv.org/abs/2212.07784 |
| PAN | Path Aggregation Network for Instance Segmentation | https://arxiv.org/abs/1803.01534 |
| BiFPN | EfficientDet: Scalable and Efficient Object Detection | https://arxiv.org/abs/1911.09070 |
| HybridEncoder | DETRs Beat YOLOs on Real-time Object Detection | https://arxiv.org/abs/2304.08069 |
| ConvNeXt | A ConvNet for the 2020s | https://arxiv.org/abs/2201.03545 |

## License

- Apache-2.0
- Third party code: `THIRD_PARTY_NOTICES.txt`
