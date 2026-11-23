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

- Input: 416×416
- Configs: `configs/convnext_tiny_*_voc.yaml` and `configs/convnext_tiny_*_coco.yaml`
- mAP: on the val split, by pycocotools

| Train → Val | Backbone | Neck | Head | Epochs | Best epoch | mAP50-95 | mAP50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VOC 07+12 → 07 test | convnext_tiny | CSPNeXtPAFPN | RTMDet | 100 | 71 | 0.647 | 0.856 |
| VOC 07+12 → 07 test | convnext_tiny | PAN | RetinaNet | 100 | 76 | 0.566 | 0.831 |
| VOC 07+12 → 07 test | convnext_tiny | PAN | TOOD | 100 | 69 | 0.634 | 0.852 |
| VOC 07+12 → 07 test | convnext_tiny | PAN | YOLOX | 100 | 70 | 0.605 | 0.832 |
| COCO 2017 train → val | convnext_tiny | CSPNeXtPAFPN | RTMDet | 24 | 24 | 0.397 | 0.559 |
| COCO 2017 train → val | convnext_tiny | PAN | RetinaNet | 24 | 24 | 0.335 | 0.519 |
| COCO 2017 train → val | convnext_tiny | PAN | TOOD | 24 | 23 | 0.385 | 0.548 |
| COCO 2017 train → val | convnext_tiny | PAN | YOLOX | 24 | 24 | 0.373 | 0.566 |

<img src="assets/runs/voc.jpg" alt="VOC run" width="720">

<img src="assets/runs/coco.jpg" alt="COCO run" width="720">

<sub>Loss and mAP per epoch, and `best_map.pt` on 16 random val images of RTMDet. VOC above, COCO below.</sub>

Still looking for better settings.

## References

Thanks to the authors of the works below.

| Component | Title | Link |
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
