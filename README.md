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
  - I don't agree with using the YOLO name for models the original YOLO authors did not make
  - Their license is AGPL-3.0, with a paid license for commercial use
- I don't like heavy frameworks
  - Too many layers to follow
  - Their own package tools to install

## Goals

- No copyleft code
- Swappable backbone, neck and head
- Low patent and license risk first
  - A structure is replaced by a reasonable alternative when the original is risky
  - The change is noted at the top of the file
- I respect the original authors
  - Every structure comes from their work, which is credited in `README.md` and `THIRD_PARTY_NOTICES.txt`

## Components

| Part | Implementations |
| --- | --- |
| Backbone | None yet |
| Neck | None yet |
| Head | None yet |

- Backbone, Neck and Head are interfaces in `models/base.py`
- An implementation is added after its patents and licenses are checked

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
uv run mydets.py train voc configs/my_model_voc.yaml
```

## Patents and licenses

- Apache-2.0 covers the code of this project, not the patents of third parties
- Known patents are avoided by design
  - bfloat16 training without loss scaling
  - min-max INT8 calibration only
- Datasets and pretrained weights have their own terms, check them before commercial use

## References

Thanks to the authors of the works below.

| Component | Title | Link |
| --- | --- | --- |
| Mosaic augmentation | YOLOv4: Optimal Speed and Accuracy of Object Detection | https://arxiv.org/abs/2004.10934 |
| AdamW | Decoupled Weight Decay Regularization | https://arxiv.org/abs/1711.05101 |
| Cosine annealing | SGDR: Stochastic Gradient Descent with Warm Restarts | https://arxiv.org/abs/1608.03983 |

## License

- Apache-2.0
- Dependencies and their licenses: `THIRD_PARTY_NOTICES.txt`
