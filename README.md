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

Two ways to use it: the web UI or the command line.
Both share `configs/`, `data/` and `runs/`, so a training started in one shows up in the other.

### Web UI

#### Local use

```
uv run webui\app.py
```

Opens [http://localhost:8080](http://localhost:8080) in the browser. No authentication required.

#### Remote access

```
uv run webui\app_secure.py
```

- Token-based authentication
- Requires an HTTPS proxy provided by the hosting platform

#### Features

<img src="assets/webui/showcase.png" alt="MyDets web UI" width="720">

| Page | What it does |
| --- | --- |
| Trainings | Start, stop and resume on a chosen device; loss, mAP and console; best weights and report; predictions; ONNX export and quantization |
| Configs | Copy a config into `configs/user/`, edit it as a form or text, start its training |
| Datasets | Structure, classes and labels drawn on random images; download VOC and COCO |
| Schedules | Queue of trainings: run configs in order on chosen devices |

- Trainings and downloads keep going when the web UI is closed
- One training per device
- A training in a schedule cannot be stopped alone; pause the schedule
- A config is locked once its training starts; copy it to train with other settings
- English and Korean, light and dark themes

### Command line

#### Quick start

```
uv run mydets.py train voc <config>
uv run mydets.py train coco <config>
```

| Command | Dataset | Config |
| --- | --- | --- |
| `train voc` | PASCAL VOC 07+12 | `configs/*_voc.yaml` |
| `train coco` | COCO 2017 | `configs/*_coco.yaml` |

- Downloads and converts the dataset on the first run
- Trains, draws predictions on 16 random val images and writes a report
- Runs in the foreground
- Prints the result of every epoch in the terminal

Example

```
uv run mydets.py train voc configs\convnext_tiny_pan_yolox_voc.yaml
```

#### Train with your own data

##### 1. Prepare the dataset

```
my_dataset
├─ names.txt         one class name per line
├─ train
│  ├─ images         jpg, jpeg, png or bmp
│  └─ labels         one txt per image, same file name
└─ val
   ├─ images
   ├─ labels
   └─ ignores        optional, boxes ignored in evaluation
```

Label file, one box per line

```
class cx cy w h
```

- `class`: line index in `names.txt`, from 0
- `cx cy w h`: box center and size, normalized to 0~1 by the image width and height
- No objects: an empty file, or no file

```
0 0.512 0.430 0.210 0.380
2 0.150 0.700 0.120 0.300
```

##### 2. Make a config

- Copy a config in `configs/`
- Change `train.dataset_dir` to your dataset

```yaml
train:
  dataset_dir: data/my_dataset
  epochs: 100
  batch_size: 16
```

| Section | Content |
| --- | --- |
| `common` | input size and normalization |
| `model` | backbone, neck and head with their arguments |
| `train` | dataset, schedule, augmentation |
| `predict` | score threshold and transforms for inference |

##### 3. Train

```
uv run mydets.py train configs\my_model.yaml
uv run mydets.py train configs\my_model.yaml --device cuda:1
uv run mydets.py train configs\my_model.yaml --debug
```

- Starts in the background and returns at once
- Keeps going when the terminal is closed
- Saves in `runs/<config name>/`
- Running again resumes from `last.pt`, also on another device
- `--debug` shows where a NaN first occurs, but is much slower

Check on it

```
uv run mydets.py runs status my_model
uv run mydets.py runs log my_model
```

- `status`: state, epoch, best mAP50-95, elapsed time
- `log`: the console, live; Ctrl+C closes only the viewer
- More in [Monitor and manage trainings](#monitor-and-manage-trainings)

##### 4. Predict

```
uv run mydets.py predict runs\my_model <image or folder>
uv run mydets.py predict runs\my_model <folder> --weights best_map.pt --num-images 9 --seed 1
```

| Input | Output |
| --- | --- |
| Image | Boxes drawn on the image |
| Folder | 16 random images in a 4x4 grid |

| Option | Default | Content |
| --- | --- | --- |
| `--weights` | `best_loss.pt best_map.pt` | weights to draw with |
| `--num-images` | 16 | images in the grid |
| `--seed` | 0 | the same seed picks the same images |
| `--device` | first GPU or CPU | device to run on |

- One result per weights
- Saved in `runs/<config name>/predict/`

##### 5. Report

```
uv run mydets.py report runs\my_model
```

- Model, data, training settings, time and best results in one summary
- Saves as `runs/<config name>/report.txt`

#### Monitor and manage trainings

Trainings started by `train <config>`, the web UI or a schedule run in the background.

Commands start with `uv run mydets.py`

| Command | What it does |
| --- | --- |
| `runs list` | All trainings with state, epoch, best mAP50-95 and device |
| `runs status <name>` | State, epoch, best mAP50-95, elapsed time, device and model |
| `runs log <name>` | The console, live until the training ends; Ctrl+C closes only the viewer |
| `runs stop <name>` | Stops a training and its child processes |
| `runs resume <name> --device cuda:1` | Starts again from `last.pt` |

| State | Meaning |
| --- | --- |
| `training` | Running |
| `done` | Finished |
| `failed` | Ended without `stop`, such as an error; see `console.log` |
| `stopped` | Stopped with `stop`; `last.pt` is kept |
| `new` | Not started |

- `<name>` is the folder name in `runs/`
- The console is saved in `runs/<name>/console.log`
- Loss and mAP of every epoch: `log.csv` and `curve.png`
- One training per device
- A training in a schedule cannot be stopped alone; pause the schedule

#### Schedule trainings

Trains the configs of a schedule file in order.
Files are in `schedules/`.

```yaml
devices:
- cuda:0
- cuda:1
paused: false
trainings:
- config: convnext_tiny_pan_yolox_voc
  status: pending
  attempts: 0
- config: my_model
  status: pending
  attempts: 0
```

| Key | Content |
| --- | --- |
| `devices` | `cuda:<index>` or `cpu`, one training at a time on each |
| `paused` | whether the schedule is paused |
| `config` | config name, from `configs/user/` first, then `configs/` |
| `status` | see Status below |
| `attempts` | how many times it failed |

| Command | What it does |
| --- | --- |
| `schedule list` | Schedule files with runner, paused state and finished trainings |
| `schedule run <file>` | Starts in the background; use `resume` when paused |
| `schedule status <file>` | Runner, devices, and status, attempts and epoch of every training |
| `schedule pause <file>` | Stops the running trainings, keeps `last.pt`, starts nothing |
| `schedule resume <file>` | Starts the paused trainings again, then the others |

| Status | Meaning |
| --- | --- |
| `pending` | Waiting |
| `running` | Training |
| `paused` | Stopped by `pause` |
| `failed` | Ended with an error; retried until `attempts` is 3 |
| `done` | Finished |

Start order: `paused` → `failed` → `pending`

- The runner ends when nothing is left to run
- Runner files: `schedules/<name>.pid` and `schedules/<name>.log`

## ONNX export

Exports a trained model to ONNX, and checks it against torch.

```
uv run mydets.py onnx export runs\my_model
uv run mydets.py onnx verify runs\my_model runs\my_model\export\best_map_416x416.onnx <image>
uv run mydets.py onnx inference runs\my_model runs\my_model\export\best_map_416x416.onnx <image>
```

| Script | What it does |
| --- | --- |
| `export.py` | Saves the best weights as ONNX |
| `verify.py` | Runs torch and ONNX on the same image, compares the raw outputs and draws both; `--visualize` shows it in a window |
| `inference.py` | Runs the ONNX alone and draws the boxes |

| Option | Default | Content |
| --- | --- | --- |
| `--weights` | `best_loss.pt best_map.pt` | weights to export |
| `--image-size` | `common.image_size` | fixed input width and height |
| `--dynamic` | off | dynamic batch and input size |
| `--opset` | 19 | ONNX opset |
| `--simplify` | off | simplify the graph with onnxsim |

- Input: RGB 0~255, float32, (batch, 3, height, width), normalized inside
- Output: the raw outputs of the head, without decode and NMS
- Saved in `runs/<config name>/export/`

Tested exports

| Head | Fixed, opset 16~20 | Dynamic | Simplify |
| --- | --- | --- | --- |
| YOLOX, RTMDet, RetinaNet | ✓ | ✓ | ✓ |
| TOOD | ✓ | ✓ | ✓ |

- Checked against torch on onnxruntime 1.32, CPU
- TOOD below opset 19 has no DeformConv, so it is exported as GridSample and Conv, slower
- Input width and height must be multiples of 32

## ONNX quantization

Quantizes exported ONNX models to FP16 or INT8.

```powershell
uv run mydets.py onnx quantize runs\my_model runs\my_model\export\best_map_416x416.onnx --mode fp16
uv run mydets.py onnx quantize runs\my_model runs\my_model\export\best_map_416x416.onnx --mode int8_static
uv run mydets.py onnx quantize runs\my_model runs\my_model\export\best_map_416x416.onnx --mode int8_dynamic
```

| Mode | Method | Output |
| --- | --- | --- |
| `fp16` | FP16 conversion | `_fp16.onnx` |
| `int8_static` | Static quantization (QDQ) | `_int8_static.onnx` |
| `int8_dynamic` | Dynamic quantization (QOperator) | `_int8_dynamic.onnx` |

- Static quantization calibrates on up to 500 random images of the validation dataset
- Saves quantized models in `runs/<config name>/export/`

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

## Outputs

```
runs/<config name>
├─ best_loss.pt       weights of the best val loss
├─ best_map.pt        weights of the best mAP50:95
├─ last.pt            state to resume
├─ log.csv            losses and mAP of every epoch
├─ curve.png          loss and mAP curves
├─ result.json        records of the two bests
├─ config.yaml        copy for predict and report
├─ names.txt          copy for predict and report
├─ predict/           drawn predictions
├─ report.txt         summary of the run
├─ export/            ONNX files and their verify and inference images
├─ console.log        output of a training started in the background
└─ train.pid          process of a training started in the background
```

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
