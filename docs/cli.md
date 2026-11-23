# Command line

The web UI does the same in the browser, see the [web UI guide](webui.md).

Every command starts with `uv run mydets.py`.
Run one without arguments to see its usage.

## Quick start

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
uv run mydets.py train voc configs/convnext_tiny_pan_yolox_voc.yaml
```

## Prepare the dataset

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
- No objects: an empty file

```
0 0.512 0.430 0.210 0.380
2 0.150 0.700 0.120 0.300
```

Copy the folder into `data/` and check it

```
uv run mydets.py dataset list
uv run mydets.py dataset info <name>
```

| Command | Argument | Description |
| --- | --- | --- |
| `dataset list` | | Datasets in `data/` and the ones a download script can make |
| `dataset info` | `<name>` | Classes and file counts of a dataset, `<name>` is the folder name in `data/` |
| `dataset download` | `<name> [output_dir]` | Starts the download script in the background, `data/<name>` by default |
| `dataset stop` | `<name> [output_dir]` | Stops a download, it continues when started again |

Example

```
uv run mydets.py dataset info my_dataset
```

## Make a config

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

## Train

```
uv run mydets.py train <config> [--device DEVICE] [--debug]
```

| Argument | Description |
| --- | --- |
| `<config>` | config file, such as `configs/<config>.yaml` |
| `--device` | `cuda:<index>` or `cpu`, the first GPU when available by default |
| `--debug` | shows where a NaN first occurs, but is much slower |

- Starts in the background and returns at once
- Keeps going when the terminal is closed
- Saves in `runs/<config name>/`
- Running again resumes from `last.pt`, also on another device

Example

```
uv run mydets.py train configs/my_model.yaml --device cuda:1
```

List the devices for `--device`

```
uv run mydets.py devices list
```

## Monitor and manage trainings

Trainings started by `train <config>`, the web UI or a schedule run in the background.

```
uv run mydets.py runs <command> [name]
```

| Command | Argument | Description |
| --- | --- | --- |
| `runs list` | | All trainings with state, epoch, best mAP50-95 and device |
| `runs status` | `<name>` | State, epoch, best mAP50-95, elapsed time, device and model |
| `runs log` | `<name>` | The console, live until the training ends; Ctrl+C closes only the viewer |
| `runs stop` | `<name>` | Stops a training and its child processes |
| `runs resume` | `<name> [--device DEVICE]` | Starts again from `last.pt`, from the start when there is none |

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

Example

```
uv run mydets.py runs status my_model
uv run mydets.py runs resume my_model --device cuda:1
```

## Predict

```
uv run mydets.py predict <output_dir> <input> [--weights WEIGHTS ...] [--num-images N] [--seed SEED] [--device DEVICE]
```

| Argument | Default | Description |
| --- | --- | --- |
| `<output_dir>` | | training folder, such as `runs/<config name>` |
| `<input>` | | an image, or a folder to pick random images from |
| `--weights` | `best_loss.pt best_map.pt` | weights to draw with |
| `--num-images` | 16 | images in the grid |
| `--seed` | 0 | the same seed picks the same images |
| `--device` | first GPU or CPU | device to run on |

| Input | Output |
| --- | --- |
| Image | Boxes drawn on the image |
| Folder | Random images in a grid, 16 in a 4x4 grid |

- One result per weights
- Saved in `runs/<config name>/predict/`

Example

```
uv run mydets.py predict runs/my_model data/my_dataset/val/images --weights best_map.pt --num-images 9 --seed 1
```

## Report

```
uv run mydets.py report <output_dir>
```

| Argument | Description |
| --- | --- |
| `<output_dir>` | training folder, such as `runs/<config name>` |

- Model, data, training settings, time and best results in one summary
- Saves as `runs/<config name>/report.txt`

Example

```
uv run mydets.py report runs/my_model
```

## Start from trained weights

Train on your own data, starting from the weights of another training.

```
uv run mydets.py train <config>
```

Set `train.init_weights` in the config first

| Setting | Description |
| --- | --- |
| `train.dataset_dir` | your dataset |
| `train.init_weights` | weights file to start from, such as `runs/<name>/best_map.pt` |

- Copy `runs/<name>/config.yaml` of the training to `configs/user/my_model.yaml`
- Keep `model` as in the config of the weights
- Layers with another shape, such as the class outputs, are not loaded
- The console prints how many layers were loaded and which were kept
- Running again resumes from `last.pt`, not from `init_weights`

Example

```yaml
train:
  dataset_dir: data/my_dataset
  init_weights: runs/my_run/best_map.pt
```

```
uv run mydets.py train configs/user/my_model.yaml
```

## Schedule trainings

Trains the configs of a schedule file in order.
Files are in `schedules/`.

```
uv run mydets.py schedule <command> [file]
```

| Command | Argument | Description |
| --- | --- | --- |
| `schedule list` | | Schedule files with runner, paused state and finished trainings |
| `schedule run` | `<file>` | Starts in the background; use `resume` when paused |
| `schedule status` | `<file>` | Runner, devices, and status, attempts and epoch of every training |
| `schedule pause` | `<file>` | Stops the running trainings, keeps `last.pt`, starts nothing |
| `schedule resume` | `<file>` | Starts the paused trainings again, then the others |

Schedule file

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

| Key | Description |
| --- | --- |
| `devices` | `cuda:<index>` or `cpu`, one training at a time on each |
| `paused` | whether the schedule is paused |
| `config` | config name, from `configs/user/` first, then `configs/` |
| `status` | see the table below |
| `attempts` | how many times it failed |

| Status | Meaning |
| --- | --- |
| `pending` | Waiting |
| `running` | Training |
| `paused` | Stopped by `pause` |
| `failed` | Ended with an error; retried until `attempts` is 3 |
| `done` | Finished |

- Start order: `paused` → `failed` → `pending`
- The runner ends when nothing is left to run
- Runner files: `schedules/<name>.pid` and `schedules/<name>.log`

Example

```
uv run mydets.py schedule run schedules/night_run.yaml
uv run mydets.py schedule status schedules/night_run.yaml
```

## ONNX export

Exports a trained model to ONNX, and checks it against torch.

```
uv run mydets.py onnx export <output_dir> [--weights WEIGHTS ...] [--image-size WIDTH HEIGHT | --dynamic] [--opset OPSET] [--simplify]
uv run mydets.py onnx verify <output_dir> <onnx_path> <image_path> [--visualize]
uv run mydets.py onnx inference <output_dir> <onnx_path> <image_path>
```

| Command | Description |
| --- | --- |
| `onnx export` | Saves the best weights as ONNX |
| `onnx verify` | Runs torch and ONNX on the same image, compares the raw outputs and draws both |
| `onnx inference` | Runs the ONNX alone and draws the boxes |

| Argument | Default | Description |
| --- | --- | --- |
| `<output_dir>` | | training folder, such as `runs/<config name>` |
| `<onnx_path>` | | ONNX file saved by `onnx export` |
| `<image_path>` | | image to compare on, or to detect the objects of |
| `--weights` | `best_loss.pt best_map.pt` | weights to export |
| `--image-size` | `common.image_size` | fixed input width and height |
| `--dynamic` | off | dynamic batch and input size, not with `--image-size` |
| `--opset` | 19 | ONNX opset |
| `--simplify` | off | simplify the graph with onnxsim |
| `--visualize` | off | `verify` shows the drawn comparison in a window |

- Input: RGB 0~255, float32, (batch, 3, height, width), normalized inside
- Output: the raw outputs of the head, without decode and NMS
- Saved in `runs/<config name>/export/`
- Input width and height must be multiples of 32

Example

```
uv run mydets.py onnx export runs/my_model
uv run mydets.py onnx verify runs/my_model runs/my_model/export/best_map_416x416.onnx <image>
uv run mydets.py onnx inference runs/my_model runs/my_model/export/best_map_416x416.onnx <image>
```

Tested exports

| Head | Fixed, opset 16~20 | Dynamic | Simplify |
| --- | --- | --- | --- |
| YOLOX, RTMDet, RetinaNet | ✓ | ✓ | ✓ |
| TOOD | ✓ | ✓ | ✓ |

- Checked against torch on onnxruntime 1.32, CPU
- TOOD below opset 19 has no DeformConv, so it is exported as GridSample and Conv, slower

## ONNX quantization

Quantizes exported ONNX models to FP16 or INT8.

```
uv run mydets.py onnx quantize <output_dir> <onnx_path> [--mode MODE] [--per-channel] [--reduce-range] [--calibration-method METHOD]
```

| Argument | Default | Description |
| --- | --- | --- |
| `<output_dir>` | | training folder, such as `runs/<config name>` |
| `<onnx_path>` | | ONNX file saved by `onnx export` |
| `--mode` | `int8_static` | `fp16`, `int8_static` or `int8_dynamic` |
| `--per-channel` | off | quantize weights per channel |
| `--reduce-range` | off | use the reduced quantization range |
| `--calibration-method` | `minmax` | `minmax` or `entropy`, calibration of `int8_static` |

| Mode | Method | Output |
| --- | --- | --- |
| `fp16` | FP16 conversion | `_fp16.onnx` |
| `int8_static` | Static quantization (QDQ) | `_int8_static.onnx` |
| `int8_dynamic` | Dynamic quantization (QOperator) | `_int8_dynamic.onnx` |

- Static quantization calibrates on up to 500 random images of the validation dataset
- Saves quantized models in `runs/<config name>/export/`

Example

```
uv run mydets.py onnx quantize runs/my_model runs/my_model/export/best_map_416x416.onnx --mode fp16
```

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
