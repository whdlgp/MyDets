# CLI

Every command starts with `uv run -m cli`. Add `--help` to see its arguments.

The web UI does the same: [webui.md](webui.md)

## Dataset

```
uv run -m cli dataset <command> <name>
```

| Command | Description |
| --- | --- |
| `list` | Datasets in `data/` and the ones that can be downloaded |
| `download <name> [--long-side N]` | Downloads to `data/<name>` in the background, shrinking images longer than `N` pixels |
| `log <name>` | Follows a download |
| `stop <name>` | Stops a download, it continues when started again |
| `summary <name>` | Classes and file counts |
| `draw <name> <split> <out_file>` | Draws the labels of random images in a grid |

Layout of `data/<name>`

```
data/<name>
├─ names.txt        one class name per line
├─ train
│  ├─ images
│  ├─ labels        one txt per image, same file name
│  └─ ignores       optional, boxes ignored in evaluation
└─ val
   ├─ images
   ├─ labels
   └─ ignores
```

Label file, one box per line

```
class cx cy w h
```

- `class`: line index in `names.txt`, from 0
- `cx cy w h`: box center and size, normalized to 0~1
- No objects: an empty file

## Config

A YAML file in `configs/` or `configs/user/`, used by its file name.

| Section | Content |
| --- | --- |
| `common` | input size and normalization |
| `model` | backbone, neck and head with their arguments |
| `train` | dataset, epochs, augmentation, `init_weights` |
| `predict` | transforms and score threshold |

- A finished config is not changed, copy it to train another version
- `train.init_weights`: weights to start from, such as `runs/<name>/best_map.pt`

## Train

```
uv run -m cli train <command> <name> [--device DEVICE]
```

| Command | Description |
| --- | --- |
| `start <name>` | Starts in the background, resumes from `last.pt` when there is one |
| `log <name>` | Follows the output, Ctrl+C closes only the view |
| `list` | State, epoch, best mAP50-95 and time of every training |
| `stop <name>` | Stops a training |
| `delete <name>` | Deletes `runs/<name>/`, the config stays |

| State | Meaning |
| --- | --- |
| `new` | Not started |
| `training` | Running |
| `stopped` | Stopped, `start` resumes it |
| `failed` | Ended by itself, see `log` |
| `done` | Finished |

- `<name>`: config file name without `.yaml`, such as `my_model` for `configs/user/my_model.yaml`
- `--device`: `cuda:<index>` or `cpu`, the first GPU by default
- One process per device, `uv run -m cli devices` shows which is free
- Output: `runs/<name>/`, console: `processes/<name>.log`

## Schedule

Trains a list of configs on a list of devices, one training per device at a time.

```
uv run -m cli schedule save night --devices cuda:0 cuda:1 --configs my_model_a my_model_b my_model_c
uv run -m cli schedule start night
```

| Command | Description |
| --- | --- |
| `save <name>` | Saves `schedules/<name>.yaml`, also while it runs |
| `start <name>` | Starts in the background |
| `stop <name>` | Stops the schedule and the trainings it started |
| `delete <name>` | Deletes the schedule, its trainings stay |
| `list` | Every schedule with its devices and the state of each training |

- `--configs`: config names, trained in this order, stopped ones first
- When a device is free, the next config starts on it
- The schedule ends when no config is left
- A training started by a schedule is stopped only with the schedule
- `train log schedule.<name>` follows the schedule

## Predict

```
uv run -m cli predict <name> <input> [--weights ...] [--num-images N] [--seed SEED] [--score-threshold T] [--device DEVICE]
```

| Input | Output |
| --- | --- |
| An image | Boxes drawn on the image |
| A folder | Random images in a grid, 16 by default |

- One result per weights, `best_loss.pt` and `best_map.pt` by default
- The same seed picks the same images
- `--score-threshold`: minimum score of the drawn boxes, the predict `score_threshold` of the config by default
- Saved in `runs/<name>/predict/`

## Report

```
uv run -m cli report <name> [--device DEVICE]
```

Model, data, settings, time and best results, saved as `runs/<name>/report.txt`.

- The model part has the parameters, the computation and the inference time of one image of the input size, without decode and NMS
- `--device`: `cuda:<index>` or `cpu` to measure the inference on, the first GPU by default

## ONNX

```
uv run -m cli onnx export <name> [--image-size W H | --dynamic] [--opset N] [--simplify]
uv run -m cli onnx verify <name> <onnx_file> <image>
uv run -m cli onnx quantize <name> <onnx_file> [--mode MODE]
uv run -m cli onnx inference <name> <onnx_file> <image>
```

| Command | Description |
| --- | --- |
| `export` | Saves the best weights as ONNX, opset 19 by default |
| `verify` | Compares ONNX with torch on an image |
| `quantize` | `fp16`, `int8_static` (default) or `int8_dynamic` |
| `inference` | Detects with the ONNX alone |

- `<onnx_file>`: a file name in `runs/<name>/export/`
- Input: RGB 0~255, float32, (batch, 3, height, width)
- Output: raw head outputs, without decode and NMS
- `int8_static` calibrates on up to 500 val images

## Outputs

```
runs/<name>
├─ config.yaml      config of the training
├─ names.txt        class names
├─ last.pt          state to resume
├─ best_loss.pt     weights of the best val loss
├─ best_map.pt      weights of the best mAP50-95
├─ log.csv          losses and mAP of every epoch
├─ curve.png        loss and mAP curves
├─ result.json      records of the two bests
├─ report.txt       report
├─ predict/         drawn predictions
└─ export/          ONNX files
```
