# Web UI

Everything the command line does, in the browser.
Both share `configs/`, `data/` and `runs/`, so a training started in one shows up in the other.

The screenshots show a small generated shapes dataset trained on the CPU, so the numbers are only an example.

## Run

### Local use

```
uv run webui\app.py
```

Opens [http://localhost:8080](http://localhost:8080) in the browser. No authentication required.

### Remote access

```
uv run webui\app_secure.py
```

- Token-based authentication
- Paste the access token printed in the terminal on the login page, once per browser
- Requires an HTTPS proxy provided by the hosting platform

## Overview

<img src="../assets/webui/showcase.png" alt="MyDets web UI" width="720">

| Page | Use it to |
| --- | --- |
| Trainings | Start, stop, monitor, predict and export |
| Configs | Copy and edit the settings of a training |
| Datasets | Check and download datasets |
| Schedules | Queue trainings on chosen devices |

- Trainings and downloads keep going when the web UI is closed
- One training per device
- The Devices box in the sidebar shows which device is free and which training uses the others

## Train a model

1. Datasets: check the dataset, download it if needed
2. Configs: copy a preset, set `dataset_dir`, save
3. Trainings: Add, choose a free device and the config, Run
4. Monitor the training, then see Results and Predict

No dataset yet?
`uv run datatools\fake_dataset.py` makes `data/fake`, a small shapes dataset to try the web UI with.

## Trainings

<img src="../assets/webui/trainings.png" alt="Trainings" width="720">

- Every training in `runs/`, filtered by state: Training, Stopped, Done, Failed, Not started
- Click a name to open it

### Add a training

<img src="../assets/webui/add-training.png" alt="Add training" width="480">

- Choose a free device, then a config, then Run
- A config that already has a training is disabled; copy it to train again
- `+ New config` opens the Configs page

### Monitor

<img src="../assets/webui/monitor.png" alt="Monitor" width="720">

- Epoch progress follows the steps of the running epoch, with elapsed and remaining time
- Cards show the last losses and the best mAP, charts show every epoch
- Console is the output of the training, the switch shows the last 300 lines
- Stop ends a running training, Resume continues a stopped one from its last epoch

### Results

<img src="../assets/webui/results.png" alt="Results" width="720">

- The best weights by val loss and by mAP50-95, with the epoch and the metrics
- Report is the `report.txt` of the training, Rebuild makes it again

### Predict

<img src="../assets/webui/predict-grid.png" alt="Val grid" width="720">

- Draw boxes on random val images, one grid per weights file
- `num_images` is the number of images, New images changes the seed
- Drawing and prediction need a free device

<img src="../assets/webui/predict-one.png" alt="Predict one image" width="720">

- Predict one image: choose an image and it is drawn with each of the chosen weights

### Export

<img src="../assets/webui/export.png" alt="ONNX export and quantize" width="720">

- ONNX export: choose the weights, a fixed size or dynamic, opset and Simplify
- ONNX quantize: FP16, INT8 Static or INT8 Dynamic of an exported file
- The files are saved in `runs/<name>/export/`

<img src="../assets/webui/export-verify.png" alt="Verify an ONNX file" width="720">

- Exported files: choose an ONNX file and an image
- Verify compares the ONNX outputs with PyTorch and draws both
- Inference runs the ONNX file alone

### Config

<img src="../assets/webui/config-tab.png" alt="Config tab" width="720">

- The `config.yaml` the training used
- Copy to a new config, see Start from trained weights

## Start from trained weights

Train on your own data, starting from the weights of another training.

1. Trainings: open a finished training, Config tab, Copy to a new config

   <img src="../assets/webui/copy-to-new-config.png" alt="Copy to a new config" width="480">

2. Configs: open the new config, set `dataset_dir` and `init_weights`, save

   <img src="../assets/webui/config-init-weights.png" alt="init_weights dropdown" width="720">

3. Trainings: Add, choose the new config, Run

   <img src="../assets/webui/monitor-running.png" alt="Training started from trained weights" width="720">

- `init_weights` is a best weights file such as `runs/<name>/best_map.pt`, not `last.pt`
- The web UI lists the best weights in `runs/`, or type a path
- Keep `model` as in the copied config, so its layers match the weights
- Layers with another shape, such as the class outputs of a dataset with other classes, are not loaded and start untrained
- The console prints how many layers were loaded and which were kept

## Configs

<img src="../assets/webui/configs.png" alt="Configs" width="720">

- My configs in `configs/user/`, and read-only presets in `configs/`
- Edit a config, or View it when it is a preset or its training has started
- Copy to a new config: letters, digits, `-` and `_` in the name

<img src="../assets/webui/new-config.png" alt="New config" width="360">

### Editor

<img src="../assets/webui/config-editor.png" alt="Config editor" width="720">

- Form or Text, with the YAML to save beside it, your comments are kept
- Change type swaps a backbone, neck or head, Add transform adds a transform
- Move or delete a transform with the arrows and the bin
- Hover the `?` of a field to read what it does
- Save, Revert, Start training

<img src="../assets/webui/config-filled.png" alt="Filled config" width="720">

- `dataset_dir` and `init_weights` are dropdowns, type to use another path
- A config is locked once its training starts; copy it to train with other settings

## Datasets

<img src="../assets/webui/datasets.png" alt="Datasets" width="720">

- Folders in `data/`, and datasets that a download script can make
- Status: Ready, Downloading, Incomplete, Not downloaded
- Download starts the script, the page shows its log
- Your own dataset: copy a folder of the layout shown on the page into `data/`

<img src="../assets/webui/dataset-detail.png" alt="Dataset page" width="720">

- Structure with the file counts, the classes
- One random image of each split with its labels drawn, Other images picks new ones

## Schedules

Queue trainings and let them run by themselves.  
When a device is free, the next training in the queue starts on it.

<img src="../assets/webui/schedules.png" alt="Schedules" width="720">

1. New schedule: name and devices

   <img src="../assets/webui/new-schedule.png" alt="New schedule" width="360">

2. Edit tab: add configs, change the order, Save

   <img src="../assets/webui/schedule-edit.png" alt="Edit a schedule" width="720">

3. Monitor tab: Start, Pause or Resume

   <img src="../assets/webui/schedule-monitor.png" alt="Monitor a schedule" width="720">

- A running or done training in a schedule is locked
- A training in a schedule cannot be stopped alone; pause the schedule

## Language and theme

<img src="../assets/webui/theme-dark-ko.png" alt="Korean and dark theme" width="720">

- English or Korean with the switch at the bottom of the sidebar
- The palette button sets light, dark or system mode and the accent color
