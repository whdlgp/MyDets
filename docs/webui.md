# Web UI

```
uv run -m webui
```

Runs at http://localhost:8080. The CLI does the same: [cli.md](cli.md)

## Remote access

```
uv run -m webui --secure
```

- Asks for a password when the server starts
- Each browser enters it once
- Use it behind an HTTPS proxy

## Pages

| Page | Description |
| --- | --- |
| Trainings | Start, stop, monitor, predict and export |
| Configs | Create, copy and edit configs |
| Datasets | Check and download datasets |
| Schedules | Train configs one after another on chosen devices |

- Trainings and downloads keep running when the browser is closed
- The sidebar shows the process using each device

## Trainings

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/webui/trainings-dark.png">
  <img src="../assets/webui/trainings-light.png" alt="Trainings" width="720">
</picture>

- Every training in `runs/`, filtered by state
- New training: choose a config and a free device
- Delete: removes `runs/<name>/`, the config stays

A training has five tabs.

| Tab | Description |
| --- | --- |
| Monitor | Progress, remaining time, losses, mAP charts and console |
| Results | Epoch and metrics of each best weights file, and the report made on a chosen device |
| Predict | Boxes on random val images, or on one image, for each weights file |
| Export | ONNX export, quantization, verify and inference |
| Config | The config of the training, which can be copied |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/webui/monitor-dark.png">
  <img src="../assets/webui/monitor-light.png" alt="Monitor" width="720">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/webui/predict-dark.png">
  <img src="../assets/webui/predict-light.png" alt="Predict" width="720">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/webui/export-dark.png">
  <img src="../assets/webui/export-light.png" alt="Export" width="720">
</picture>

## Configs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/webui/configs-dark.png">
  <img src="../assets/webui/configs-light.png" alt="Configs" width="720">
</picture>

- Presets in `configs/`, your configs in `configs/user/`
- A preset or a finished config is read-only, copy it to change it
- Delete: only your configs, not presets

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/webui/config-editor-dark.png">
  <img src="../assets/webui/config-editor-light.png" alt="Config editor" width="720">
</picture>

- Edit with the form or as YAML text
- The right side shows the YAML that will be saved
- Save, or save and start training

## Datasets

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/webui/datasets-dark.png">
  <img src="../assets/webui/datasets-light.png" alt="Datasets" width="720">
</picture>

- Shows the datasets in `data/`
- Downloads a dataset, and can shrink large images while downloading
- To add your own, copy it into `data/` in the layout shown on the page

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/webui/dataset-dark.png">
  <img src="../assets/webui/dataset-light.png" alt="Dataset" width="720">
</picture>

- File counts, classes
- Random images with labels drawn

## Schedules

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/webui/schedule-dark.png">
  <img src="../assets/webui/schedule-light.png" alt="Schedule" width="720">
</picture>

- Choose devices and configs, change the order, save
- Stopped trainings start first, then new ones
- Stop also stops the trainings of the schedule
- Delete: removes the schedule, its trainings stay
