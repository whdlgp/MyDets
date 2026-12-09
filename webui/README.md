# webui

Web UI built with [NiceGUI](https://nicegui.io). Usage: [docs/webui.md](../docs/webui.md)

## Structure

```
webui/
├─ __main__.py            server, --secure, tab imports, /runs and /dataset-draws
├─ common/                shared code of the tabs
│  ├─ layout.py           TABS, sidebar, device panel, frame()
│  ├─ components.py       buttons, pills, tables, sections, dialogs, run_command()
│  ├─ theme.py            colors, light and dark mode
│  ├─ watch.py            Watcher, Loader
│  ├─ jobs.py             Job
│  ├─ processes.py        state and output of a process
│  ├─ runs.py             progress, history, results and files of a training
│  ├─ configs.py          list, check and save configs
│  ├─ config_editor.py    config editor window, used by Configs and Trainings
│  ├─ config_form.py      form of the config editor
│  ├─ schema.py           settings and model arguments read from engine/
│  ├─ datasets.py         classes, file counts and users of a dataset
│  ├─ devices.py          devices and the process using each
│  └─ images.py           pick a dataset image or upload one
├─ trainings/
│  ├─ page.py             /trainings, also /
│  ├─ actions.py          start and stop buttons
│  └─ detail/
│     ├─ page.py          /trainings/{name}, PANELS
│     ├─ monitor.py       Monitor panel
│     ├─ results.py       Results panel
│     ├─ predict.py       Predict panel
│     ├─ export.py        Export panel
│     └─ config.py        Config panel
├─ configs/
│  └─ page.py             /configs
├─ datasets/
│  ├─ page.py             /datasets
│  ├─ actions.py          download and stop buttons
│  └─ detail/
│     └─ page.py          /datasets/{name}
├─ schedules/
│  ├─ page.py             /schedules
│  └─ detail/
│     └─ page.py          /schedules/{name}
└─ login/
   └─ gate.py             /login and /logout of --secure
```

## How it works

- Processes are started and stopped through `supervisor/`, which refuses with `ValueError`
- Pages call it inside `run_command()`, which shows the refusal as a message
- `Watcher` reads a value every second in a worker thread, and redraws only when it changed; `refresh()` reads at once on the UI thread, so keep its read fast
- `Loader` reads a slow value, such as file counts, in a worker thread
- `Job` follows one supervisor process, such as `predict.<name>`, and shows its output; the process goes on when the page closes

## Imports

- A tab imports `common/`, `supervisor/` and its own files, never another tab
- `common/` imports `supervisor/`, `engine/` and `login/`, never a tab

## Adding a tab

1. Add an entry to `TABS` in `common/layout.py`
2. Write `<tab>/page.py` with `@ui.page` and `frame()`
3. For item pages, write `<tab>/detail/page.py` and import it in `<tab>/page.py`

```python
import webui.<tab>.detail.page  # noqa: F401
```

`__main__.py` imports only the pages in `TABS`, so item pages need this import.