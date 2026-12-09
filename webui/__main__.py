from getpass import getpass
from pathlib import Path
import argparse
import asyncio
import importlib

from nicegui import app, ui

from supervisor.process import CONFIG as PROCESS_CONFIG
from webui.common.datasets import CONFIG as DATASETS_CONFIG
from webui.common.devices import list_all_devices
from webui.common.layout import TABS
from webui.common.theme import apply_defaults
from webui.login.gate import PasswordGate

CONFIG = {
    "host": "0.0.0.0",
    "port": 8080,
    "title": "MyDets",
    "storage_secret": "mydets-webui"
}


def ignore_connection_reset(loop: asyncio.AbstractEventLoop, context: dict) -> None:
    """Keep the windows event loop from printing a traceback whenever a browser closes a connection."""
    if not isinstance(context.get("exception"), ConnectionResetError):
        loop.default_exception_handler(context)


def main():
    """Serve the web ui to manage the trainings, the configs, the datasets and the schedules.

    Usage: uv run -m webui [--secure]
    """
    # read the arguments
    parser = argparse.ArgumentParser(description="Serve the web ui to manage the trainings, the configs, the datasets and the schedules.")
    parser.add_argument("--secure", action="store_true", help="ask for a password when the server starts, and let in only the browsers that enter it")
    args = parser.parse_args()

    # the password lives in memory only, so that a restart asks for a new one
    if args.secure:
        password = getpass("Password of this run: ")

        if not password or getpass("Password again: ") != password:
            raise SystemExit("the password is empty or the two do not match")

        app.add_middleware(PasswordGate, password=password)

    # the pages of each tab, the images of the trainings and the drawings of the datasets
    for tab in TABS:
        importlib.import_module(tab["module"])

    # torch is slow to import, so the devices are read before the first page asks for them
    print(f"Devices: {', '.join(list_all_devices())}", flush=True)
    runs_dir = Path(PROCESS_CONFIG["runs_dir"])
    runs_dir.mkdir(exist_ok=True)
    app.add_media_files("/runs", runs_dir)
    DATASETS_CONFIG["draw_dir"].mkdir(parents=True, exist_ok=True)
    app.add_media_files("/dataset-draws", DATASETS_CONFIG["draw_dir"])
    apply_defaults()
    app.on_startup(lambda: asyncio.get_running_loop().set_exception_handler(ignore_connection_reset))

    print(f"MyDets web ui at http://localhost:{CONFIG['port']}", flush=True)

    # the storage keeps only the choices of each browser, such as the dark mode
    ui.run(host=CONFIG["host"], port=CONFIG["port"], title=CONFIG["title"], storage_secret=CONFIG["storage_secret"], reload=False, show=False, favicon="🔍")


if __name__ == "__main__":
    main()
