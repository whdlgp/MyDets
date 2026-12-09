from urllib.parse import quote

from nicegui import ui

from supervisor.process import CONFIG as PROCESS_CONFIG, Datasets
from webui.common.components import Section, Table, code_view, page_header, run_command, secondary_button, state_pill, stop_click
from webui.common.datasets import DatasetRow, list_downloads, read_datasets
from webui.common.layout import frame
from webui.common.watch import Loader, Watcher
from webui.datasets.actions import DatasetActions
import webui.datasets.detail.page  # noqa: F401, registers the page of a dataset

CONFIG = {
    "columns": [
        ("Status", "120px"),
        ("Name", "minmax(180px, 2fr)"),
        ("Classes", "80px"),
        ("Train", "100px"),
        ("Val", "100px"),
        ("Used by", "minmax(160px, 2fr)"),
        ("", "130px")
    ],
    "layout": "\n".join([
        f"{PROCESS_CONFIG['data_dir']}/<name>",
        "├─ names.txt      class names, one per line",
        "├─ train",
        "│  ├─ images",
        "│  ├─ labels      one .txt per image, a line per box: class cx cy w h, normalized",
        "│  └─ ignores     optional, boxes to ignore, as the labels",
        "└─ val",
        "   ├─ images",
        "   ├─ labels",
        "   └─ ignores"
    ])
}


class DatasetsPage:
    """Every dataset in the data directory and every one that can be downloaded, each opening its page."""

    def __init__(self) -> None:
        """Draw the page, count the files, and count them again when a download starts or ends."""
        data_dir = PROCESS_CONFIG["data_dir"]

        # counting the files of a large dataset takes a while, so it is done only on opening, on Refresh and when a download starts or ends
        self.loader = Loader(read_datasets, self.draw, self.draw_busy)

        with page_header("Datasets", f"Datasets in {data_dir}/ and the ones that can be downloaded"):
            secondary_button("Refresh", "refresh", self.loader.load)

        self.table = ui.column().classes("card w-full gap-0 overflow-x-auto")

        with Section("Your own dataset", f"Copy a folder of this layout into {data_dir}/"):
            code_view(CONFIG["layout"])

        ui.timer(0, self.loader.load, once=True)
        self.watcher = Watcher(list_downloads, lambda _: self.loader.request(), list_downloads())

    def draw_busy(self) -> None:
        """Draw that the files are being counted."""
        self.table.clear()

        with self.table, ui.row().classes("items-center gap-2 p-5"):
            ui.spinner(size="18px")
            ui.label("Counting the files").classes("muted")

    def draw(self, rows: list[DatasetRow]) -> None:
        """Draw a row per dataset."""
        self.table.clear()

        with self.table:
            table = Table(CONFIG["columns"])

            for row in rows:
                self.draw_row(table, row)

    def draw_row(self, table: Table, row: DatasetRow) -> None:
        """Draw one dataset, which opens its page on a click."""
        with table.row(lambda: ui.navigate.to(f"/datasets/{quote(row.name)}")):
            state_pill(row.state)

            with ui.column().classes("gap-0 min-w-0"):
                ui.label(row.name).classes("font-semibold truncate")
                ui.label(row.path.as_posix()).classes("mono text-xs muted")

            ui.label(str(len(row.classes)) if row.classes else "—").classes("mono")

            for split in row.splits:
                ui.label(f"{split.images:,}" if split.images else "—").classes("mono")

            ui.label(", ".join(row.users) or "—").classes("text-sm muted truncate")

            with stop_click(ui.row().classes("justify-end no-wrap")):
                DatasetActions(row.name, row.state, row.downloadable, lambda long_side, name=row.name: self.download(name, long_side), self.watcher.refresh, primary=False)

    def download(self, name: str, long_side: int | None) -> None:
        """Start the download of a dataset."""
        if run_command(lambda: Datasets().download(name, long_side), f"Started the download of {name}"):
            self.watcher.refresh()


@ui.page("/datasets")
def datasets_page() -> None:
    """List the datasets."""
    with frame("/datasets"):
        DatasetsPage()
