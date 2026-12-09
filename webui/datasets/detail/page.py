from urllib.parse import quote

from nicegui import ui

from supervisor.process import CONFIG as PROCESS_CONFIG, Datasets
from webui.common.components import Section, empty_state, image_view, page_header, pill, primary_button, secondary_button
from webui.common.datasets import DatasetRow, draw_path, list_downloads, read_dataset
from webui.common.jobs import Job
from webui.common.layout import frame
from webui.common.watch import Loader, Watcher
from webui.datasets.actions import DatasetActions

CONFIG = {
    "num_images": 16,
    "seed": 0
}


class DatasetPage:
    """One dataset: its download, its folder structure, its classes and its images with the labels drawn."""

    def __init__(self, name: str) -> None:
        """Draw the page, and count the files again when its download starts or ends.

        Args:
            name: dataset name, its directory in the data directory.
        """
        self.name = name
        self.splits = None

        # counting the files of a large dataset takes a while, so it is done only on opening, on Refresh and when its download starts or ends
        self.loader = Loader(lambda: read_dataset(name), self.draw, self.draw_busy)
        self.header = ui.column().classes("w-full gap-1")

        # the download keeps its output on the page while the files are counted again
        if any(info.name == name and info.downloadable for info in Datasets().list()):
            with Section("Download", "Output of engine.dataset download"):
                self.download_job = Job(f"dataset.download.{name}")

        self.content = ui.column().classes("w-full gap-4")
        self.images = ui.column().classes("w-full gap-4")
        ui.timer(0, self.loader.load, once=True)
        self.watcher = Watcher(lambda: name in list_downloads(), lambda _: self.loader.request(), name in list_downloads())

    def draw_busy(self) -> None:
        """Draw that the files are being counted."""
        self.content.clear()

        with self.content, ui.row().classes("items-center gap-2"):
            ui.spinner(size="18px")
            ui.label("Counting the files").classes("muted")

    def draw(self, row: DatasetRow | None) -> None:
        """Draw the header, the structure and the classes, and the images when their splits change."""
        self.header.clear()
        self.content.clear()

        if row is None:
            self.images.clear()
            self.splits = None

            with self.content:
                empty_state("search_off", f"No dataset {self.name}", f"It is neither in {PROCESS_CONFIG['data_dir']}/ nor one that can be downloaded.")

            return

        caption = f"{row.path.as_posix()} · can be downloaded" if row.downloadable else row.path.as_posix()

        with self.header, page_header(row.name, caption, ("Datasets", "/datasets"), row.state):
            secondary_button("Refresh", "refresh", self.loader.load)
            DatasetActions(row.name, row.state, row.downloadable, self.download, self.watcher.refresh)

        if row.state == "missing":
            self.images.clear()
            self.splits = None

            with self.content:
                empty_state("cloud_download", f"{row.name} is not downloaded", f"Download it, or copy a folder of the layout on the Datasets page into {PROCESS_CONFIG['data_dir']}/.")

            return

        with self.content, ui.row().classes("w-full gap-4 items-stretch no-wrap"):
            self.draw_structure(row)
            self.draw_classes(row)

        # the images are drawn again only when the splits with images change, such as after a download
        splits = [split.name for split in row.splits if split.images]

        if splits != self.splits:
            self.splits = splits
            self.images.clear()

            with self.images:
                ImagesPanel(row.name, splits)

    def draw_structure(self, row: DatasetRow) -> None:
        """Draw the folders of the dataset with their file counts, and what is missing."""
        lines = [("names.txt", f"{len(row.classes)} classes" if row.classes else "missing", not row.classes)]

        for split in row.splits:
            lines.append((split.name, "", False))
            lines.append(("   images", f"{split.images:,}" if split.images else "missing", not split.images))
            lines.append(("   labels", f"{split.labels:,}" + (f" · {split.unlabeled:,} images without objects" if split.unlabeled else ""), False))

            if split.ignores:
                lines.append(("   ignores", f"{split.ignores:,}", False))

        with ui.column().classes("card gap-0 flex-1 min-w-0"), ui.column().classes("card-body gap-0"):
            ui.label("Structure").classes("card-title pb-2")

            for path, note, problem in lines:
                with ui.row().classes("gap-0 no-wrap items-center mono text-sm min-h-7"):
                    ui.label(path).classes("whitespace-pre w-28")

                    if problem:
                        pill(note, "warn")
                    else:
                        ui.label(note).classes("muted")

    def draw_classes(self, row: DatasetRow) -> None:
        """Draw the classes of names.txt with their ids."""
        with ui.column().classes("card gap-0 flex-1 min-w-0"), ui.column().classes("card-body gap-2"):
            ui.label("Classes").classes("card-title")

            with ui.row().classes("gap-2"):
                for i, name in enumerate(row.classes):
                    pill(f"{i} {name}")

    def download(self, long_side: int | None) -> None:
        """Start the download, shown in the download section."""
        self.download_job.run(lambda: Datasets().download(self.name, long_side), f"Started the download of {self.name}")
        self.watcher.refresh()


class ImagesPanel:
    """Images of a split with their labels drawn, one or a grid, with engine.dataset draw."""

    def __init__(self, name: str, splits: list[str]) -> None:
        """Draw the settings, the job and the last drawing of the split.

        Args:
            name: dataset name.
            splits: splits that have images.
        """
        self.name = name
        section = Section("Images", "Random images with their labels, the same images for the same seed")

        if not splits:
            with section:
                empty_state("image", "No images to draw")

            return

        self.drawn = splits[0]

        with section.actions:
            secondary_button("New images", "shuffle", self.draw_new)
            primary_button("Draw", "brush", self.draw)

        with section:
            with ui.row().classes("items-center gap-4"):
                self.split = ui.select(splits, label="Split", value=splits[0], on_change=self.show).classes("w-32")
                self.num_images = ui.number("Images", value=CONFIG["num_images"], min=1, precision=0).classes("w-28")
                self.seed = ui.number("Seed", value=CONFIG["seed"], min=0, precision=0).classes("w-28")

            self.job = Job(f"dataset.draw.{name}", self.show_drawn)
            self.image = ui.column().classes("w-full")

        self.show()

    def draw(self) -> None:
        """Draw random images of the split with engine.dataset draw."""
        if self.num_images.value is None or self.seed.value is None:
            ui.notify("Set the number of images and the seed first", type="warning")
            return

        self.drawn = self.split.value
        out_file = draw_path(self.name, self.drawn)
        self.job.run(lambda: Datasets().draw(self.name, self.drawn, str(out_file), num_images=int(self.num_images.value), seed=int(self.seed.value)), f"Drawing {self.drawn} of {self.name}")

    def draw_new(self) -> None:
        """Draw with the next seed, which picks other images."""
        if self.seed.value is not None:
            self.seed.set_value(int(self.seed.value) + 1)

        self.draw()

    def show_drawn(self) -> None:
        """Show the split that was drawn, also when another split was chosen meanwhile."""
        if self.split.value == self.drawn:
            self.show()
        else:
            self.split.set_value(self.drawn)

    def show(self) -> None:
        """Show the last drawing of the chosen split."""
        path = draw_path(self.name, self.split.value)
        self.image.clear()

        with self.image:
            image_view(path, f"/dataset-draws/{quote(path.name)}")


@ui.page("/datasets/{name}")
def dataset_page(name: str) -> None:
    """Show one dataset."""
    with frame("/datasets"):
        DatasetPage(name)
