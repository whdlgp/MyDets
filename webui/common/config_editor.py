from collections.abc import Callable
from typing import Any
import io

from nicegui import ui
from ruamel.yaml import YAML, YAMLError

from supervisor.process import Trainings
from webui.common.components import banner, primary_button, run_command, secondary_button, text_button
from webui.common.config_form import ConfigForm
from webui.common.configs import check_config, save_config
from webui.common.devices import device_menu
from webui.common.schema import CONFIG as SCHEMA_CONFIG, Schema


class ConfigEditor:
    """Window that edits a config as a form or as text, with its yaml and its problems beside it."""

    def __init__(self, name: str, text: str, editable: bool, new: bool, on_saved: Callable[[str], Any] | None = None) -> None:
        """Draw the window and open it, the same window for the configs page and the config panel of a training.

        Args:
            name: config name, or the suggested name of a new config.
            text: yaml text of the config.
            editable: whether the config can be changed, which a trained config can not.
            new: whether saving makes a new config, under the name entered in the window.
            on_saved: function called with the name after saving. None for nothing.
        """
        self.name = name
        self.editable = editable
        self.new = new
        self.on_saved = on_saved
        self.keep_text = False
        self.schema = Schema()

        # round trip keeps the comments, and short lists stay on one line like in the configs
        self.yaml = YAML()
        self.yaml.default_flow_style = None
        self.data = self.yaml.load(text) or {}

        # made at the page level, so that redrawing what opened it does not delete it
        with ui.context.client.layout, ui.dialog().props("maximized") as self.dialog:
            with ui.column().classes("w-full h-full gap-0").style("background: var(--bg)"):
                self.draw_header()

                with ui.row().classes("w-full grow gap-6 p-6 no-wrap overflow-hidden"):
                    with ui.scroll_area().classes("grow h-full") as self.form_area:
                        ConfigForm(self.data, editable, self.update)

                    self.editor = ui.codemirror(self.dump(), language="YAML", on_change=self.check_text).classes("grow h-full card")
                    self.editor.set_enabled(editable)
                    self.editor.set_visibility(False)
                    self.draw_side()

        self.dialog.on_value_change(self.delete_when_closed)
        self.update()
        self.dialog.open()

    def draw_header(self) -> None:
        """Draw the title, the name of a new config, the mode switch and the buttons."""
        with ui.row().classes("w-full items-center gap-4 px-6 py-3 no-wrap").style("background: var(--surface); border-bottom: 1px solid var(--border)"):
            ui.label("New config" if self.new else self.name).classes("text-lg font-semibold")

            if self.new:
                self.name_input = ui.input("Name", value=self.name).classes("w-64")

            self.mode = ui.toggle({"form": "Form", "text": "Text"}, value="form", on_change=self.switch_mode)
            ui.space()
            text_button("Cancel" if self.editable else "Close", self.dialog.close)

            if self.editable:
                secondary_button("Save", "save", self.save)
                device_menu("Save and train", self.save_and_train)
            else:
                primary_button("Copy to a new config", "content_copy", self.copy)

    def draw_side(self) -> None:
        """Draw the problems and the yaml of the config beside the form."""
        with ui.column().classes("w-[420px] shrink-0 h-full gap-4"):
            if not self.editable:
                banner("Trained, so read only. Copy it to train a variation.", "warn", "lock")

            self.problems = ui.column().classes("w-full gap-1")

            with ui.column().classes("card w-full grow gap-0 overflow-hidden"):
                with ui.column().classes("card-head w-full gap-0"):
                    ui.label("YAML").classes("card-title")
                    ui.label("What is saved").classes("card-caption")

                with ui.scroll_area().classes("w-full grow"):
                    self.preview = ui.label().classes("mono text-xs whitespace-pre p-4")

    # the config

    def dump(self) -> str:
        """Write the config as yaml, without the args that the form emptied."""
        model = self.data.get("model") or {}
        blocks = [model.get(part) for part in SCHEMA_CONFIG["model_parts"]]
        transforms = {cls.__name__: cls for cls in self.schema.transforms}

        # the activations in the args of the model parts are blocks too
        for block in list(blocks):
            if isinstance(block, dict) and isinstance(block.get("args"), dict):
                blocks += [value for key, value in block["args"].items() if key.endswith("activation")]

        for section in self.data.values():
            if not isinstance(section, dict):
                continue

            for key, value in section.items():
                if key.endswith("transforms") and isinstance(value, list):
                    blocks.extend(value)

        # the stages and the transform chains of the args hold blocks too, which the loop reads as it adds them
        for block in blocks:
            if not isinstance(block, dict):
                continue

            if isinstance(block.get("transforms"), list):
                blocks.extend(block["transforms"])

            args = block.get("args")

            if not isinstance(args, dict) or block.get("type") not in transforms:
                continue

            for field in self.schema.describe_class(transforms[block["type"]]):
                chains = args.get(field.name)

                if field.annotation != SCHEMA_CONFIG["chains"] or not isinstance(chains, list):
                    continue

                for chain in chains:
                    if isinstance(chain, list):
                        blocks.extend(chain)

        for block in blocks:
            if isinstance(block, dict) and block.get("args") == {}:
                del block["args"]

        text = io.StringIO()
        self.yaml.dump(self.data, text)
        return text.getvalue()

    def update(self) -> None:
        """Show the yaml and the problems of the config after a change in the form."""
        self.preview.set_text(self.dump())
        self.show_problems(check_config(self.data))

    def check_text(self) -> None:
        """Show the problems of the text while it is typed."""
        try:
            config = YAML(typ="safe").load(self.editor.value)
        except YAMLError as error:
            self.show_problems([f"not valid yaml: {str(error).splitlines()[0]}"])
            return

        self.show_problems(check_config(config))

    def show_problems(self, problems: list[str]) -> None:
        """Show the problems of the config, or that it is valid."""
        self.problems.clear()

        with self.problems:
            if not problems:
                banner("Valid config", "ok", "check_circle")

            for problem in problems:
                banner(problem, "bad", "error_outline")

    # modes

    def switch_mode(self) -> None:
        """Show the mode chosen with the switch."""
        if self.mode.value == "text":
            self.show_text()
        else:
            self.show_form()

    def show_text(self) -> None:
        """Show the config as text, keeping a text that the form refused."""
        if not self.keep_text:
            self.editor.value = self.dump()

        self.keep_text = False
        self.form_area.set_visibility(False)
        self.editor.set_visibility(True)

    def show_form(self) -> None:
        """Show the config as a form, or go back to the text while it is not valid yaml."""
        try:
            self.data = self.yaml.load(self.editor.value) or {}
        except YAMLError:
            ui.notify("Fix the yaml before going back to the form", type="negative")
            self.keep_text = True
            self.mode.set_value("text")
            return

        self.form_area.clear()

        with self.form_area:
            ConfigForm(self.data, self.editable, self.update)

        self.editor.set_visibility(False)
        self.form_area.set_visibility(True)
        self.update()

    # actions

    def write(self) -> bool:
        """Save the config from the mode in use, under the name entered for a new one."""
        name = self.name_input.value.strip() if self.new else self.name
        text = self.editor.value if self.mode.value == "text" else self.dump()

        if not run_command(lambda: save_config(name, text, self.new), f"Saved {name}"):
            return False

        self.name = name
        return True

    def save(self) -> None:
        """Save the config and close the window."""
        if self.write():
            self.close()

    def save_and_train(self, device: str) -> None:
        """Save the config, start its training on a device and close the window."""
        if self.write():
            run_command(lambda: Trainings().start(self.name, device), f"Started {self.name} on {device}")
            self.close()

    def copy(self) -> None:
        """Open the config as a new config, in place of this window."""
        ConfigEditor(f"{self.name}_copy", self.dump(), editable=True, new=True, on_saved=self.on_saved)
        self.dialog.close()

    def close(self) -> None:
        """Report the saved config and close the window, in this order since closing deletes the window."""
        if self.on_saved:
            self.on_saved(self.name)

        self.dialog.close()

    def delete_when_closed(self) -> None:
        """Delete the window once it is closed."""
        if not self.dialog.value:
            self.dialog.delete()
