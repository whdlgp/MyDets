from collections.abc import Callable
from typing import Any
import json

from nicegui import ui
from ruamel.yaml import YAML, YAMLError

from webui.common.components import Section, icon_button, menu_button
from webui.common.configs import list_dataset_dirs, list_weight_files
from webui.common.schema import Field, Schema

CONFIG = {
    "sections": [
        ("common", "Common", "Input size and normalization, shared by training and prediction"),
        ("model", "Model", "Backbone, neck and head, each with its arguments"),
        ("train", "Train", "Dataset, transforms and the schedule of the training"),
        ("predict", "Predict", "Transforms and threshold of the prediction")
    ],
    "options": {
        "dataset_dir": list_dataset_dirs,
        "init_weights": list_weight_files
    }
}


class FieldInput:
    """Input of one value with its help, which writes the value into the config as it changes."""

    def __init__(self, values: dict, field: Field, editable: bool, on_change: Callable[[], Any], block: dict | None = None) -> None:
        """Draw the input.

        Args:
            values: mapping that holds the value, such as a section or the args of a block.
            field: setting or argument to edit.
            editable: whether the value can be changed.
            on_change: function called after the value changed.
            block: block whose args take the value, made only when one is set. None for writing into values.
        """
        self.values = values
        self.field = field
        self.on_change = on_change
        self.block = block
        value = values.get(field.name, field.default)
        label = f"{field.name} *" if field.required else field.name

        with ui.column().classes("gap-1 min-w-0"):
            if field.name in CONFIG["options"]:
                options = CONFIG["options"][field.name]()

                if value and value not in options:
                    options = [value, *options]

                self.widget = ui.select(options, label=label, value=value or None, with_input=True, new_value_mode="add-unique", clearable=True, on_change=self.write_event)
            elif field.annotation == "bool":
                self.widget = ui.switch(label, value=bool(value), on_change=self.write_event)
            elif field.annotation == "int":
                self.widget = ui.number(label, value=value, precision=0, on_change=self.write_int)
            elif field.annotation == "float":
                self.widget = ui.number(label, value=value, on_change=self.write_event)
            elif field.annotation == "str":
                self.widget = ui.input(label, value=value or "", on_change=self.write_event)
            else:
                # other values are typed in yaml flow style, which json also is
                self.widget = ui.input(label, value="" if value is None else json.dumps(value), on_change=self.write_text)

            self.widget.classes("w-full")
            self.widget.set_enabled(editable)
            ui.label(f"{field.help} · {field.annotation}").classes("help")

    def write(self, value: object) -> None:
        """Write a value, or remove an emptied one so that the default applies."""
        store = self.block.setdefault("args", {}) if self.block is not None else self.values

        if value is None or value == "":
            store.pop(self.field.name, None)
        else:
            store[self.field.name] = value

        self.on_change()

    def write_event(self, event: Any) -> None:
        """Write the value of an input event."""
        self.write(event.value)

    def write_int(self, event: Any) -> None:
        """Write the value of a number input as an int."""
        self.write(None if event.value is None else int(event.value))

    def write_text(self, event: Any) -> None:
        """Write a value typed in yaml flow style, marking the input while it is not valid yaml."""
        text = event.value.strip()

        try:
            value = YAML(typ="safe").load(text) if text else None
        except YAMLError:
            self.widget.props("error")
            return

        self.widget.props(remove="error")
        self.write(value)


class ConfigForm:
    """Form of every section of a config, which writes into the config as it changes."""

    def __init__(self, data: dict, editable: bool, on_change: Callable[[], Any]) -> None:
        """Draw the form.

        Args:
            data: config read with a round trip yaml, changed in place.
            editable: whether the values can be changed.
            on_change: function called after every change.
        """
        self.data = data
        self.editable = editable
        self.on_change = on_change
        self.schema = Schema()
        self.view = ui.column().classes("w-full gap-4")
        self.draw()

    def draw(self) -> None:
        """Draw every section, again after the structure of the config changed."""
        self.view.clear()

        with self.view:
            for section, title, caption in CONFIG["sections"]:
                values = self.data.setdefault(section, {})

                with Section(title, caption):
                    if section == "model":
                        self.draw_model(values)
                    else:
                        self.draw_settings(section, values)

    def redraw(self) -> None:
        """Draw the form again and report the change, after a block was added, moved, removed or retyped."""
        self.draw()
        self.on_change()

    # sections

    def draw_settings(self, section: str, values: dict) -> None:
        """Draw the settings of a section, the plain values on a grid and the transform lists under it."""
        settings = self.schema.describe_settings(section)

        with ui.grid(columns=2).classes("w-full gap-x-6 gap-y-4"):
            for field in settings:
                if not field.name.endswith("transforms"):
                    FieldInput(values, field, self.editable, self.on_change)

        for field in settings:
            if field.name.endswith("transforms"):
                self.draw_transforms(values, field)

    def draw_model(self, model: dict) -> None:
        """Draw the backbone, the neck and the head, each with its type and its args."""
        for part, registry in self.schema.modules.items():
            block = model.setdefault(part, {})
            classes = {cls.__name__: cls for cls in registry}

            with ui.column().classes("box w-full gap-3"):
                ui.label(part).classes("box-kind")
                choice = ui.select(list(classes), label="type", value=block.get("type"), on_change=lambda e, block=block: self.retype(block, e.value)).classes("w-72")
                choice.set_enabled(self.editable)

                if block.get("type") in classes:
                    self.draw_args(block, classes[block["type"]], self.on_change)

    def draw_transforms(self, values: dict, field: Field) -> None:
        """Draw a list of transforms that can be added, ordered and removed, each with its args."""
        blocks = values.setdefault(field.name, [])
        names = [cls.__name__ for cls in self.schema.transforms]

        with ui.column().classes("w-full gap-2"):
            with ui.row().classes("w-full items-center justify-between"):
                with ui.column().classes("gap-0"):
                    ui.label(field.name).classes("font-medium")
                    ui.label(field.help).classes("help")

                if self.editable:
                    menu_button("Add", "add", lambda: names, lambda name, blocks=blocks: self.add(blocks, name))

            if not blocks:
                ui.label("No transforms").classes("help")

            for index in range(len(blocks)):
                self.draw_transform(blocks, index)

    def draw_transform(self, blocks: list, index: int) -> None:
        """Draw one transform of a list with its buttons and its args."""
        block = blocks[index]
        classes = {cls.__name__: cls for cls in self.schema.transforms}
        cls = classes.get(block.get("type"))
        description = cls.__doc__ if cls else f"unknown transform, expected one of {list(classes)}"

        with ui.column().classes("box w-full gap-3"):
            with ui.row().classes("w-full items-center no-wrap"):
                ui.label(f"{index + 1}").classes("box-kind w-5")

                with ui.column().classes("gap-0 grow"):
                    ui.label(str(block.get("type"))).classes("font-medium")
                    ui.label(description).classes("help")

                if self.editable:
                    icon_button("arrow_upward", "Move up", lambda: self.move(blocks, index, -1)).set_enabled(index > 0)
                    icon_button("arrow_downward", "Move down", lambda: self.move(blocks, index, 1)).set_enabled(index < len(blocks) - 1)
                    icon_button("delete_outline", "Remove", lambda: self.remove(blocks, index))

            if cls:
                self.draw_args(block, cls, self.on_change)

    def draw_args(self, block: dict, cls: type, on_change: Callable[[], Any]) -> None:
        """Draw the constructor args of a block on a grid, and its activations under it.

        Args:
            block: block whose args take the values.
            cls: class of the block.
            on_change: function called after a value changed.
        """
        args = self.schema.describe_class(cls)
        plain = [field for field in args if not field.name.endswith("activation")]

        if plain:
            with ui.grid(columns=2).classes("w-full gap-x-6 gap-y-4"):
                for field in plain:
                    FieldInput(block.get("args", {}), field, self.editable, on_change, block)

        for field in args:
            if field.name.endswith("activation"):
                self.draw_activation(block, field)

    def draw_activation(self, block: dict, field: Field) -> None:
        """Draw an activation arg as a block with its type and its args, showing the default until it changes.

        Args:
            block: block whose args take the activation.
            field: activation arg of the block.
        """
        activation = block.get("args", {}).get(field.name) or field.default
        classes = {cls.__name__: cls for cls in self.schema.activations}

        with ui.column().classes("box w-full gap-3"):
            ui.label(field.name).classes("box-kind")
            choice = ui.select(list(classes), label="type", value=activation.get("type"), on_change=lambda e: self.retype_activation(block, field.name, activation, e.value)).classes("w-72")
            choice.set_enabled(self.editable)

            if activation.get("type") in classes:
                self.draw_args(activation, classes[activation["type"]], lambda: self.change_activation(block, field.name, activation))

    # structure

    def retype(self, block: dict, name: str) -> None:
        """Change the type of a model block, whose args do not apply to the new type."""
        block["type"] = name
        block.pop("args", None)
        self.redraw()

    def change_activation(self, block: dict, name: str, activation: dict) -> None:
        """Write an activation into the args of its block after one of its args changed."""
        block.setdefault("args", {})[name] = activation
        self.on_change()

    def retype_activation(self, block: dict, name: str, activation: dict, kind: str) -> None:
        """Write an activation into the args of its block with a new type, whose args do not apply to it."""
        block.setdefault("args", {})[name] = activation
        self.retype(activation, kind)

    def add(self, blocks: list, name: str) -> None:
        """Add a transform at the end of a list."""
        blocks.append({"type": name})
        self.redraw()

    def move(self, blocks: list, index: int, step: int) -> None:
        """Move a transform up or down."""
        blocks[index], blocks[index + step] = blocks[index + step], blocks[index]
        self.redraw()

    def remove(self, blocks: list, index: int) -> None:
        """Remove a transform."""
        del blocks[index]
        self.redraw()
