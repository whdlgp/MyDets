from collections.abc import Callable
from dataclasses import MISSING, dataclass
from functools import partial
import dataclasses
import inspect
import re

from engine.common.settings import CommonSettings, PredictSettings, TrainSettings
from engine.common.transforms import TRANSFORMS
from engine.models.builder import Builder

CONFIG = {
    "model_parts": ["backbone", "neck", "head"],
    "connecting_args": ["in_channels", "in_strides", "num_classes"],
    "stage_lists": [("train", "transforms")],
    "chains": "list[list[dict]]",
    "types": {"int": (int,), "float": (int, float), "bool": (bool,), "str": (str,)}
}


@dataclass
class Field:
    """Setting or constructor argument shown in the config form."""
    name: str
    annotation: str
    default: object
    required: bool
    help: str


def parse_docstring(docstring: str | None, section: str) -> dict[str, str]:
    """Read the descriptions of a Google style docstring section such as Args or Attributes.

    Args:
        docstring: docstring to read.
        section: section name without the colon.

    Returns:
        Description of each name, with the continuation lines joined.
    """
    lines = inspect.cleandoc(docstring or "").splitlines()

    if f"{section}:" not in lines:
        return {}

    descriptions = {}
    name = None

    for line in lines[lines.index(f"{section}:") + 1:]:
        # the next section, such as Returns, ends this one
        if line and not line.startswith(" "):
            break

        match = re.match(r"^ {4}(\w+): (.*)$", line)

        if match:
            name = match[1]
            descriptions[name] = match[2]
        elif name and line.strip():
            descriptions[name] += " " + line.strip()

    return descriptions


def describe_activation(activation: Callable) -> dict:
    """Write an activation default as its config block, such as {"type": "LeakyReLU", "args": {"negative_slope": 0.1}}."""
    if isinstance(activation, partial):
        return {"type": activation.func.__name__, "args": dict(activation.keywords)}

    return {"type": activation.__name__}


def format_annotation(annotation: object) -> str:
    """Write a type hint in its short form without module paths, such as list[int] or type[Module]."""
    if annotation is inspect.Parameter.empty:
        return ""

    if isinstance(annotation, type):
        return annotation.__name__

    return re.sub(r"\b[\w.]+\.(\w+)", r"\1", str(annotation))


class Schema:
    """Sections, settings and registered classes of a config, read from the engine."""

    def __init__(self) -> None:
        """Read the registered classes of the model and the transforms."""
        builder = Builder()
        self.activations = builder.activations
        self.modules = {"backbone": builder.backbones, "neck": builder.necks, "head": builder.heads}
        self.transforms = TRANSFORMS
        self.settings = {"common": CommonSettings, "train": TrainSettings, "predict": PredictSettings}

    def describe_settings(self, section: str) -> list[Field]:
        """Describe the settings of a section from its dataclass and the Attributes of its docstring.

        Args:
            section: common, train or predict.

        Returns:
            Setting of the form, in the dataclass order.
        """
        cls = self.settings[section]
        helps = parse_docstring(cls.__doc__, "Attributes")
        infos = []

        for setting in dataclasses.fields(cls):
            required = setting.default is MISSING and setting.default_factory is MISSING

            if required:
                default = None
            elif setting.default is not MISSING:
                default = setting.default
            else:
                default = setting.default_factory()

            infos.append(Field(setting.name, format_annotation(setting.type), default, required, helps.get(setting.name, "")))

        return infos

    def default(self, section: str, name: str) -> object:
        """Return the default of a setting of a section, None when the setting is required."""
        return next(field.default for field in self.describe_settings(section) if field.name == name)

    def describe_class(self, cls: type) -> list[Field]:
        """Describe the constructor arguments of a class from its signature and the Args of its docstring, without the connecting args.

        Args:
            cls: registered class, such as a backbone, a transform or an activation.

        Returns:
            Argument of the form, in the constructor order.
        """
        helps = parse_docstring(cls.__init__.__doc__, "Args")
        infos = []

        for param in list(inspect.signature(cls.__init__).parameters.values())[1:]:
            if param.name in CONFIG["connecting_args"]:
                continue

            required = param.default is inspect.Parameter.empty
            default = None if required else param.default

            # the config writes an activation as a block, and has lists for tuples
            if param.name.endswith("activation") and not required:
                default = describe_activation(default)
            elif isinstance(default, tuple):
                default = list(default)

            infos.append(Field(param.name, format_annotation(param.annotation), default, required, helps.get(param.name, "")))

        return infos

    def check_values(self, where: str, values: dict, known_fields: list[Field]) -> list[str]:
        """Check the keys and the simple types of a mapping against its fields.

        Args:
            where: location for the messages, such as train or model.head.
            values: mapping of the config.
            known_fields: fields that the mapping may have.

        Returns:
            Problems found.
        """
        known = {field.name: field for field in known_fields}
        problems = [f"{where}: unknown key {key}" for key in values if key not in known]
        problems += [f"{where}: missing key {field.name}" for field in known_fields if field.required and field.name not in values]

        for key, value in values.items():
            field = known.get(key)

            if field is None:
                continue

            # an activation is a block with its own type and args
            if key.endswith("activation"):
                problems += self.check_block(f"{where}.{key}", value, self.activations)
                continue

            expected = CONFIG["types"].get(field.annotation)

            # bool is an int in python, but not in a config
            wrong_type = expected and (not isinstance(value, expected) or (isinstance(value, bool) and bool not in expected))

            if wrong_type:
                problems.append(f"{where}.{key}: expected {field.annotation}, got {value!r}")
            elif field.annotation.startswith(("list", "tuple")) and not isinstance(value, list):
                problems.append(f"{where}.{key}: expected a list, got {value!r}")

        return problems

    def check_block(self, where: str, block: object, registry: list[type]) -> list[str]:
        """Check a block with a type and args, such as a backbone or a transform.

        Args:
            where: location for the messages, such as model.backbone.
            block: block of the config.
            registry: registered classes that the type must be one of.

        Returns:
            Problems found.
        """
        classes = {cls.__name__: cls for cls in registry}

        if not isinstance(block, dict) or block.get("type") not in classes:
            return [f"{where}: type must be one of {list(classes)}"]

        args = block.get("args") or {}
        fields = self.describe_class(classes[block["type"]])
        problems = self.check_values(where, args, fields)

        # the blocks of transform chains, such as the choices of OneOf
        for field in fields:
            chains = args.get(field.name)

            if field.annotation != CONFIG["chains"] or not isinstance(chains, list):
                continue

            if not chains:
                problems.append(f"{where}.{field.name}: expected one or more transform chains")

            for i, chain in enumerate(chains):
                if not isinstance(chain, list):
                    problems.append(f"{where}.{field.name}[{i}]: expected a list of transforms, got {chain!r}")
                    continue

                for j, inner in enumerate(chain):
                    problems += self.check_block(f"{where}.{field.name}[{i}][{j}]", inner, registry)

        return problems

    def check_stages(self, where: str, stages: object, epochs: object) -> list[str]:
        """Check epoch stages of transforms: their epochs contiguous from 0 to the epochs of the training, and their transforms.

        Args:
            where: location for the messages, such as train.transforms.
            stages: stages of the config, each as {"epochs": [first, end], "transforms": [...]}.
            epochs: number of epochs of the training.

        Returns:
            Problems found.
        """
        if not isinstance(stages, list) or not stages:
            return [f"{where}: expected a list of stages, each as {{epochs: [first, end], transforms: [...]}}"]

        problems = []
        start = 0

        for i, stage in enumerate(stages):
            if not isinstance(stage, dict):
                problems.append(f"{where}[{i}]: expected {{epochs: [first, end], transforms: [...]}}, got {stage!r}")
                continue

            problems += [f"{where}[{i}]: unknown key {key}" for key in stage if key not in ["epochs", "transforms"]]
            span = stage.get("epochs")
            is_span = isinstance(span, list) and len(span) == 2 and all(isinstance(epoch, int) and not isinstance(epoch, bool) for epoch in span)

            if not is_span:
                problems.append(f"{where}[{i}].epochs: expected [first, end], got {span!r}")
            elif span[0] != start or span[1] <= span[0]:
                problems.append(f"{where}[{i}].epochs: expected [{start}, end] with the end after {start}, got {span}")

            if is_span:
                start = span[1]

            for j, block in enumerate(stage.get("transforms") or []):
                problems += self.check_block(f"{where}[{i}].transforms[{j}]", block, self.transforms)

        if start != epochs:
            problems.append(f"{where}: the last stage ends at epoch {start}, expected epochs {epochs}")

        return problems
