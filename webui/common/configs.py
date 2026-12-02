from pathlib import Path
import re

from ruamel.yaml import YAML, YAMLError

from supervisor.process import CONFIG as PROCESS_CONFIG, Trainings
from webui.common.schema import CONFIG as SCHEMA_CONFIG, Schema

CONFIG = {
    "name_pattern": r"[A-Za-z0-9_-]+"
}


def config_path(name: str) -> Path:
    """Return the file of a config."""
    return Path(PROCESS_CONFIG["configs_dir"]) / f"{name}.yaml"


def list_configs() -> list[str]:
    """List the config names, by name."""
    return sorted(path.stem for path in Path(PROCESS_CONFIG["configs_dir"]).glob("*.yaml"))


def read_config(name: str) -> str:
    """Return the text of a config, refusing a missing one."""
    path = config_path(name)

    if Path(name).name != name or not path.exists():
        raise ValueError(f"no config {name} in {PROCESS_CONFIG['configs_dir']}")

    return path.read_text(encoding="utf-8")


def is_editable(name: str) -> bool:
    """Tell whether a config can still be changed, which it can not once it has been trained."""
    return Trainings().state(name) == "new"


def summarize(text: str) -> str:
    """Describe a config in one line: its model, its dataset and its epochs."""
    try:
        config = YAML(typ="safe").load(text) or {}
        model = " · ".join(str(config["model"][part]["type"]) for part in SCHEMA_CONFIG["model_parts"])
        return f"{model} · {config['train']['dataset_dir']} · {config['train']['epochs']} epochs"
    except (YAMLError, KeyError, TypeError):
        return "unreadable config"


def check_config(config: object) -> list[str]:
    """Check a config against the engine: sections, keys, simple types, model types and transform types.

    Args:
        config: config read from yaml.

    Returns:
        Problems found, empty when the engine can read the config.
    """
    if not isinstance(config, dict):
        return ["the config is not a mapping"]

    schema = Schema()
    problems = [f"missing section {section}" for section in ["common", "model", "train", "predict"] if section not in config]

    for section in schema.settings:
        if isinstance(config.get(section), dict):
            problems += schema.check_values(section, config[section], schema.describe_settings(section))

    for part in SCHEMA_CONFIG["model_parts"]:
        block = (config.get("model") or {}).get(part)
        problems += schema.check_block(f"model.{part}", block, schema.modules[part])

    for section in schema.settings:
        values = config.get(section) or {}

        for key in [key for key in values if key.endswith("transforms")]:
            for i, block in enumerate(values[key] or []):
                problems += schema.check_block(f"{section}.{key}[{i}]", block, schema.transforms)

    return problems


def save_config(name: str, text: str, new: bool) -> None:
    """Write a config, refusing to overwrite with a new one and to change one that has been trained.

    Args:
        name: config name, with letters, digits, underscores and hyphens.
        text: yaml text of the config.
        new: whether the config is a new one, which must not exist yet.
    """
    if not re.fullmatch(CONFIG["name_pattern"], name):
        raise ValueError(f"invalid name {name!r}, expected letters, digits, underscores and hyphens")

    exists = config_path(name).exists()

    if new and exists:
        raise ValueError(f"{name} already exists")

    # a trained config is not changed, so a new training needs a new config
    if exists and not is_editable(name):
        raise ValueError(f"{name} has been trained, copy it to a new config instead")

    try:
        YAML(typ="safe").load(text)
    except YAMLError as error:
        raise ValueError(f"not valid yaml: {error}")

    config_path(name).write_text(text, encoding="utf-8")


def list_dataset_dirs() -> list[str]:
    """List the datasets under data/, each a folder with a names.txt."""
    return sorted(path.parent.as_posix() for path in Path("data").glob("*/names.txt"))


def list_weight_files() -> list[str]:
    """List the best weights of the trainings, to start a new training from."""
    return sorted(path.as_posix() for path in Path(PROCESS_CONFIG["runs_dir"]).glob("*/best_*.pt"))
