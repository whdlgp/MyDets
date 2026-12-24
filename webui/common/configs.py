from pathlib import Path
import re

from ruamel.yaml import YAML, YAMLError

from supervisor.process import CONFIG as PROCESS_CONFIG, Datasets, Trainings, find_config
from webui.common.schema import CONFIG as SCHEMA_CONFIG, Schema

CONFIG = {
    "name_pattern": r"[A-Za-z0-9_-]+"
}


def list_configs() -> list[str]:
    """List the names of the presets and the user configs, by name."""
    folders = [Path(PROCESS_CONFIG["configs_dir"]), Path(PROCESS_CONFIG["user_configs_dir"])]
    return sorted({path.stem for folder in folders for path in folder.glob("*.yaml")})


def read_config(name: str) -> str:
    """Return the text of a config, refusing a missing one."""
    return find_config(name).read_text(encoding="utf-8")


def is_editable(name: str) -> bool:
    """Tell whether a config can still be changed, which only a user config can until it has been trained."""
    return find_config(name).parent == Path(PROCESS_CONFIG["user_configs_dir"]) and Trainings().state(name) == "new"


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
            if (section, key) in SCHEMA_CONFIG["stage_lists"]:
                problems += schema.check_stages(f"{section}.{key}", values[key], values.get("epochs", schema.default(section, "epochs")))
                continue

            for i, block in enumerate(values[key] or []):
                problems += schema.check_block(f"{section}.{key}[{i}]", block, schema.transforms)

    return problems


def save_config(name: str, text: str, new: bool) -> None:
    """Write a user config, refusing to overwrite with a new one and to change a preset or one that has been trained.

    Args:
        name: config name, with letters, digits, underscores and hyphens.
        text: yaml text of the config.
        new: whether the config is a new one, which must not exist yet.
    """
    if not re.fullmatch(CONFIG["name_pattern"], name):
        raise ValueError(f"invalid name {name!r}, expected letters, digits, underscores and hyphens")

    # a name is either a preset or a user config, since its training is runs/<name>
    exists = name in list_configs()

    if new and exists:
        raise ValueError(f"{name} already exists")

    # presets and trained configs are not changed, so they are copied to a new config instead
    if exists and not is_editable(name):
        raise ValueError(f"{name} is a preset or has been trained, copy it to a new config instead")

    try:
        YAML(typ="safe").load(text)
    except YAMLError as error:
        raise ValueError(f"not valid yaml: {error}")

    path = Path(PROCESS_CONFIG["user_configs_dir"]) / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def delete_config(name: str) -> None:
    """Delete a user config, refusing a preset and one that is training.

    Args:
        name: config name.
    """
    path = find_config(name)

    if path.parent != Path(PROCESS_CONFIG["user_configs_dir"]):
        raise ValueError(f"{name} is a preset, only a user config can be deleted")

    if Trainings().state(name) == "training":
        raise ValueError(f"{name} is training")

    path.unlink()


def list_dataset_dirs() -> list[str]:
    """List the datasets in the data directory that have a names.txt."""
    return [info.path.as_posix() for info in Datasets().list() if (info.path / "names.txt").is_file()]


def list_weight_files() -> list[str]:
    """List the best weights of the trainings, to start a new training from."""
    return sorted(path.as_posix() for path in Path(PROCESS_CONFIG["runs_dir"]).glob("*/best_*.pt"))
