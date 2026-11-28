from dataclasses import MISSING, fields
from pathlib import Path

from ruamel.yaml import YAML


class Reader:
    """Read a config file and turn its sections into settings."""

    def __init__(self, path: Path) -> None:
        """Read the config file into plain dicts and lists.

        Args:
            path: config file.
        """
        self.config = YAML(typ="safe").load(Path(path).read_text(encoding="utf-8"))

    def settings[T](self, cls: type[T], section: str) -> T:
        """Read a config section into its settings class, failing on unknown and missing keys.

        Args:
            cls: settings class of the section.
            section: name of the section.

        Returns:
            Settings of the section.
        """
        values = self.config.get(section) or {}
        known = [f.name for f in fields(cls)]
        unknown = [key for key in values if key not in known]
        missing = [f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING and f.name not in values]

        if unknown:
            raise SystemExit(f"unknown keys in the {section} section: {unknown}, expected some of {known}")

        if missing:
            raise SystemExit(f"missing keys in the {section} section: {missing}")

        return cls(**values)
