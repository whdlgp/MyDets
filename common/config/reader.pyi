from pathlib import Path


class Reader:
    """Read a config file and turn its sections into settings."""

    config: dict

    def __init__(self, path: Path) -> None:
        """Read the config file into plain dicts and lists.

        Args:
            path: config file.
        """
        ...

    def settings[T](self, cls: type[T], section: str) -> T:
        """Read a config section into its settings class, failing on unknown and missing keys.

        Args:
            cls: settings class of the section.
            section: name of the section.

        Returns:
            Settings of the section.
        """
        ...
