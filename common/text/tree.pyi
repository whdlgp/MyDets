class Tree:
    """Sections of key and value rows, as a tree of text."""

    def __init__(self, title: str, sections: list[tuple[str, list[tuple[str, str]]]]) -> None:
        """Initialize the tree.

        Args:
            title: first line.
            sections: (section name, rows of (key, value)), with the values of all sections aligned.
        """
        ...

    def __str__(self) -> str:
        """Return the tree as text."""
        ...
