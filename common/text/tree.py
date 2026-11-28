class Tree:
    """Sections of key and value rows, as a tree of text."""

    def __init__(self, title: str, sections: list[tuple[str, list[tuple[str, str]]]]) -> None:
        """Initialize the tree.

        Args:
            title: first line.
            sections: (section name, rows of (key, value)), with the values of all sections aligned.
        """
        self.title = title
        self.sections = sections

    def __str__(self) -> str:
        """Return the tree as text."""
        width = max(len(key) for _, rows in self.sections for key, _ in rows)
        lines = [self.title, ""]

        for i, (name, rows) in enumerate(self.sections):
            last_section = i == len(self.sections) - 1
            lines.append(f"{'└─' if last_section else '├─'} {name}")

            for j, (key, value) in enumerate(rows):
                branch = "└─" if j == len(rows) - 1 else "├─"
                lines.append(f"{'   ' if last_section else '│  '}{branch} {key.ljust(width)}  {value}")

        return "\n".join(lines)
