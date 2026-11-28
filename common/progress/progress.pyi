from collections.abc import Iterable, Iterator


class Progress[T]:
    """Iterate while drawing a one-line progress bar of a fixed width."""

    def __init__(self, iterable: Iterable[T], description: str, enabled: bool = ...) -> None:
        """Initialize the progress bar.

        Args:
            iterable: items to iterate, with a length.
            description: text before the bar.
            enabled: draw only when True and the output is a terminal, as for the main process of a distributed training. Defaults to True.
        """
        ...

    def __iter__(self) -> Iterator[T]:
        """Yield the items, redrawing the bar and erasing it when the iteration ends."""
        ...
