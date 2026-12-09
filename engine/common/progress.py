from collections.abc import Iterable, Iterator
import sys
import time

BAR_WIDTH = 20
REDRAW_SECONDS = 0.1
LOG_REDRAW_SECONDS = 2


class Progress[T]:
    """Iterate while drawing a one-line progress bar of a fixed width, also in a log file."""

    def __init__(self, iterable: Iterable[T], description: str, enabled: bool = True) -> None:
        """Initialize the progress bar.

        Args:
            iterable: items to iterate, with a length.
            description: text before the bar.
            enabled: draw only when True, as for the main process of a distributed training. Defaults to True.
        """
        self.iterable = iterable
        self.description = description
        self.enabled = enabled
        self.redraw_seconds = REDRAW_SECONDS if sys.stdout.isatty() else LOG_REDRAW_SECONDS
        self.width = 0

    def __iter__(self) -> Iterator[T]:
        """Yield the items, redrawing the bar and erasing it when the iteration ends."""
        total = len(self.iterable)
        start = drawn = time.monotonic()

        try:
            if total:
                self.draw(0, total, start)

            for count, item in enumerate(self.iterable, 1):
                yield item
                now = time.monotonic()

                # the last item is always drawn
                if now - drawn >= self.redraw_seconds or count == total:
                    self.draw(count, total, start)
                    drawn = now
        finally:
            self.erase()

    def draw(self, count: int, total: int, start: float) -> None:
        """Draw the bar over the previous one.

        Args:
            count: number of finished items.
            total: number of items.
            start: start time of the iteration.
        """
        if not self.enabled:
            return

        elapsed = time.monotonic() - start
        rate = count / elapsed if count and elapsed else 0.0
        remaining = clock((total - count) / rate) if rate else "--:--"
        filled = BAR_WIDTH * count // total
        digits = len(str(total))
        line = f"{self.description} [{'█' * filled}{'░' * (BAR_WIDTH - filled)}] {100 * count // total:3d}% {count:{digits}d}/{total} {clock(elapsed)}<{remaining} {rate:5.1f}it/s"
        sys.stdout.write("\r" + line.ljust(self.width))
        sys.stdout.flush()
        self.width = len(line)

    def erase(self) -> None:
        """Erase the bar with spaces, which every terminal understands."""
        if self.enabled and self.width:
            sys.stdout.write("\r" + " " * self.width + "\r")
            sys.stdout.flush()
            self.width = 0


def clock(seconds: float) -> str:
    """Format seconds as MM:SS, where the minutes grow past 99 for an iteration longer than 100 minutes."""
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"
