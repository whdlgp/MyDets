from contextlib import redirect_stdout
import io
import time

from engine.common.progress import BAR_WIDTH, Progress


class Terminal(io.StringIO):
    """Text output that says it is a terminal."""

    def isatty(self) -> bool:
        return True


def main():
    """Draw real bars on this terminal, then check the frames drawn on a fake terminal.

    Usage: uv run python -m tests.engine.common.progress
    """
    # a bar on this terminal, which runs and disappears
    print("1. a bar of 40 steps that runs for 3 seconds, then disappears")

    for _ in Progress(range(40), "live demo", True):
        time.sleep(0.075)

    print("   the bar is gone\n")

    # a slowing loop, so the rate and the time left change
    print("2. a bar that slows down, with the time left changing")

    for i in Progress(range(30), "slowing down", True):
        time.sleep(0.02 + 0.006 * i)

    print("   the bar is gone\n")

    # an error in the loop still erases the bar
    print("3. a bar that stops at step 15 with an error")

    try:
        for i in Progress(range(30), "error at 15", True):
            time.sleep(0.1)

            if i == 14:
                raise ValueError("stopped on purpose")
    except ValueError as error:
        print(f"   the bar is gone and the error comes through: {error}\n")

    # the frames on a fake terminal
    terminal = Terminal()

    with redirect_stdout(terminal):
        items = [item for item in Progress(["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"], "epoch 3/100 train", True) if time.sleep(0.12) is None]

    frames = terminal.getvalue().split("\r")[1:]
    print(f"4. frames drawn on a fake terminal: {len(frames)}")

    for frame in frames[:2] + frames[-3:]:
        print(f"   {frame!a}")

    drawn = frames[:-2]
    print(f"   widths of the {len(drawn)} drawn frames: {sorted({len(f) for f in drawn})}, bar width {BAR_WIDTH}")
    assert items == list("abcdefghijkl")
    assert len({len(f) for f in drawn}) == 1 and drawn[0].count("░") == BAR_WIDTH and "0%" in drawn[0] and " 0/12" in drawn[0]
    assert "100%" in drawn[-1] and "12/12" in drawn[-1] and "█" * BAR_WIDTH in drawn[-1] and "░" not in drawn[-1]
    assert frames[-2].strip() == "" and len(frames[-2]) == len(drawn[-1]) and frames[-1] == ""

    # a log file gets fewer frames
    log = io.StringIO()

    with redirect_stdout(log):
        items = [item for item in Progress(list(range(12)), "epoch 3/100 train", True) if time.sleep(0.12) is None]

    frames = log.getvalue().split("\r")[1:]
    print(f"5. frames drawn in a log file: {len(frames)}, {[frame.strip()[:24] for frame in frames]}")
    assert items == list(range(12)) and len(frames) == 4
    assert " 0/12" in frames[0] and "12/12" in frames[1] and frames[2].strip() == "" and frames[3] == ""

    # nothing is drawn when disabled or when there is nothing to iterate
    for name, make in [("disabled", lambda: (Terminal(), False, [1, 2, 3])), ("disabled in a log file", lambda: (io.StringIO(), False, [1, 2, 3])), ("empty", lambda: (Terminal(), True, []))]:
        output, enabled, data = make()

        with redirect_stdout(output):
            result = list(Progress(data, "quiet", enabled))

        print(f"6. {name}: items {result}, drawn {output.getvalue()!r}")
        assert result == data and output.getvalue() == ""


if __name__ == "__main__":
    main()
