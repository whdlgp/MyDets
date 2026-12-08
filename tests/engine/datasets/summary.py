from pathlib import Path
import re
import tempfile

from engine.datasets.summary import summarize_dataset
from tests.engine.fake_dataset import CONFIG as FAKE_CONFIG, make_dataset


def main():
    """Print the summary of a fake dataset, check its counts, and check the refused datasets.

    Usage: uv run python -m tests.engine.datasets.summary
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "fake"
        make_dataset(root)

        # a label file missing in train
        (root / "train" / "labels" / "0001.txt").unlink()
        text = summarize_dataset(root)
        print(text)

        # the classes of names.txt, and the image and label files of every split
        assert re.search(rf"names\.txt +{len(FAKE_CONFIG['classes'])}\n", text)
        assert re.search(r"train\n.*images +50\n.*labels +49\n", text)
        assert re.search(r"val\n.*images +50\n.*labels +50", text)

        # a dataset without names.txt or without splits is refused with a message
        (root / "names.txt").rename(root / "names.bak")

        try:
            summarize_dataset(root)
        except ValueError as error:
            print(f"\nno names.txt -> ValueError: {error}")
            assert "names.txt" in str(error)
        else:
            raise AssertionError("a dataset without names.txt must raise ValueError")

        empty = Path(tmp) / "empty"
        empty.mkdir()
        (empty / "names.txt").write_text("a\n")

        try:
            summarize_dataset(empty)
        except ValueError as error:
            print(f"no splits -> ValueError: {error}")
        else:
            raise AssertionError("a dataset without splits must raise ValueError")

    print("\nok")


if __name__ == "__main__":
    main()
