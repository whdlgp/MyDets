from pathlib import Path
import tempfile

from engine.common.reader import Reader
from engine.common.settings import CommonSettings, PredictSettings, TrainSettings

CONFIG_TEXT = """common:
  image_size: [320, 320]

train:
  dataset_dir: data/voc
  transforms: [{type: Resize, args: {width: 320, height: 320}}]
  val_transforms: []
  epochs: 50

model:
  backbone: {type: TimmBackbone}
"""


def get_error(reader: Reader, cls: type, section: str) -> str:
    """Return the message of the SystemExit that reading the section raises."""
    try:
        reader.settings(cls, section)
    except SystemExit as error:
        return str(error)

    raise AssertionError(f"reading {section} did not fail")


def main():
    """Show how a config file is read into settings, with the defaults and the errors.

    Usage: python -m tests.engine.common.reader
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.yaml"
        path.write_text(CONFIG_TEXT, encoding="utf-8")
        reader = Reader(path)

        print(f"config.yaml\n{CONFIG_TEXT}")

        # sections with a settings class
        common = reader.settings(CommonSettings, "common")
        train = reader.settings(TrainSettings, "train")
        print(f"reader.settings(CommonSettings, 'common')\n{common}\n")
        print(f"reader.settings(TrainSettings, 'train')\n{train}\n")
        assert common.image_size == [320, 320] and common.mean == [0.485, 0.456, 0.406]
        assert train.epochs == 50 and train.batch_size == 16

        # a section without a settings class
        print(f"reader.config['model']\n{reader.config['model']}\n")
        assert reader.config["model"]["backbone"]["type"] == "TimmBackbone"

        # a section that is missing, and a key that is unknown
        error = get_error(reader, PredictSettings, "predict")
        print(f"reader.settings(PredictSettings, 'predict'), no predict section\n{error}\n")
        assert "missing keys" in error

        reader.config["train"]["epoch"] = 10
        error = get_error(reader, TrainSettings, "train")
        print(f"reader.settings(TrainSettings, 'train'), with the typo key 'epoch'\n{error}")
        assert "unknown keys" in error


if __name__ == "__main__":
    main()
