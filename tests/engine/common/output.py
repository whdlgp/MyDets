from pathlib import Path

from engine.common.output import OutputDirectory


def main():
    """Print the paths of an output directory and check each one is the right name inside it.

    Usage: uv run python -m tests.engine.common.output
    """
    output = OutputDirectory(Path("runs") / "model")

    for name in ["path", "config", "names", "last", "best_loss", "best_map", "predict", "export"]:
        print(f"{name:10s} {getattr(output, name).as_posix()}")

    assert output.path == Path("runs/model")
    assert output.config == Path("runs/model/config.yaml")
    assert output.names == Path("runs/model/names.txt")
    assert output.last == Path("runs/model/last.pt")
    assert output.best_loss == Path("runs/model/best_loss.pt")
    assert output.best_map == Path("runs/model/best_map.pt")
    assert output.predict == Path("runs/model/predict")
    assert output.export == Path("runs/model/export")

    print("\nok")


if __name__ == "__main__":
    main()
