from importlib import import_module
from typing import NoReturn
import sys

CONFIG = {
    "commands": {
        "train": "runtools.runs:train",
        "train voc": "tasks.train_benchmark:main",
        "train coco": "tasks.train_benchmark:main",
        "runs": "runtools.runs:runs",
        "schedule": "runtools.schedule:schedule",
        "dataset": "datatools.manager:dataset",
        "predict": "tasks.predict:main",
        "report": "tasks.report:main",
        "onnx export": "onnxtools.export:main",
        "onnx quantize": "onnxtools.quantize:main",
        "onnx verify": "onnxtools.verify:main",
        "onnx inference": "onnxtools.inference:main",
        "devices list": "runtools.devices:main"
    }
}


def exit_with_usage(error: str | None = None) -> NoReturn:
    """Exit with the usage and the list of commands.

    Args:
        error: error message printed first.
    """
    lines = [error, ""] if error else []
    lines += ["usage: mydets <command> [arguments]", "", "commands (run one without arguments to see its usage)"]
    commands = list(CONFIG["commands"])
    lines += [f"{'└─' if i == len(commands) - 1 else '├─'} {command}" for i, command in enumerate(commands)]
    raise SystemExit("\n".join(lines))


def main():
    """Run a command of the project: train, runs, schedule, dataset, predict, report, onnx or devices.

    Usage: mydets <command> [arguments]
    """
    # find the command, which is one or two words
    words = sys.argv[1:3]
    candidates = [" ".join(words[:count]) for count in (2, 1)]
    command = next((c for c in candidates if c in CONFIG["commands"]), None)

    if command is None:
        exit_with_usage(f"unknown command {' '.join(words)}" if words else None)

    # the command sees its own name and its arguments, like a script that was started on its own
    module_name, function_name = CONFIG["commands"][command].split(":")
    sys.argv = [command, *sys.argv[1 + len(command.split()):]]
    run = getattr(import_module(module_name), function_name)

    # the commands raise ValueError for what the user got wrong
    try:
        run()
    except ValueError as error:
        raise SystemExit(f"error: {error}")


if __name__ == "__main__":
    main()
