from contextlib import redirect_stdout
from pathlib import Path
from typing import Callable
import io
import re
import subprocess
import sys
import tempfile

from cli import commands
from supervisor.process import CONFIG as PROCESS_CONFIG, Processes, Trainings
from tests.engine.fake_dataset import CONFIG as FAKE_CONFIG, make_dataset
from tests.supervisor.process import CONFIG as TEST_CONFIG, clean_up, info, read_console, wait_for, write_config

CONFIG = {
    "dataset": "fake"
}


def capture(call: Callable[[], None]) -> str:
    """Run a command and return what it printed."""
    output = io.StringIO()

    with redirect_stdout(output):
        call()

    return output.getvalue()


def main():
    """Run every command with real trainings on the cpu, and delete what they made.

    Usage: uv run python -m tests.cli.commands
    """
    data_dir = PROCESS_CONFIG["data_dir"]

    try:
        with tempfile.TemporaryDirectory() as tmp:
            FAKE_CONFIG["images"] = TEST_CONFIG["images"]
            PROCESS_CONFIG["data_dir"] = str(Path(tmp) / "data")
            make_dataset(Path(tmp) / "data" / CONFIG["dataset"])
            run_tests(Path(tmp))
    finally:
        PROCESS_CONFIG["data_dir"] = data_dir
        clean_up()

    print("\nok")


def run_tests(tmp_dir: Path) -> None:
    """Run the commands in order.

    Args:
        tmp_dir: temporary directory with the dataset.
    """
    prefix = TEST_CONFIG["prefix"]
    a, b, long = f"{prefix}_a", f"{prefix}_b", f"{prefix}_long"
    dataset_dir = tmp_dir / "data" / CONFIG["dataset"]
    write_config(a, dataset_dir, 1)
    write_config(b, dataset_dir, 1)
    write_config(long, dataset_dir, 50)

    # devices
    output = capture(commands.list_devices)
    assert re.search(r"cpu\s+free", output)
    print(output)

    # a training from start to end, with its output followed
    assert capture(lambda: commands.start_training(a, "cpu")) == f"Started: {a}\n"
    output = capture(commands.list_trainings)
    assert a in output and "training" in output
    log = capture(lambda: commands.show_log(a))
    assert "Saved:" in log and Trainings().state(a) == "done"
    print(f"log of {a}: {len(log.splitlines())} lines, ending with {log.splitlines()[-1]!r}")
    output = capture(commands.list_trainings)
    assert re.search(r"finished\s+1/1 epochs", output) and re.search(r"best map50_95\s+\d\.\d{3} \(epoch 1\)", output)

    # a long output is followed from its last lines
    many = f"{prefix}_many"
    Processes().start(many, ["-c", "for i in range(100): print(i)"])
    wait_for(lambda: not info(many).running)
    assert capture(lambda: commands.show_log(many)).splitlines() == [str(i) for i in range(70, 100)]

    # the entry points of the engine on the finished training, as processes
    images_dir = dataset_dir / "val" / "images"
    image = next(images_dir.iterdir())
    run_dir = Path(PROCESS_CONFIG["runs_dir"]) / a
    report = capture(lambda: commands.report(a, device="cpu"))
    assert "best map50_95" in report and "ms on cpu" in report and info(f"report.{a}").device == "cpu"
    capture(lambda: commands.predict(a, str(images_dir), num_images=2, score_threshold=0.5, device="cpu"))
    assert list((run_dir / "predict").iterdir()) and info(f"predict.{a}").device == "cpu"
    capture(lambda: commands.export_onnx(a, weights=["best_map.pt"]))
    onnx_path = next((run_dir / "export").glob("*.onnx"))
    capture(lambda: commands.verify_onnx(a, onnx_path.name, str(image)))
    capture(lambda: commands.quantize_onnx(a, onnx_path.name, mode="fp16"))
    output = capture(lambda: commands.run_onnx(a, onnx_path.name, str(image)))
    assert "Traceback" not in "".join(read_console(f"{kind}.{a}") for kind in ["report", "predict", "onnx"])
    print(f"engine: report, predict, onnx export, verify, quantize and inference ran, the inference printed {len(output.splitlines())} lines")

    # the dataset commands on the test dataset, and a download of a dataset name that does not exist
    grid_path = tmp_dir / "grid.jpg"
    output = capture(commands.list_datasets)
    assert re.search(rf"{CONFIG['dataset']}\n.*state +ready\n.*source +no", output) and re.search(r"openimages\n.*state +missing\n.*source +yes", output)
    output = capture(lambda: commands.summarize_dataset(CONFIG["dataset"]))
    print(output)
    assert re.search(rf"val\s+\S+ +images +{TEST_CONFIG['images']['val']}\s", output)
    output = capture(lambda: commands.draw_dataset(CONFIG["dataset"], "val", str(grid_path), num_images=4))
    assert grid_path.is_file() and "Saved:" in output
    assert capture(lambda: commands.download_dataset(f"{prefix}_none")) == f"Started: dataset.download.{prefix}_none\n"
    assert info(f"dataset.download.{prefix}_none").command[-2:] == ["--data-dir", PROCESS_CONFIG["data_dir"]]
    output = capture(lambda: commands.show_download(f"{prefix}_none"))
    assert "invalid choice" in output
    print(f"dataset: summary and draw ran, a download of {prefix}_none printed {output.strip().splitlines()[-1]!r}")

    for name in [f"dataset.summary.{CONFIG['dataset']}", f"dataset.draw.{CONFIG['dataset']}"]:
        Processes().stop(name)
        (Path(PROCESS_CONFIG["processes_dir"]) / f"{name}.log").unlink()

    # the progress of a running training, and stop
    capture(lambda: commands.start_training(long, "cpu"))
    wait_for(lambda: "progress" in capture(commands.list_trainings))
    output = capture(commands.list_trainings)
    print(output)
    assert re.search(r"progress\s+(TRAIN|EVALUATE|RECORD) epoch \d+/50", output)
    assert capture(lambda: commands.stop_training(long)) == f"Stopped: {long}\n"
    assert Trainings().state(long) in ("stopped", "new")

    # a schedule from save to end
    schedule = f"{prefix}_night"
    assert capture(lambda: commands.save_schedule(schedule, ["cpu"], [b])) == f"Saved: {schedule}\n"
    assert capture(lambda: commands.start_schedule(schedule)) == f"Started: {schedule}\n"
    log = capture(lambda: commands.show_log(f"schedule.{schedule}"))
    assert log.splitlines() == [f"{b}: started on cpu", f"{b}: done", "Finished."]
    output = capture(commands.list_schedules)
    assert f"{schedule} (stopped)" in output and f"{b}" in output
    print(output)

    # stop a schedule that ended, which only removes its state file
    assert capture(lambda: commands.stop_schedule(schedule)) == f"Stopped: {schedule}\n"

    # delete a schedule and a training
    assert capture(lambda: commands.delete_schedule(schedule)) == f"Deleted: {schedule}\n"
    assert schedule not in capture(commands.list_schedules)
    assert capture(lambda: commands.delete_training(b)) == f"Deleted: {b}\n"
    assert not (Path(PROCESS_CONFIG["runs_dir"]) / b).exists()

    # refused requests raise ValueError, and the command line prints only the message
    for call in [lambda: commands.start_training(a, "cpu"), lambda: commands.stop_training(f"{prefix}_none"), lambda: commands.show_log(f"{prefix}_none"), lambda: commands.start_schedule(f"{prefix}_none"), lambda: commands.report(f"{prefix}_none"), lambda: commands.summarize_dataset(f"{prefix}_none"), lambda: commands.run_onnx(a, "none.onnx", str(image)), lambda: commands.run_onnx(a, str(onnx_path), str(image)), lambda: commands.export_onnx(a, weights=["none.pt"])]:
        try:
            call()
            raise AssertionError("a wrong request was accepted")
        except ValueError as error:
            print(f"refused: {error}")

    result = subprocess.run([sys.executable, "-m", "cli", "train", "stop", f"{prefix}_none"], capture_output=True, text=True)
    assert result.returncode == 1 and result.stderr.strip() == f"no process {prefix}_none" and "Traceback" not in result.stderr
    print(f"command line: exit code {result.returncode}, {result.stderr.strip()!r}")


if __name__ == "__main__":
    main()
