from pathlib import Path
import tempfile
import time

from supervisor.process import CONFIG as PROCESS_CONFIG, Devices, Processes, Trainings
from supervisor.schedule import ScheduleInfo, Schedules
from tests.engine.fake_dataset import CONFIG as FAKE_CONFIG, make_dataset
from tests.supervisor.process import CONFIG as TEST_CONFIG, clean_up, info, read_console, wait_for, write_config


def main():
    """Run the schedule tests with real trainings on the cpu, and delete what they made.

    Usage: uv run python -m tests.supervisor.schedule
    """
    try:
        with tempfile.TemporaryDirectory() as tmp:
            FAKE_CONFIG["images"] = TEST_CONFIG["images"]
            make_dataset(Path(tmp) / "data")
            run_tests(Path(tmp))
    finally:
        clean_up()

    assert not [i for i in Processes().list() if TEST_CONFIG["prefix"] in i.name]
    print("\nok")


def run_tests(tmp_dir: Path) -> None:
    """Run the tests in order, on the cpu one schedule at a time.

    Args:
        tmp_dir: temporary directory with the dataset.
    """
    prefix = TEST_CONFIG["prefix"]
    schedules = Schedules()
    trainings = Trainings()

    def make(*suffixes: str, broken: bool = False, epochs: int = 1) -> list[str]:
        """Write configs named prefix_suffix and return their names."""
        names = [f"{prefix}_{s}" for s in suffixes]

        for name in names:
            write_config(name, tmp_dir / ("missing" if broken else "data"), epochs)

        return names

    def schedule(name: str) -> ScheduleInfo:
        """Return the ScheduleInfo of a schedule of this test."""
        return next(s for s in schedules.list() if s.name == f"{prefix}_{name}")

    def ended(name: str) -> bool:
        """Tell whether the process of a schedule of this test ended."""
        return not info(f"schedule.{prefix}_{name}").running

    def console(name: str) -> str:
        """Read the output of a schedule of this test."""
        return read_console(f"schedule.{prefix}_{name}")

    # refused requests
    a, b = make("a", "b")
    s = f"{prefix}_s"
    refused = [
        lambda: schedules.save("a.b", ["cpu"], [a]),
        lambda: schedules.save(s, [], [a]),
        lambda: schedules.save(s, ["cpu", "cpu"], [a]),
        lambda: schedules.save(s, ["cpu"], []),
        lambda: schedules.save(s, ["cpu"], [a, a]),
        lambda: schedules.save(s, ["cpu"], [f"{prefix}_nothing"]),
        lambda: schedules.start(s),
        lambda: schedules.stop(s)
    ]

    for call in refused:
        try:
            call()
            raise AssertionError("a wrong request was accepted")
        except ValueError as error:
            print(f"refused: {error}")

    assert not list(Path(PROCESS_CONFIG["schedules_dir"]).glob(f"{prefix}*"))

    # the trainings run one after another on one device
    schedules.save(f"{prefix}_order", ["cpu"], [a, b])
    assert schedule("order").states == ["new", "new"] and not schedule("order").running
    schedules.start(f"{prefix}_order")
    assert schedule("order").running

    for call in [schedules.start, schedules.delete]:
        try:
            call(f"{prefix}_order")
            raise AssertionError("a running schedule was started again or deleted")
        except ValueError as error:
            print(f"refused: {error}")

    most_training = 0

    while not ended("order"):
        most_training = max(most_training, schedule("order").states.count("training"))
        time.sleep(0.2)

    assert most_training == 1 and schedule("order").states == ["done", "done"]
    assert console("order").splitlines() == [f"{a}: started on cpu", f"{a}: done", f"{b}: started on cpu", f"{b}: done", "Finished."]
    print(f"order:\n{console('order')}")

    # delete refuses a missing schedule and a path, and removes only the schedule with its process files
    for name in [f"{prefix}_nothing", f"../schedules/{prefix}_order"]:
        try:
            schedules.delete(name)
            raise AssertionError(f"{name} was deleted")
        except ValueError as error:
            print(f"refused: {error}")

    schedules.delete(f"{prefix}_order")
    assert not list(Path(PROCESS_CONFIG["schedules_dir"]).glob(f"{prefix}_order*")) and not list(Processes().root.glob(f"schedule.{prefix}_order*"))
    assert trainings.state(a) == trainings.state(b) == "done"
    print("delete: the schedule and its process files are gone, the trainings stay")

    # a training of a running schedule can not be stopped alone, and stopping the schedule resumes it later
    c, d = make("c", epochs=50) + make("d")
    schedules.save(f"{prefix}_resume", ["cpu"], [c, d])
    schedules.start(f"{prefix}_resume")
    wait_for(lambda: (Path(PROCESS_CONFIG["runs_dir"]) / c / "last.pt").exists())

    try:
        trainings.stop(c)
        raise AssertionError("a training of a running schedule was stopped")
    except ValueError as error:
        print(f"refused: {error}")

    schedules.stop(f"{prefix}_resume")
    assert not schedule("resume").running and schedule("resume").states == ["stopped", "new"]
    assert not [i for i in Processes().list() if i.running and prefix in i.name]
    schedules.start(f"{prefix}_resume")
    wait_for(lambda: schedule("resume").states[0] == "training")
    assert console("resume").splitlines()[-1] == f"{c}: started on cpu"
    schedules.stop(f"{prefix}_resume")
    print("resume: the stopped training starts first again")

    # a failed training is skipped, and a config added while running is trained
    (broken,) = make("broken", broken=True)
    e, f = make("e", "f")
    schedules.save(f"{prefix}_skip", ["cpu"], [broken, e])
    schedules.start(f"{prefix}_skip")
    wait_for(lambda: schedule("skip").states[0] == "failed")
    schedules.save(f"{prefix}_skip", ["cpu"], [broken, e, f])
    wait_for(lambda: ended("skip"))
    assert schedule("skip").states == ["failed", "done", "done"] and console("skip").count(f"{broken}: started") == 1
    assert console("skip").rstrip().endswith("Finished.")
    print(f"skip:\n{console('skip')}")

    # a finished schedule starts nothing when it starts again
    schedules.start(f"{prefix}_skip")
    wait_for(lambda: ended("skip"))
    assert console("skip").rstrip().endswith("Finished.\nFinished.")
    print(f"list: {[(s.name, s.running, s.states) for s in schedules.list() if s.name.startswith(prefix)]}")

    # two gpus train two configs at the same time, one on each
    gpus = [device for device in Devices().available() if device.startswith("cuda")][:2]

    if len(gpus) < 2:
        print("gpu: skipped, fewer than two gpus")
        return

    g, h = make("g", "h", epochs=3)
    schedules.save(f"{prefix}_gpu", gpus, [g, h])
    schedules.start(f"{prefix}_gpu")
    most_training = 0

    while not ended("gpu"):
        most_training = max(most_training, schedule("gpu").states.count("training"))
        time.sleep(0.2)

    assert most_training == 2 and schedule("gpu").states == ["done", "done"]
    assert {line for line in console("gpu").splitlines() if "started" in line} == {f"{g}: started on {gpus[0]}", f"{h}: started on {gpus[1]}"}
    print(f"gpu:\n{console('gpu')}")


if __name__ == "__main__":
    main()
