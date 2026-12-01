import argparse

from . import commands


def main():
    """Manage the trainings and the schedules from the command line.

    Usage: uv run -m cli <train|schedule|devices> ...
    """
    # read the arguments
    parser = argparse.ArgumentParser(prog="uv run -m cli", description="Manage the trainings and the schedules.")
    groups = parser.add_subparsers(dest="group", required=True)

    train = groups.add_parser("train", help="trainings of the configs").add_subparsers(dest="action", required=True)
    start = train.add_parser("start", help="start a training in the background")
    start.add_argument("name", help="config name, such as a for configs/a.yaml")
    start.add_argument("--device", help="device such as cuda:0 or cpu, the default of the engine when not given")
    train.add_parser("stop", help="stop a training").add_argument("name", help="config name")
    train.add_parser("list", help="list the trainings")
    train.add_parser("log", help="print the output of a process and follow it").add_argument("name", help="config name, or schedule.<name>")

    schedule = groups.add_parser("schedule", help="schedules that train configs one after another").add_subparsers(dest="action", required=True)
    save = schedule.add_parser("save", help="create or change a schedule")
    save.add_argument("name", help="schedule name")
    save.add_argument("--devices", nargs="+", required=True, help="devices to train on, such as cuda:0 cuda:1")
    save.add_argument("--configs", nargs="+", required=True, help="config names in the order they are trained")
    schedule.add_parser("start", help="start a schedule in the background").add_argument("name", help="schedule name")
    schedule.add_parser("stop", help="stop a schedule and its trainings").add_argument("name", help="schedule name")
    schedule.add_parser("list", help="list the schedules")

    groups.add_parser("devices", help="list the devices and their use")
    args = parser.parse_args()

    # run the command
    calls = {
        ("train", "start"): lambda: commands.start_training(args.name, args.device),
        ("train", "stop"): lambda: commands.stop_training(args.name),
        ("train", "list"): commands.list_trainings,
        ("train", "log"): lambda: commands.show_log(args.name),
        ("schedule", "save"): lambda: commands.save_schedule(args.name, args.devices, args.configs),
        ("schedule", "start"): lambda: commands.start_schedule(args.name),
        ("schedule", "stop"): lambda: commands.stop_schedule(args.name),
        ("schedule", "list"): commands.list_schedules,
        ("devices", None): commands.list_devices
    }

    # a refused request is shown as its message, without a traceback
    try:
        calls[(args.group, getattr(args, "action", None))]()
    except ValueError as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
