def start_training(name: str, device: str | None = ...) -> None:
    """Start the training of a config in the background.

    Args:
        name: config name.
        device: device to train on. None for the default of the engine.
    """
    ...


def stop_training(name: str) -> None:
    """Stop a training, which resumes from its last.pt when it starts again.

    Args:
        name: config name.
    """
    ...


def list_trainings() -> None:
    """Print every training with its state, device and progress."""
    ...


def show_log(name: str) -> None:
    """Print the output of a process, and keep printing what it writes until it ends.

    Args:
        name: process name, such as a config name for a training or schedule.<name> for a schedule.
    """
    ...


def save_schedule(name: str, devices: list[str], configs: list[str]) -> None:
    """Create or change a schedule, also while it runs.

    Args:
        name: schedule name.
        devices: devices to train on, one training on each.
        configs: config names in the order they are trained.
    """
    ...


def start_schedule(name: str) -> None:
    """Start a schedule in the background.

    Args:
        name: schedule name.
    """
    ...


def stop_schedule(name: str) -> None:
    """Stop a schedule and the trainings it started.

    Args:
        name: schedule name.
    """
    ...


def list_schedules() -> None:
    """Print every schedule with its devices and the state of each training."""
    ...


def list_devices() -> None:
    """Print the devices of this machine and the process that uses each."""
    ...
