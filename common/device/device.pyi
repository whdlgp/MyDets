import torch


class Device:
    """Device that training and prediction run on, with the settings that differ between devices."""

    torch_device: torch.device
    pin_memory: bool
    amp_dtype: torch.dtype | None

    def __init__(self, name: str | None = ..., amp: bool = ..., benchmark: bool = ...) -> None:
        """Select the device and set up its mixed precision and cudnn.

        Args:
            name: torch device such as cuda, cuda:1 or cpu, None for cuda when available and cpu otherwise.
            amp: bfloat16 mixed precision on cuda, off when the gpu has no bfloat16. Defaults to False.
            benchmark: let cudnn pick the fastest conv for each input size, for training with few input sizes. Defaults to False.
        """
        ...

    def autocast(self) -> torch.autocast:
        """Return the mixed precision context of the device, which does nothing when AMP is off."""
        ...

    def state(self) -> dict:
        """Return the random state of the gpu, to save in a checkpoint."""
        ...

    def restore(self, state: dict) -> None:
        """Restore a state from state(), skipping the parts that do not apply to this device."""
        ...

    @staticmethod
    def list_devices() -> list[tuple[str, str]]:
        """List the available devices as (name, description), the cuda devices first and then the cpu."""
        ...
