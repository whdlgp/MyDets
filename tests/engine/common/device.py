import torch

from engine.common.device import Device


def get_error(name: str) -> str:
    """Return the message of the SystemExit that selecting the device raises."""
    try:
        Device(name)
    except SystemExit as error:
        return str(error)

    raise AssertionError(f"selecting {name} did not fail")


def main():
    """Show how a device is selected, with its mixed precision, state and errors.

    Usage: uv run python -m tests.engine.common.device
    """
    # selection, None picks cuda when it is available
    default = Device()
    cpu = Device("cpu", amp=True)
    print(f"Device() -> {default.torch_device}")
    print(f"Device('cpu', amp=True) -> torch_device={cpu.torch_device}, pin_memory={cpu.pin_memory}, amp_dtype={cpu.amp_dtype}\n")
    assert default.torch_device.type == ("cuda" if torch.cuda.is_available() else "cpu")
    assert cpu.torch_device.type == "cpu" and not cpu.pin_memory and cpu.amp_dtype is None

    # autocast does nothing without amp
    with cpu.autocast():
        product = torch.ones(2, 2) @ torch.ones(2, 2)

    print(f"matmul inside cpu.autocast() -> dtype {product.dtype}\n")
    assert product.dtype == torch.float32

    # the state of a cpu device has no gpu random state, and a gpu one is skipped on cpu
    print(f"cpu.state() -> {cpu.state()}")
    cpu.restore({"random": torch.get_rng_state()})
    cpu.restore(cpu.state())
    print("cpu.restore() with a gpu random state -> skipped\n")
    assert cpu.state() == {"random": None}

    # errors
    for name in ["tpu", "cuda:99"]:
        error = get_error(name)
        print(f"Device('{name}')\n{error}\n")

        if torch.cuda.is_available() or name == "tpu":
            assert "unknown device" in error or "not available" in error

    print(f"Device.list_devices() -> {Device.list_devices()}")
    assert Device.list_devices()[-1] == ("cpu", "CPU")

    # the gpu part, only on a machine with cuda
    if torch.cuda.is_available():
        gpu = Device("cuda", amp=True)
        state = gpu.state()
        first = torch.rand(3, device=gpu.torch_device)
        gpu.restore(state)
        second = torch.rand(3, device=gpu.torch_device)
        print(f"\nDevice('cuda', amp=True) -> amp_dtype={gpu.amp_dtype}, pin_memory={gpu.pin_memory}")
        print(f"gpu random after restore() -> {first.tolist()} == {second.tolist()}")
        assert gpu.pin_memory and torch.equal(first, second)


if __name__ == "__main__":
    main()
