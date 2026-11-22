from shared.device import Device


def default_device() -> str:
    """Return the first cuda device when there is one and cpu otherwise, as cuda:0 or cpu."""
    return Device.list_devices()[0][0]


def main():
    """List the available devices, one per line as the name and the description separated by a tab."""
    for name, description in Device.list_devices():
        print(f"{name}\t{description}")


if __name__ == "__main__":
    main()
