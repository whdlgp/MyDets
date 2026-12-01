from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn

from engine.common.checkpoint import Checkpoint


def make_model(classes: int) -> nn.Sequential:
    """Return a small model with a shared first layer and a last layer sized by the classes."""
    return nn.Sequential(nn.Linear(4, 8), nn.Linear(8, classes))


def main():
    """Show how weights and checkpoints are saved, loaded and applied to a model.

    Usage: uv run python -m tests.engine.common.checkpoint
    """
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)

        # save and load nested values
        checkpoint = Checkpoint(directory / "last.pt")
        value = {"weights": {"a": torch.arange(3.0)}, "list": [torch.ones(2)], "tuple": (torch.zeros(1), 5), "epoch": 7}
        checkpoint.save(value)
        loaded = checkpoint.load()
        print(f"saved {value}")
        print(f"loaded {loaded}\n")
        assert torch.equal(loaded["weights"]["a"], value["weights"]["a"]) and loaded["tuple"][1] == 5 and loaded["epoch"] == 7
        assert isinstance(loaded["tuple"], tuple) and isinstance(loaded["list"], list)

        # a checkpoint with a numpy random state needs weights_only=False
        Checkpoint(directory / "random.pt").save({"numpy": np.random.get_state()})

        try:
            Checkpoint(directory / "random.pt").load()
        except Exception as error:
            print(f"load() of a numpy random state -> {type(error).__name__}: {str(error).split(". ")[0]}")
        else:
            raise AssertionError("weights_only=True accepted a numpy random state")

        state = Checkpoint(directory / "random.pt").load(weights_only=False)
        print(f"load(weights_only=False) -> {list(state)}\n")
        assert list(state) == ["numpy"]

        # apply the layers that fit, here the last layer has another number of classes
        source, target = make_model(3), make_model(5)
        before = {name: value.clone() for name, value in target.state_dict().items()}
        Checkpoint(directory / "weights.pt").save(source.state_dict())
        Checkpoint(directory / "weights.pt").apply(target)

        for name, value in target.state_dict().items():
            same_as_source = name in source.state_dict() and value.shape == source.state_dict()[name].shape and torch.equal(value, source.state_dict()[name])
            print(f"{name}: shape {tuple(value.shape)}, {'from the file' if same_as_source else 'kept' if torch.equal(value, before[name]) else 'changed'}")

        assert torch.equal(target[0].weight, source[0].weight) and torch.equal(target[1].weight, before["1.weight"])
        print()

        # errors
        for name, action in [("no file", lambda: Checkpoint(directory / "none.pt").apply(target)), ("no layer fits", None)]:
            if action is None:
                Checkpoint(directory / "other.pt").save(nn.Linear(3, 3).state_dict())
                action = lambda: Checkpoint(directory / "other.pt").apply(target)

            try:
                action()
            except ValueError as error:
                print(f"apply(), {name} -> {error}".replace(str(directory), "<dir>"))
            else:
                raise AssertionError(f"apply with {name} did not fail")

        # the gpu part, only on a machine with cuda
        if torch.cuda.is_available():
            Checkpoint(directory / "gpu.pt").save({"a": torch.ones(2, device="cuda")})
            print(f"\ngpu tensor saved, loaded on {Checkpoint(directory / 'gpu.pt').load()['a'].device}")
            assert Checkpoint(directory / "gpu.pt").load()["a"].device.type == "cpu"


if __name__ == "__main__":
    main()
