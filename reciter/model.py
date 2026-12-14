"""The CNN from notebook cell 9 (unchanged) and checkpoint loading."""
from pathlib import Path

import torch
import torch.nn as nn

from . import config as C


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class CNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.f = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.3), nn.Linear(256, n))

    def forward(self, x):
        return self.head(self.f(x))


class CheckpointError(RuntimeError):
    pass


def find_checkpoints():
    found = {p.name: p for p in C.MODELS_DIR.glob("*.pt")}
    ordered = [found.pop(n) for n in C.CHECKPOINT_PREFERENCE if n in found]
    return ordered + sorted(found.values())


def load_checkpoint(path):
    """Return (model, mean, std). Raises CheckpointError with a clear reason.

    Your notebook stores class names as NumPy strings, which needs full
    unpickling. Only files you placed in models/ yourself are ever loaded.
    """
    path = Path(path)
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        state, mean, std = ck["model_state"], float(ck["mean"]), float(ck["std"])
    except Exception as e:
        raise CheckpointError(f"{path.name} is not a checkpoint saved by the training notebook ({e}).") from e
    n = state["head.3.weight"].shape[0] if "head.3.weight" in state else None
    if n != len(C.RECITERS):
        raise CheckpointError(f"{path.name} has {n} output classes; the app needs {len(C.RECITERS)}.")
    if "classes" in ck and [str(c) for c in ck["classes"]] != C.RECITERS:
        raise CheckpointError(f"{path.name} uses a different class order than the notebook.")
    model = CNN(len(C.RECITERS))
    model.load_state_dict(state)
    return model.eval(), mean, std
