import torch


def pick_device(name: str = "auto") -> torch.device:
    """`auto` takes CUDA, then MPS, then the CPU."""
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    if name == "auto":
        name = next((n for n, ok in available.items() if ok), "cpu")
    elif not available.get(name, True):
        raise ValueError(f"device {name!r} is not available on this machine")
    return torch.device(name)
