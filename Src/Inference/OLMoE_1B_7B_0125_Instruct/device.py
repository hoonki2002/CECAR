import os
import torch


def _pick_device() -> str:
    """CECAR_DEVICE if set, else CUDA, else Apple's GPU (MPS), else the CPU."""
    if os.environ.get("CECAR_DEVICE"):
        return os.environ["CECAR_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = _pick_device()
