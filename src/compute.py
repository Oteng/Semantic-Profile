"""Compute-device selection shared by model components and the CLI."""

from __future__ import annotations


def get_compute_device() -> str:
    """Prefer CUDA, then Apple Metal (MPS), and fall back to CPU."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
