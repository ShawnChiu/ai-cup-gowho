"""Torch device selection, shared by training and inference.

Deliberately not re-exported from :mod:`gowho.utils`: that package is imported
by the CPU-only data pipeline, where torch is an optional dependency.
"""

from __future__ import annotations

import torch


def resolve_device(name: str = "auto") -> torch.device:
    """Turn a config ``device`` value into a real device.

    ``auto`` means CUDA when it is available and CPU otherwise. Anything else is
    handed straight to torch, so an explicit ``cuda:1`` still works.
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
