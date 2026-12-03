"""Average the weights of several checkpoints of one run (stochastic weight averaging).

Checkpoints from the flat end of one training run sit in the same basin, so
their weight average is usually a better single model than any of them --
an ensemble at the cost of one encoder pass. Only checkpoints of the same run
(same architecture, same ``player_indices``) can be averaged; anything else is
refused rather than silently mixed.

Batch-norm running statistics are averaged like the weights. That is an
approximation (SWA proper re-estimates them on training data), so compare the
result against its inputs with ``epoch_sweep.py`` or ``cnn-eval`` before using
it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch


def average_checkpoints(paths: Sequence[str | Path]) -> dict:
    """A checkpoint dict whose float tensors are the mean over ``paths``.

    Integer buffers (``num_batches_tracked``) come from the last checkpoint, as
    do ``step``/``epoch``; the optimizer state is dropped. ``averaged_from``
    records the inputs.
    """
    if len(paths) < 2:
        raise ValueError("need at least two checkpoints to average")
    first = torch.load(paths[0], map_location="cpu", weights_only=True)
    total = {k: v.double() if v.is_floating_point() else v for k, v in first["model"].items()}
    last = first
    for path in paths[1:]:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["model_kwargs"] != first["model_kwargs"]:
            raise ValueError(f"{path} has a different architecture from {paths[0]}")
        if checkpoint["features"] != first["features"]:
            raise ValueError(f"{path} has a different feature spec from {paths[0]}")
        if not torch.equal(checkpoint["player_indices"], first["player_indices"]):
            raise ValueError(f"{path} was trained on different players from {paths[0]}")
        if checkpoint["model"].keys() != total.keys():
            raise ValueError(f"{path} has different weights from {paths[0]}")
        for key, value in checkpoint["model"].items():
            if value.is_floating_point():
                total[key] += value.double()
            else:
                total[key] = value
        last = checkpoint
    model = {
        key: (
            (value / len(paths)).to(first["model"][key].dtype)
            if value.is_floating_point()
            else value
        )
        for key, value in total.items()
    }
    return {
        "model": model,
        "model_kwargs": first["model_kwargs"],
        "features": first["features"],
        "player_indices": first["player_indices"],
        "step": last["step"],
        "epoch": last["epoch"],
        "averaged_from": [str(p) for p in paths],
    }
