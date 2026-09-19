"""Embedding inference for local candidate-pool evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from ..sgf import parse_moves
from .model import GoWhoModel
from .spec import FeatureSpec, game_frames


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[GoWhoModel, FeatureSpec]:
    """Load a checkpoint into eval mode, along with its preprocessing spec."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    player_indices = np.asarray(checkpoint["player_indices"])
    model = GoWhoModel(n_players=len(player_indices), **checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model"])
    spec = FeatureSpec(**checkpoint["features"])
    return model.to(device).eval(), spec


@torch.no_grad()
def encode_sgfs(
    model: GoWhoModel,
    sgfs: Sequence[str],
    *,
    spec: FeatureSpec,
    device: torch.device,
    colors: Sequence[str] | None = None,
    batch_size: int = 32,
) -> np.ndarray:
    """Encode games and return one normalized embedding per game.

    ``colors`` is the seat the player held in each game; ``None`` means black
    throughout, which is what the competition's candidate pool and questions
    are.
    """
    frames = []
    rng = np.random.default_rng(0)
    for i, sgf in enumerate(sgfs):
        moves = parse_moves(sgf)
        me_is_black = colors is None or colors[i] == "B"
        frames.append(game_frames(moves, me_is_black, spec, rng, augment=False))

    outputs = []
    for start in range(0, len(frames), batch_size):
        batch = torch.from_numpy(np.stack(frames[start : start + batch_size])).to(device)
        outputs.append(model.encode(batch).cpu().numpy())
    embeddings = np.concatenate(outputs, axis=0)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=1e-12)
    return embeddings / norms
