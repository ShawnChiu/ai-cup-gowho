"""Embedding inference for local candidate-pool evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..features import game_planes, sample_plies
from ..sgf import parse_moves
from .model import GoWhoModel


def load_checkpoint(path: str | Path, device: torch.device) -> GoWhoModel:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    player_indices = np.asarray(checkpoint["player_indices"])
    model = GoWhoModel(n_players=len(player_indices), **checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


@torch.no_grad()
def encode_sgfs(
    model: GoWhoModel,
    sgfs: list[str],
    *,
    k_plies: int,
    opening_moves: int,
    opening_fraction: float,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Encode black SGFs and return one normalized embedding per game."""
    frames = []
    rng = np.random.default_rng(0)
    for sgf in sgfs:
        moves = parse_moves(sgf)
        plies = sample_plies(
            len(moves),
            True,
            k_plies,
            rng,
            opening_moves=opening_moves,
            opening_fraction=opening_fraction,
        )
        frames.append(game_planes(moves, plies, True))

    outputs = []
    for start in range(0, len(frames), batch_size):
        batch = torch.from_numpy(np.stack(frames[start : start + batch_size])).to(device)
        outputs.append(model.encode(batch).cpu().numpy())
    embeddings = np.concatenate(outputs, axis=0)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=1e-12)
    return embeddings / norms
