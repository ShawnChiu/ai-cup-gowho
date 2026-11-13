"""Where in the game the Transformer looks.

Tokens are sampled plies, so "token 7" means a different move in every game.
The statistics here are therefore keyed on the real ply each token came from,
bucketed into game phases, and reported against how many tokens each bucket
had: a bucket holding 30% of the tokens and 45% of the attention has a lift of
1.5. Without that baseline a phase looks important just for being sampled more.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch

from ..data import GameStore
from .model import GoWhoModel
from .spec import FeatureSpec, game_frames, store_handicaps

PLY_BINS = (0, 30, 60, 100, 150, 200, 250)


def _bin_labels(edges: Sequence[int]) -> list[str]:
    labels = [f"{lo}-{hi - 1}" for lo, hi in zip(edges[:-1], edges[1:])]
    return labels + [f"{edges[-1]}+"]


@torch.no_grad()
def attention_stats(
    model: GoWhoModel,
    store: GameStore,
    rows: np.ndarray,
    *,
    spec: FeatureSpec,
    device: torch.device,
    batch_size: int = 32,
    seed: int = 0,
    ply_bins: Sequence[int] = PLY_BINS,
) -> pd.DataFrame:
    """Attention received per ply bucket, per colour and per layer.

    For every layer the weights are averaged over heads and over queries, which
    leaves one distribution over the game's tokens: how much of the layer's
    attention lands on each token. Under attention pooling the pooling weights
    are reported as one more "layer" called ``pool``.

    Plies are drawn the way inference draws them, from the checkpoint's own
    spec -- so a model trained with ``white_opening_fraction=0`` is shown white
    games without an opening, as it always was.
    """
    encoder = model.encoder
    was_training = model.training
    model.eval()
    edges = np.asarray(ply_bins)
    labels = _bin_labels(ply_bins)
    is_black = (store.meta["color"].to_numpy() == "B")[rows]
    handicaps = store_handicaps(store.meta, np.asarray(rows), spec)
    # (colour, layer) -> [attention mass per bin, token count per bin, games]
    totals: dict[tuple[str, str], list] = {}

    def add(color: str, layer: str, weights: np.ndarray, bins: np.ndarray) -> None:
        mass, count, games = totals.setdefault(
            (color, layer), [np.zeros(len(labels)), np.zeros(len(labels)), 0]
        )
        for w, b in zip(weights, bins):
            mass += np.bincount(b, weights=w, minlength=len(labels))
            count += np.bincount(b, minlength=len(labels))
        totals[(color, layer)][2] = games + len(bins)

    def flush(frames, plies, colors) -> None:
        positions = None
        if encoder.use_real_move_positions:
            positions = torch.from_numpy(np.stack(plies).astype(np.float32)).to(device)
        layers, pool, _ = encoder.attention(
            torch.from_numpy(np.stack(frames)).to(device), positions
        )
        # heads, then queries: (n_layers, batch, plies) attention received
        received = layers.float().mean(dim=2).mean(dim=2).cpu().numpy()
        bins = np.searchsorted(edges, np.stack(plies), side="right") - 1
        colors = np.asarray(colors)
        for color in ("B", "W"):
            mask = colors == color
            if not mask.any():
                continue
            for i, layer_weights in enumerate(received):
                add(color, str(i), layer_weights[mask], bins[mask])
            if pool is not None:
                add(color, "pool", pool.float().cpu().numpy()[mask], bins[mask])

    try:
        frames, plies, colors = [], [], []
        for index, row in enumerate(rows):
            black = bool(is_black[index])
            rng = np.random.default_rng(seed + int(row))
            planes, sampled = game_frames(
                store.moves(int(row)),
                black,
                spec,
                rng,
                augment=False,
                return_plies=True,
                handicap=None if handicaps is None else int(handicaps[index]),
            )
            frames.append(planes)
            plies.append(sampled)
            colors.append("B" if black else "W")
            if len(frames) == batch_size:
                flush(frames, plies, colors)
                frames, plies, colors = [], [], []
        if frames:
            flush(frames, plies, colors)
    finally:
        model.train(was_training)

    records = []
    for (color, layer), (mass, count, games) in sorted(totals.items()):
        token_share = count / count.sum()
        attention_share = mass / games
        for label, a, t in zip(labels, attention_share, token_share):
            records.append(
                {
                    "color": color,
                    "layer": layer,
                    "ply_bin": label,
                    "games": games,
                    "attention_share": a,
                    "token_share": t,
                    "lift": a / t if t else np.nan,
                }
            )
    return pd.DataFrame(records)
