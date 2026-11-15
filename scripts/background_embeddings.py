"""Encode games of *training* players for the WCCN/LDA backend.

The backend (``gowho.matching.fit_backend``) learns which directions of the
embedding space separate players and which only move within a player. It must
be fitted on players outside the test pool, so this script draws them from the
``train`` split of ``splits_v2.csv`` -- never from val/test or the official
candidates.

    python scripts/background_embeddings.py \\
        --checkpoint runs/handicap_split2/checkpoints/step_00724040.pt \\
        --players 1000 --games 10 --out data/interim/v2/cache/background_ep20.npz

1000 players x 10 games = 10,000 encodes: about 4 hours at 0.7 games/s on a
2-core CPU, so start smaller (``--players 300``) to see whether the backend
helps at all. Pass the output to ``score_lab.py --background`` or
``predict_official.py --background2``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from gowho.data import GameStore
from gowho.models.inference import encode_sgfs, load_checkpoint
from gowho.sgf import moves_to_sgf
from gowho.splits import load_splits, players_in
from gowho.utils.device import resolve_device
from gowho.utils.logging import get_logger, setup_logging


def pick_games(
    meta, players: np.ndarray, *, n_players: int, n_games: int, max_handicap: int, seed: int
) -> np.ndarray:
    """Store row positions: ``n_games`` per player for ``n_players`` players with enough games."""
    rng = np.random.default_rng(seed)
    usable = meta[meta["player_idx"].isin(players) & (meta["hd"] <= max_handicap)]
    groups = usable.groupby("player_idx", sort=True).indices
    eligible = [pid for pid, rows in groups.items() if len(rows) >= n_games]
    if not eligible:
        raise SystemExit(f"no training player has {n_games} games with HD <= {max_handicap}")
    chosen = rng.permutation(eligible)[:n_players]
    rows = [usable.index[rng.choice(groups[pid], size=n_games, replace=False)] for pid in chosen]
    return np.concatenate(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--store", type=Path, default=Path("data/processed/train"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim/splits_v2.csv"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--players", type=int, default=1000)
    parser.add_argument("--games", type=int, default=10, help="games per player")
    parser.add_argument("--max-handicap", type=int, default=1)
    parser.add_argument("--draws", type=int, default=1, help="ply draws averaged per game")
    parser.add_argument("--stratified", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    setup_logging("INFO")
    log = get_logger()

    store = GameStore.open(args.store)
    players = players_in(load_splits(args.splits), args.split)
    rows = pick_games(
        store.meta,
        players,
        n_players=args.players,
        n_games=args.games,
        max_handicap=args.max_handicap,
        seed=args.seed,
    )
    meta = store.meta.loc[rows]
    sgfs = [
        moves_to_sgf(store.moves(int(r)), handicap=None if hd < 0 else int(hd))
        for r, hd in zip(rows, meta["hd"])
    ]
    colors = meta["color"].tolist()
    log.info("%d players x %d games from %s", len(rows) // args.games, args.games, args.split)

    device = resolve_device(args.device)
    torch.set_grad_enabled(False)
    model, spec = load_checkpoint(args.checkpoint, device)
    embeddings = encode_sgfs(
        model,
        sgfs,
        spec=spec,
        device=device,
        colors=colors,
        batch_size=args.batch_size,
        samples=args.draws,
        seed=args.seed,
        stratified=args.stratified,
    )
    owner = np.unique(meta["player_idx"].to_numpy(), return_inverse=True)[1]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        embeddings=embeddings.astype(np.float16),
        owner=owner.astype(np.int32),
        black=(meta["color"].to_numpy() == "B"),
        checkpoint=str(args.checkpoint),
    )
    log.info("wrote %s (%d games)", args.out, len(embeddings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
