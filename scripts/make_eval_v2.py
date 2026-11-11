"""Build a local mock of the second official test set (``pub2_`` / ``priv2_``).

The 2026-11-08 package adds a harder set: 600 candidates with 10 games each,
400 questions of 1 / 2 / 3 / 5 games (100 each), both colours on both sides,
and answers that may repeat or leave a candidate unused -- so no one-to-one
assignment. This mirrors that shape with :func:`gowho.localeval.build_local_eval`.

Only 800 players are held out of training (the val and test candidates of
``splits_full.csv``; every other player went to train), so the 600-candidate
pool is drawn from both and the val/test distinction is dropped here. That
costs a clean holdout, which matters less now that the official set is the
target; it never puts a training player in the pool.

    python scripts/make_eval_v2.py --out data/interim/local_eval_v2 --questions-per-size 500
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gowho.data import GameStore
from gowho.localeval import build_local_eval
from gowho.splits import load_splits, players_in
from gowho.utils.logging import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path("data/processed/train"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim/splits_full.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/interim/local_eval_v2"))
    parser.add_argument("--n-candidates", type=int, default=600)
    parser.add_argument("--gallery-size", type=int, default=10)
    parser.add_argument("--query-sizes", type=int, nargs="+", default=[1, 2, 3, 5])
    parser.add_argument("--questions-per-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    setup_logging("INFO")
    store = GameStore.open(args.store)
    splits = load_splits(args.splits)
    held_out = np.concatenate(
        [players_in(splits, split, candidates_only=True) for split in ("val", "test")]
    )
    if len(held_out) < args.n_candidates:
        raise SystemExit(f"only {len(held_out)} held-out players for {args.n_candidates}")
    rng = np.random.default_rng(args.seed)
    chosen = np.sort(rng.choice(held_out, size=args.n_candidates, replace=False))

    build_local_eval(
        store,
        out_dir=args.out,
        candidate_players=chosen,
        split="val",
        gallery_size=args.gallery_size,
        query_sizes=tuple(args.query_sizes),
        questions_per_size=args.questions_per_size,
        black_only=False,
        unique_answers=False,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
