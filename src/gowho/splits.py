"""Train / val / test splits, by identity.

Split at 8:1:1 over the 8,007 players. Games never cross the boundary: this is a
re-identification task, so a model validated against games whose player it also
trained on is measuring memorisation.

The split is **stratified on candidate eligibility**, which a plain random split
cannot deliver. A candidate needs ``gallery_size + max(query_sizes)`` = 120 black
games and only 1,281 of 8,007 players have that many; a random 10% slice would
contain roughly 128 of them, far short of the 400-way pool the competition
actually poses. So val and test each get 400 eligible players first, then are
filled to their 10% quota from the rest.

The players in val/test that are not candidates are still useful -- they give a
held-out population for tuning the matching stage (pool sizes, CSLS, rank prior)
without touching the two 400-candidate pools.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import GameStore
from .utils.logging import get_logger

SPLIT_NAMES = ("train", "val", "test")


def build_splits(
    store: GameStore,
    out_path: Path,
    *,
    ratios: tuple[float, float, float] = (8.0, 1.0, 1.0),
    n_candidates: int = 400,
    min_candidate_games: int = 120,
    black_only: bool = True,
    seed: int = 0,
    return_fill_to_train: bool = False,
) -> pd.DataFrame:
    """Assign every ``player_idx`` to train, val or test.

    Returns a frame of ``player_idx, split, is_candidate, n_black_games``, also
    written to ``out_path``.
    """
    log = get_logger()
    rng = np.random.default_rng(seed)

    meta = store.meta
    pool = meta[meta["color"] == "B"] if black_only else meta
    counts = pool.groupby("player_idx").size()

    n_players = store.n_players
    eligible = np.array(counts[counts >= min_candidate_games].index.to_numpy(), copy=True)
    rng.shuffle(eligible)

    if len(eligible) < 2 * n_candidates:
        raise ValueError(
            f"{len(eligible)} players have >= {min_candidate_games} games but val and test "
            f"need {n_candidates} candidates each; lower eval.gallery_size"
        )

    val_candidates = eligible[:n_candidates]
    test_candidates = eligible[n_candidates : 2 * n_candidates]
    taken = set(val_candidates.tolist()) | set(test_candidates.tolist())

    weights = np.asarray(ratios, dtype=float)
    quotas = weights / weights.sum() * n_players
    val_quota = int(round(quotas[1]))
    test_quota = int(round(quotas[2]))

    rest = np.array([p for p in range(n_players) if p not in taken])
    rng.shuffle(rest)

    n_val_fill = 0 if return_fill_to_train else max(val_quota - n_candidates, 0)
    n_test_fill = 0 if return_fill_to_train else max(test_quota - n_candidates, 0)
    val_fill = rest[:n_val_fill]
    test_fill = rest[n_val_fill : n_val_fill + n_test_fill]
    train = rest[n_val_fill + n_test_fill :]

    split = np.empty(n_players, dtype=object)
    split[train] = "train"
    split[np.concatenate([val_candidates, val_fill])] = "val"
    split[np.concatenate([test_candidates, test_fill])] = "test"

    is_candidate = np.zeros(n_players, dtype=bool)
    is_candidate[np.concatenate([val_candidates, test_candidates])] = True

    frame = pd.DataFrame(
        {
            "player_idx": np.arange(n_players),
            "split": split,
            "is_candidate": is_candidate,
            "n_black_games": counts.reindex(np.arange(n_players)).fillna(0).to_numpy().astype(int),
        }
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)

    games = meta.merge(frame[["player_idx", "split"]], on="player_idx", how="left")
    for name in SPLIT_NAMES:
        players = frame[frame["split"] == name]
        log.info(
            "%-5s %5d players (%4.1f%%), %7d games (%4.1f%%), %3d candidates",
            name,
            len(players),
            100 * len(players) / n_players,
            int((games["split"] == name).sum()),
            100 * (games["split"] == name).mean(),
            int(players["is_candidate"].sum()),
        )
    log.info("splits written to %s", out_path)
    return frame


def load_splits(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise SystemExit(f"{path} missing; run `make splits` first")
    return pd.read_csv(path)


def players_in(splits: pd.DataFrame, split: str, candidates_only: bool = False) -> np.ndarray:
    rows = splits[splits["split"] == split]
    if candidates_only:
        rows = rows[rows["is_candidate"]]
    return rows["player_idx"].to_numpy()
