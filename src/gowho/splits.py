"""Train / val / test splits, by identity.

Games never cross the boundary: this is a re-identification task, so a model
validated against games whose player it also trained on is measuring
memorisation.

The split is **stratified on candidate eligibility**, which a plain random split
cannot deliver. Two layouts exist.

**Single tier** (the original, ``n_heavy=None``). A candidate of the first
official test set needs ``gallery_size + max(query_sizes)`` = 120 black games
(100-game galleries, 5--20 game questions), and only 1,281 of 8,007 players have
that many. val and test each take 400 of them first. Those players average ~445
games, so the 800 candidates hold 35.5% of all games.

**Two tier** (``n_heavy`` set). The second official test set has 10-game
galleries of both colours and 1--5 game questions, so ordinary players qualify
and only a few heavy ones are needed to keep an eye on the first set. val and
test each take ``n_heavy`` players with ``min_heavy_black_games`` black games plus
``n_candidates - n_heavy`` others with ``min_candidate_games`` games (of both
colours when ``require_both_colors``). Heavy-eligible players are kept out of the
second tier so the heavy count is exact. With 50 + 550 per split only ~12.6% of
games leave training.

Either way the remaining players then fill val/test to their ratio quota, or all
go to train with ``return_fill_to_train``.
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
    n_heavy: int | None = None,
    min_heavy_black_games: int = 120,
    require_both_colors: bool = True,
) -> pd.DataFrame:
    """Assign every ``player_idx`` to train, val or test.

    ``n_candidates`` is per split. With ``n_heavy`` set, the two-tier layout of
    the module docstring is used and ``black_only`` is ignored.

    Returns a frame of ``player_idx, split, is_candidate, n_black_games`` (plus
    ``is_heavy`` in the two-tier layout), also written to ``out_path``.
    """
    log = get_logger()
    rng = np.random.default_rng(seed)

    meta = store.meta
    n_players = store.n_players
    black = meta[meta["color"] == "B"].groupby("player_idx").size()
    black = black.reindex(np.arange(n_players), fill_value=0)

    heavy = np.zeros(n_players, dtype=bool)
    if n_heavy is None:
        pool = meta[meta["color"] == "B"] if black_only else meta
        counts = pool.groupby("player_idx").size()
        eligible = np.array(counts[counts >= min_candidate_games].index.to_numpy(), copy=True)
        rng.shuffle(eligible)

        if len(eligible) < 2 * n_candidates:
            raise ValueError(
                f"{len(eligible)} players have >= {min_candidate_games} games but val and "
                f"test need {n_candidates} candidates each; lower eval.gallery_size"
            )

        val_candidates = eligible[:n_candidates]
        test_candidates = eligible[n_candidates : 2 * n_candidates]
    else:
        val_candidates, test_candidates = _two_tier_candidates(
            meta,
            black,
            rng,
            n_candidates=n_candidates,
            min_candidate_games=min_candidate_games,
            n_heavy=n_heavy,
            min_heavy_black_games=min_heavy_black_games,
            require_both_colors=require_both_colors,
        )
        heavy[np.concatenate([val_candidates[:n_heavy], test_candidates[:n_heavy]])] = True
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
            "n_black_games": black.to_numpy().astype(int),
        }
    )
    if n_heavy is not None:
        frame["is_heavy"] = heavy

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)

    games = meta.merge(frame[["player_idx", "split"]], on="player_idx", how="left")
    for name in SPLIT_NAMES:
        players = frame[frame["split"] == name]
        log.info(
            "%-5s %5d players (%4.1f%%), %7d games (%4.1f%%), %3d candidates%s",
            name,
            len(players),
            100 * len(players) / n_players,
            int((games["split"] == name).sum()),
            100 * (games["split"] == name).mean(),
            int(players["is_candidate"].sum()),
            f" ({int(players['is_heavy'].sum())} heavy)" if n_heavy is not None else "",
        )
    log.info("splits written to %s", out_path)
    return frame


def _two_tier_candidates(
    meta: pd.DataFrame,
    black: pd.Series,
    rng: np.random.Generator,
    *,
    n_candidates: int,
    min_candidate_games: int,
    n_heavy: int,
    min_heavy_black_games: int,
    require_both_colors: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw val and test candidates, each listing its ``n_heavy`` heavy players first."""
    if not 0 <= n_heavy <= n_candidates:
        raise ValueError(f"n_heavy={n_heavy} must lie in [0, n_candidates={n_candidates}]")

    games = meta.groupby("player_idx").size().reindex(black.index, fill_value=0)
    is_heavy = (black >= min_heavy_black_games).to_numpy()
    general = (games >= min_candidate_games).to_numpy() & ~is_heavy
    if require_both_colors:
        general &= ((black > 0) & (games > black)).to_numpy()

    heavy_pool = np.flatnonzero(is_heavy)
    general_pool = np.flatnonzero(general)
    rng.shuffle(heavy_pool)
    rng.shuffle(general_pool)

    n_general = n_candidates - n_heavy
    if len(heavy_pool) < 2 * n_heavy:
        raise ValueError(
            f"{len(heavy_pool)} players have >= {min_heavy_black_games} black games but val "
            f"and test need {n_heavy} heavy candidates each; lower split.n_heavy"
        )
    if len(general_pool) < 2 * n_general:
        raise ValueError(
            f"{len(general_pool)} players qualify as general candidates but val and test "
            f"need {n_general} each; lower split.n_candidates or split.min_candidate_games"
        )

    val = np.concatenate([heavy_pool[:n_heavy], general_pool[:n_general]])
    test = np.concatenate(
        [heavy_pool[n_heavy : 2 * n_heavy], general_pool[n_general : 2 * n_general]]
    )
    return val, test


def load_splits(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise SystemExit(f"{path} missing; run `make splits` first")
    return pd.read_csv(path)


def players_in(
    splits: pd.DataFrame,
    split: str,
    candidates_only: bool = False,
    heavy_only: bool = False,
) -> np.ndarray:
    rows = splits[splits["split"] == split]
    if candidates_only:
        rows = rows[rows["is_candidate"]]
    if heavy_only:
        if "is_heavy" not in rows.columns:
            raise SystemExit("this split file has no heavy tier; rebuild it with split.n_heavy set")
        rows = rows[rows["is_heavy"]]
    return rows["player_idx"].to_numpy()
