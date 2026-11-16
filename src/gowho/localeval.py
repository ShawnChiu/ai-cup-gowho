"""Build a local mirror of the competition's evaluation protocol.

Without this we would be tuning against the leaderboard, which allows a handful
of submissions a day and no diagnostics.

The mock files use the *exact* column layout of the official candidate pool and
test questions, so the same inference code runs against both.

Which players may be candidates is decided by :mod:`gowho.splits`; every one
must hold at least ``gallery_size + max(query_sizes)`` games of the colours the
mock uses, which this module checks rather than assumes. The second official
set (10-game mixed-colour galleries, 1--5 game questions) needs only 15 games,
so most players qualify; the first (100-game black galleries, up to 20-game
questions) needs 120 black games, which only the split's heavy tier has.

``max_handicap`` keeps games with ``HD[n] > max_handicap`` out of the mock.
The official sets hold only ``HD[0]`` and ``HD[1]``, and an ``HD[2+]`` record
is unusable as it stands: its setup stones are missing and its B/W labels are
swapped, so the player's own moves are read off the wrong parity. The split was
drawn counting those games, so a candidate can fall short once they are gone;
such candidates are dropped from the pool (and logged) instead of failing the
build, which keeps every remaining candidate inside the held-out split.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import GameStore
from .sgf import moves_to_sgf
from .utils.logging import get_logger

MAX_QUERY_GAMES = 20

CANDIDATE_COLUMNS = ["game_id", "player_id", "sgf_content", "color"]


@dataclass
class LocalEvalSet:
    """Paths of a generated mock evaluation set."""

    candidates_csv: Path
    questions_csv: Path
    answers_csv: Path

    @classmethod
    def at(cls, out_dir: str | Path, split: str = "val") -> LocalEvalSet:
        """Paths for one split's mock set. ``val`` and ``test`` mirror Public/Private."""
        out_dir = Path(out_dir) / split
        return cls(
            candidates_csv=out_dir / "candidates.csv",
            questions_csv=out_dir / "questions.csv",
            answers_csv=out_dir / "answers.csv",
        )


def build_local_eval(
    store: GameStore,
    out_dir: Path,
    candidate_players: np.ndarray,
    *,
    split: str = "val",
    gallery_size: int = 100,
    query_sizes: tuple[int, ...] = (5, 10, 15, 20),
    questions_per_size: int = 100,
    black_only: bool = True,
    unique_answers: bool = False,
    seed: int = 0,
    max_handicap: int | None = None,
) -> LocalEvalSet:
    """Generate a mock candidate pool, question set and answer key.

    ``candidate_players`` comes from :func:`gowho.splits.players_in` with
    ``candidates_only=True``, so the identities here are guaranteed to be outside
    the training split and to hold enough black games.
    """
    log = get_logger()
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = store.meta
    has_hd = "hd" in meta.columns

    def sgf_of(row) -> str:
        # Stores packed before HD was kept, and records without the tag (-1),
        # produce the old tag-less SGF, so their mock sets stay byte-identical.
        hd = int(meta.at[row, "hd"]) if has_hd else -1
        return moves_to_sgf(store.moves(row), handicap=None if hd < 0 else hd)

    pool = meta[meta["color"] == "B"] if black_only else meta
    pool = pool[pool["player_idx"].isin(candidate_players)]
    chosen = np.asarray(candidate_players)
    if max_handicap is not None:
        if not has_hd:
            raise ValueError("eval.max_handicap needs the store's hd column; rebuild the store")
        pool = pool[pool["hd"] <= max_handicap]

    max_query = max(query_sizes)
    needed = gallery_size + max_query
    counts = pool.groupby("player_idx").size().reindex(chosen, fill_value=0)
    short = counts[counts < needed]
    if len(short) and max_handicap is not None:
        log.warning(
            "[%s] dropped %d of %d candidates left with fewer than %d games once HD > %d is out",
            split,
            len(short),
            len(chosen),
            needed,
            max_handicap,
        )
        chosen = chosen[~np.isin(chosen, short.index.to_numpy())]
        pool = pool[pool["player_idx"].isin(chosen)]
    elif len(short):
        raise ValueError(
            f"{len(short)} candidate(s) have fewer than {needed} games "
            f"(fewest: {int(short.min())}); rebuild splits with a lower gallery_size"
        )

    by_player = {int(p): idx.to_numpy() for p, idx in pool.groupby("player_idx").groups.items()}

    gallery_rows: list[dict] = []
    query_bank: dict[int, np.ndarray] = {}

    for player in chosen:
        rows = by_player[int(player)].copy()
        rng.shuffle(rows)
        gallery, query_pool = rows[:gallery_size], rows[gallery_size:]
        query_bank[int(player)] = query_pool
        for row in gallery:
            gallery_rows.append(
                {
                    "game_id": meta.at[row, "game_id"],
                    "player_id": meta.at[row, "player_id"],
                    "sgf_content": sgf_of(row),
                    "color": meta.at[row, "color"],
                }
            )

    candidates = pd.DataFrame(gallery_rows, columns=CANDIDATE_COLUMNS)

    n_questions = len(query_sizes) * questions_per_size
    if unique_answers:
        # Mirrors the guess that the official 400 questions map one-to-one onto
        # the 400 candidates. Only enable this to exercise gowho.matching.sinkhorn
        # -- as the default it would bake in an assumption we have not verified.
        if n_questions > len(chosen):
            raise ValueError(
                f"{n_questions} questions cannot have unique answers among {len(chosen)}"
            )
        answer_order = rng.permutation(chosen)[:n_questions]
    else:
        answer_order = rng.choice(chosen, size=n_questions, replace=True)

    question_rows: list[dict] = []
    answers: list[dict] = []
    qid = 0
    for size in query_sizes:
        for _ in range(questions_per_size):
            player = int(answer_order[qid])
            available = query_bank[player]
            picked = rng.choice(available, size=size, replace=False)

            row = {"question_id": f"q_{qid:06d}", "num_games": size}
            for slot in range(1, MAX_QUERY_GAMES + 1):
                if slot <= size:
                    game_row = picked[slot - 1]
                    row[f"sgf_{slot}"] = sgf_of(game_row)
                    row[f"color_{slot}"] = meta.at[game_row, "color"]
                else:
                    row[f"sgf_{slot}"] = ""
                    row[f"color_{slot}"] = ""
            question_rows.append(row)
            answers.append(
                {"question_id": row["question_id"], "player_id": meta.at[picked[0], "player_id"]}
            )
            qid += 1

    columns = (
        ["question_id", "num_games"]
        + [f"sgf_{i}" for i in range(1, MAX_QUERY_GAMES + 1)]
        + [f"color_{i}" for i in range(1, MAX_QUERY_GAMES + 1)]
    )
    questions = pd.DataFrame(question_rows, columns=columns)

    paths = LocalEvalSet.at(out_dir, split)
    paths.candidates_csv.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(paths.candidates_csv, index=False)
    questions.to_csv(paths.questions_csv, index=False)
    pd.DataFrame(answers).to_csv(paths.answers_csv, index=False)

    log.info(
        "[%s] %d candidates x %d gallery games, %d questions -> %s",
        split,
        len(chosen),
        gallery_size,
        len(questions),
        paths.candidates_csv.parent,
    )
    return paths


def load_questions(path: Path) -> tuple[pd.DataFrame, list[list[str]], list[list[str]]]:
    """Read a question file (mock or official) into ``(meta, sgfs, colors)``.

    The colours are per game and parallel to the SGFs. Both the mock and the
    official set are black-only today, but the column exists and an encoder
    that reads it cannot be wrong-footed if that ever changes.

    ``color_i`` is optional and defaults to black: the official file layout is
    still unconfirmed, and a question file without it used to work.
    """
    df = pd.read_csv(path).fillna("")
    sgfs, colors = [], []
    for _, row in df.iterrows():
        n = int(row["num_games"])
        sgfs.append([row[f"sgf_{i}"] for i in range(1, n + 1)])
        colors.append([row.get(f"color_{i}") or "B" for i in range(1, n + 1)])
    return df[["question_id", "num_games"]], sgfs, colors
