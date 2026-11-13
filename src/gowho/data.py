"""Packed game store.

Re-parsing 1.36 GB of CSV every epoch is not viable, so the raw records are
packed once into a memmap-backed store:

* ``moves.u16``    -- every game's moves concatenated, ``uint16`` point indices
* ``offsets.i64``  -- ``int64``, length ``n_games + 1``
* ``meta.parquet`` -- ``player_id, game_id, rank, color, hd, n_moves, player_idx, rank_idx``

``hd`` is the record's ``HD[n]`` tag as ``int8``, ``-1`` when the record has
none (the first data release). Stores packed before it was added lack the
column; code that only needs it optionally should check for it.

Colours are not stored: the records were verified to alternate strictly from
black with no passes, so ply ``t`` belongs to black iff ``t`` is even.

The whole store is ~455 MB, small enough to rsync to the training box instead of
copying the raw CSVs to both machines.

A :class:`GameStore` is a read-only view and pickles as its root path alone, so
every DataLoader worker opens its own memmap instead of being handed a copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .sgf import parse_handicap, parse_moves
from .utils.logging import get_logger

#: Competition ranks, weakest to strongest.
RANKS: tuple[str, ...] = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
RANK_TO_IDX = {r: i for i, r in enumerate(RANKS)}

MOVES_FILE = "moves.u16"
OFFSETS_FILE = "offsets.i64"
META_FILE = "meta.parquet"


@dataclass
class GameStore:
    """Read-only view over a packed store."""

    root: Path
    meta: pd.DataFrame
    offsets: np.ndarray
    _moves: np.memmap

    @classmethod
    def open(cls, root: str | Path) -> GameStore:
        root = Path(root)
        meta = pd.read_parquet(root / META_FILE)
        offsets = np.fromfile(root / OFFSETS_FILE, dtype=np.int64)
        moves = np.memmap(root / MOVES_FILE, dtype=np.uint16, mode="r")
        if len(offsets) != len(meta) + 1:
            raise ValueError(f"offsets/meta mismatch: {len(offsets)} vs {len(meta)} + 1")
        if offsets[-1] != moves.size:
            raise ValueError(f"offsets end at {offsets[-1]} but moves hold {moves.size}")
        return cls(root=root, meta=meta, offsets=offsets, _moves=moves)

    def __reduce__(self):
        """Pickle as a recipe to re-open, not as 500 MB of bytes.

        Windows spawns DataLoader workers, so the dataset travels to them
        through a pipe: the default pickle ships the 444 MB memmap (numpy
        serialises the data, not the mapping) plus the 73 MB meta frame to
        every worker, and several concurrent writes that size fail the pipe
        with EINVAL. Re-opening the store in the worker costs 0.14 s.
        """
        return (GameStore.open, (self.root,))

    def __len__(self) -> int:
        return len(self.meta)

    def moves(self, index: int) -> np.ndarray:
        """Move sequence of game ``index`` as a view into the memmap."""
        return self._moves[self.offsets[index] : self.offsets[index + 1]]

    @property
    def n_players(self) -> int:
        return int(self.meta["player_idx"].max()) + 1

    def player_indices(self) -> dict[int, np.ndarray]:
        """``player_idx`` -> row indices, for player-wise splitting and sampling."""
        grouped = self.meta.groupby("player_idx", sort=True).indices
        return {int(k): np.asarray(v, dtype=np.int64) for k, v in grouped.items()}


def _hd_code(sgf: str) -> int:
    """``HD[n]`` as stored in meta: ``n``, or ``-1`` when the record has no tag."""
    hd = parse_handicap(sgf)
    return -1 if hd is None else hd


def build_store(
    csv_paths: list[Path],
    out_dir: Path,
    chunk_size: int = 20_000,
    limit_per_file: int | None = None,
) -> GameStore:
    """Pack ``csv_paths`` into ``out_dir``.

    Streams in chunks so peak memory stays well under 2 GB even for the full
    ten-file, one-million-game dataset.

    Args:
        csv_paths: the ``train_*.csv`` files, in any order.
        out_dir: destination directory, created if missing.
        chunk_size: rows read per pandas chunk.
        limit_per_file: keep only the first N rows of each file (smoke runs).
    """
    log = get_logger()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_frames: list[pd.DataFrame] = []
    lengths: list[np.ndarray] = []
    total_games = 0

    with (out_dir / MOVES_FILE).open("wb") as moves_fh:
        for csv_path in sorted(csv_paths):
            kept = 0
            for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
                if limit_per_file is not None:
                    remaining = limit_per_file - kept
                    if remaining <= 0:
                        break
                    chunk = chunk.iloc[:remaining]

                parsed = [parse_moves(s) for s in chunk["sgf_content"]]
                moves_fh.write(np.concatenate(parsed).astype(np.uint16).tobytes())
                lengths.append(np.fromiter((len(m) for m in parsed), dtype=np.int64))

                frame = chunk[["player_id", "game_id", "rank", "color"]].reset_index(drop=True)
                frame["hd"] = np.fromiter(
                    (_hd_code(s) for s in chunk["sgf_content"]), dtype=np.int8, count=len(chunk)
                )
                meta_frames.append(frame)
                kept += len(chunk)
                total_games += len(chunk)

            log.info("packed %-28s %7d games (running total %d)", csv_path.name, kept, total_games)

    meta = pd.concat(meta_frames, ignore_index=True)
    n_moves = np.concatenate(lengths)
    meta["n_moves"] = n_moves

    # Stable, sorted identity codes so a rebuild yields the same player_idx.
    players = np.sort(meta["player_id"].unique())
    meta["player_idx"] = (
        meta["player_id"].map({p: i for i, p in enumerate(players)}).astype(np.int32)
    )
    meta["rank_idx"] = meta["rank"].map(RANK_TO_IDX).astype(np.int8)
    if meta["rank_idx"].isna().any():
        raise ValueError(f"unknown rank label; expected one of {RANKS}")

    offsets = np.zeros(len(meta) + 1, dtype=np.int64)
    np.cumsum(n_moves, out=offsets[1:])
    offsets.tofile(out_dir / OFFSETS_FILE)
    meta.to_parquet(out_dir / META_FILE, index=False)

    log.info(
        "store ready: %d games, %d players, %d plies at %s",
        len(meta),
        len(players),
        int(offsets[-1]),
        out_dir,
    )
    return GameStore.open(out_dir)


def training_players(store: GameStore, val_players: np.ndarray) -> np.ndarray:
    """Identities available for training: everyone outside the eval candidate pool.

    The split is by identity, never by game. A re-identification model validated
    against games whose player it also trained on is measuring memorisation.
    ``val_players`` comes from ``data/interim/local_eval/val_players.csv``, which
    :func:`gowho.localeval.build_local_eval` writes.
    """
    mask = np.ones(store.n_players, dtype=bool)
    mask[np.asarray(val_players, dtype=np.int64)] = False
    return np.flatnonzero(mask)
