"""Per-move features from an exact replay of the game (captures resolved).

The move-sequence model sees one token per move. The move list alone does not
say what was on the board when a stone was played: a point may have been
emptied by a capture, and whether a move is an atari, a connection or a
capture is invisible without replaying. These features carry that, packed
into int64 words so a million games fit in memory (320 moves x 8 bytes).

Two layouts:

``version=1`` -- one word per move
    bits 0-24   mover's stones in the 5x5 window around the point, before the move
    bits 25-49  opponent's stones in that window
    bits 50-52  stones captured by the move (capped at 7)
    bits 53-56  liberties of the played group after the move (capped at 15)
    bits 57-59  size of the played group (capped at 7)
    bits 60-61  adjacent opponent groups left in atari (capped at 3)

``version=2`` -- two words per move
    word A  bits 0-48 mover's stones in the 7x7 window; bits 50-61 as version 1
    word B  bits 0-48 opponent's stones in the window
            bits 50-52  fewest liberties among adjacent own groups before the
                        move (0 = none adjacent, capped at 7)
            bits 53-55  the same for adjacent opponent groups
            bits 56-58  adjacent own stones
            bits 59-61  adjacent opponent stones
            bit  62     captures a single stone straight after a ko shape arose

Window cells are numbered row-major from the top-left corner; cells off the
board stay 0 for both colours.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..board import _NCNT, _NEI, _collect_group, _play, njit

MAX_MOVES = 320
VERSIONS = (1, 2)
WINDOW = {1: 5, 2: 7}
WORDS = {1: 1, 2: 2}


@njit(cache=True)
def _game_features(moves, out, half, two_words, nei, ncnt):
    board = np.zeros(361, np.int8)
    stack = np.empty(361, np.int32)
    group = np.empty(361, np.int32)
    seen = np.zeros(361, np.int64)
    mark = np.zeros(1, np.int64)
    cells = (2 * half + 1) * (2 * half + 1)
    n = min(moves.shape[0], out.shape[0])
    prev_ko = -1
    for t in range(n):
        pos = int(moves[t])
        colour = 1 if t % 2 == 0 else 2
        opp = 3 - colour
        row = pos // 19
        col = pos % 19
        own_bits = np.int64(0)
        opp_bits = np.int64(0)
        k = 0
        for dr in range(-half, half + 1):
            for dc in range(-half, half + 1):
                r = row + dr
                c = col + dc
                if 0 <= r < 19 and 0 <= c < 19:
                    v = board[r * 19 + c]
                    if v == colour:
                        own_bits |= np.int64(1) << k
                    elif v == opp:
                        opp_bits |= np.int64(1) << k
                k += 1

        own_lib = 0
        opp_lib = 0
        own_adj = 0
        opp_adj = 0
        if two_words:
            for i in range(ncnt[pos]):
                q = nei[pos, i]
                if board[q] != 0:
                    mark[0] += 1
                    _, libs = _collect_group(board, q, nei, ncnt, stack, group, seen, mark[0])
                    libs = min(libs, 7)
                    if board[q] == colour:
                        own_adj += 1
                        if own_lib == 0 or libs < own_lib:
                            own_lib = libs
                    else:
                        opp_adj += 1
                        if opp_lib == 0 or libs < opp_lib:
                            opp_lib = libs

        ko, n_cap, _ = _play(board, pos, colour, nei, ncnt, stack, group, seen, mark)
        mark[0] += 1
        size, libs = _collect_group(board, pos, nei, ncnt, stack, group, seen, mark[0])
        atari = 0
        for i in range(ncnt[pos]):
            q = nei[pos, i]
            if board[q] == opp:
                mark[0] += 1
                _, opp_libs = _collect_group(board, q, nei, ncnt, stack, group, seen, mark[0])
                if opp_libs == 1:
                    atari += 1

        scalars = np.int64(min(n_cap, 7)) << 50
        scalars |= np.int64(min(libs, 15)) << 53
        scalars |= np.int64(min(size, 7)) << 57
        scalars |= np.int64(min(atari, 3)) << 60
        if two_words:
            b = opp_bits
            b |= np.int64(own_lib) << 50
            b |= np.int64(opp_lib) << 53
            b |= np.int64(own_adj) << 56
            b |= np.int64(opp_adj) << 59
            if n_cap == 1 and prev_ko >= 0:
                b |= np.int64(1) << 62
            out[t, 0] = own_bits | scalars
            out[t, 1] = b
        else:
            out[t, 0] = own_bits | (opp_bits << cells) | scalars
        prev_ko = ko


@njit(cache=True)
def _store_features(all_moves, offsets, rows, out, half, two_words, nei, ncnt):
    for i in range(rows.shape[0]):
        g = rows[i]
        _game_features(all_moves[offsets[g] : offsets[g + 1]], out[i], half, two_words, nei, ncnt)


def _check_version(version: int) -> None:
    if version not in VERSIONS:
        raise ValueError(f"feature version must be one of {VERSIONS}, got {version}")


def move_features(games, version: int = 1, max_moves: int = MAX_MOVES) -> np.ndarray:
    """Features of a list of move arrays: ``(n_games, max_moves, words)`` int64.

    Moves past ``max_moves`` are dropped; rows past a game's end stay 0.
    """
    _check_version(version)
    out = np.zeros((len(games), max_moves, WORDS[version]), dtype=np.int64)
    for i, moves in enumerate(games):
        _game_features(
            np.ascontiguousarray(moves, dtype=np.uint16),
            out[i],
            WINDOW[version] // 2,
            version == 2,
            _NEI,
            _NCNT,
        )
    return out


def store_features(
    store,
    rows: np.ndarray,
    version: int = 1,
    max_moves: int = MAX_MOVES,
    cache: Path | None = None,
) -> np.ndarray:
    """Features of store games ``rows``, optionally memory-mapped at ``cache``.

    Replaying a million games takes a few minutes and the result is several GB,
    so a training run writes it to ``cache`` once and maps it afterwards. A
    cache built for other rows, another version or another length is rebuilt.
    """
    _check_version(version)
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    shape = (len(rows), max_moves, WORDS[version])
    rows_file = None if cache is None else cache.with_suffix(".rows.npy")
    reusable = cache is not None and cache.exists() and rows_file.exists()
    if reusable and np.array_equal(np.load(rows_file), rows):
        cached = np.load(cache, mmap_mode="r")
        if cached.shape == shape:
            return cached
        del cached  # Windows cannot overwrite a file that is still mapped
    if cache is None:
        out = np.zeros(shape, dtype=np.int64)
    else:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out = np.lib.format.open_memmap(cache, mode="w+", dtype=np.int64, shape=shape)
    _store_features(
        np.ascontiguousarray(np.asarray(store._moves)),
        np.ascontiguousarray(store.offsets),
        rows,
        out,
        WINDOW[version] // 2,
        version == 2,
        _NEI,
        _NCNT,
    )
    if cache is not None:
        out.flush()
        np.save(rows_file, rows)
    return out
