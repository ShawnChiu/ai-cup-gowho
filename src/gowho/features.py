"""Board positions -> CNN input planes.

The identity signal we are after is "given *this* position, *this* person chose
*that* move", so the played move is an input plane alongside the position rather
than a prediction target.

Everything is built from the player's own point of view: channel 0 is always the
stones of the ``player_id`` on the row, whichever colour they held. That lets all
1,000,000 training games contribute even though the candidate pool and the test
questions are black-only, with a constant plane telling the network which colour
it is looking at (always 1 at inference time).

Orientation is handled deliberately -- see :func:`canonical_transform`. Black's
choice of opening corner is a strong personal habit, so blanket D4 augmentation
would destroy signal rather than add invariance.
"""

from __future__ import annotations

import numpy as np

from .board import _NCNT, _NEI, _legal_moves_fast, _liberty_map, njit, snapshots
from .sgf import BOARD_SIZE, NUM_POINTS

N_HISTORY = 4

# channel layout
C_ME = 0
C_THEM = 1
C_EMPTY = 2
C_ME_LIB1 = 3
C_ME_LIB2 = 4
C_ME_LIB3 = 5
C_THEM_LIB1 = 6
C_THEM_LIB2 = 7
C_THEM_LIB3 = 8
C_HISTORY = 9  # .. 9 + N_HISTORY - 1, most recent first
C_LEGAL = C_HISTORY + N_HISTORY
C_KO = C_LEGAL + 1
C_ONES = C_KO + 1
C_PLY = C_ONES + 1
C_IS_BLACK = C_PLY + 1
C_PLAYED = C_IS_BLACK + 1
NUM_CHANNELS = C_PLAYED + 1


def num_channels(history_planes: int = N_HISTORY) -> int:
    """Return the input channel count for a chosen history length."""
    if history_planes < 0:
        raise ValueError("history_planes must be non-negative")
    return C_HISTORY + history_planes + 6


#: Moves past this are treated as "late game" when normalising the ply plane.
PLY_SCALE = 400.0


def _build_d4_table() -> np.ndarray:
    """``(8, 361)`` point-index permutations for the dihedral group of the board."""
    table = np.empty((8, NUM_POINTS), dtype=np.int16)
    rows, cols = np.divmod(np.arange(NUM_POINTS), BOARD_SIZE)
    last = BOARD_SIZE - 1
    variants = [
        (rows, cols),
        (cols, last - rows),
        (last - rows, last - cols),
        (last - cols, rows),
        (rows, last - cols),
        (last - cols, last - rows),
        (last - rows, cols),
        (cols, rows),
    ]
    for k, (r, c) in enumerate(variants):
        table[k] = r * BOARD_SIZE + c
    return table


D4_TABLE = _build_d4_table()


def apply_d4(moves: np.ndarray, k: int) -> np.ndarray:
    """Map a move sequence through dihedral transform ``k`` (0 = identity)."""
    if k == 0:
        return moves
    return D4_TABLE[k][moves].astype(np.uint16)


def canonical_transform(moves: np.ndarray, n_probe: int = 3) -> int:
    """Pick the transform that puts a game into a canonical orientation.

    Chooses the ``k`` minimising the first ``n_probe`` transformed move indices
    lexicographically, so two games that differ only by rotation/reflection land
    in the same frame. Use this when you want the trunk to learn
    orientation-invariant shape, and feed the raw orientation habit separately
    via :func:`opening_features`.
    """
    probe = moves[:n_probe]
    best_k, best_key = 0, None
    for k in range(8):
        key = tuple(int(x) for x in D4_TABLE[k][probe])
        if best_key is None or key < best_key:
            best_k, best_key = k, key
    return best_k


@njit(cache=True)
def _fill_planes(boards, kos, plies, moves, me, out, history_planes):
    """Write ``(P, NUM_CHANNELS, 361)`` planes for one game's snapshots."""
    them = 3 - me
    n_snap = boards.shape[0]
    c_legal = C_HISTORY + history_planes
    c_ko = c_legal + 1
    c_ones = c_ko + 1
    c_ply = c_ones + 1
    c_is_black = c_ply + 1
    c_played = c_is_black + 1

    for i in range(n_snap):
        board = boards[i]
        libs = _liberty_map(board, _NEI, _NCNT)
        legal = _legal_moves_fast(board, libs, me, kos[i], _NEI, _NCNT)
        t = plies[i]

        for p in range(NUM_POINTS):
            v = board[p]
            if v == me:
                out[i, C_ME, p] = 1.0
                lib = libs[p]
                if lib == 1:
                    out[i, C_ME_LIB1, p] = 1.0
                elif lib == 2:
                    out[i, C_ME_LIB2, p] = 1.0
                else:
                    out[i, C_ME_LIB3, p] = 1.0
            elif v == them:
                out[i, C_THEM, p] = 1.0
                lib = libs[p]
                if lib == 1:
                    out[i, C_THEM_LIB1, p] = 1.0
                elif lib == 2:
                    out[i, C_THEM_LIB2, p] = 1.0
                else:
                    out[i, C_THEM_LIB3, p] = 1.0
            else:
                out[i, C_EMPTY, p] = 1.0

            out[i, c_legal, p] = 1.0 if legal[p] == 1 else 0.0
            out[i, c_ones, p] = 1.0
            out[i, c_ply, p] = t / PLY_SCALE

        if kos[i] >= 0:
            out[i, c_ko, kos[i]] = 1.0

        for h in range(history_planes):
            prev = t - 1 - h
            if prev >= 0:
                out[i, C_HISTORY + h, moves[prev]] = 1.0

        if me == 1:
            for p in range(NUM_POINTS):
                out[i, c_is_black, p] = 1.0

        # The move this player actually chose here: the identity signal itself.
        out[i, c_played, moves[t]] = 1.0


def game_planes(
    moves: np.ndarray,
    plies: np.ndarray,
    me_is_black: bool,
    *,
    transform: int = 0,
    history_planes: int = N_HISTORY,
) -> np.ndarray:
    """Build input planes for one game at the given plies.

    Args:
        moves: packed move sequence for the game.
        plies: **ascending** ply indices, each of which must be this player's
            turn (``ply % 2 == 0`` for black).
        me_is_black: whether ``player_id`` held black in this game.
        transform: dihedral transform to apply first, e.g. from
            :func:`canonical_transform` or a random augmentation.

    Returns:
        ``(len(plies), NUM_CHANNELS, 19, 19)`` float32.
    """
    moves = apply_d4(np.ascontiguousarray(moves, dtype=np.uint16), transform)
    plies = np.ascontiguousarray(plies, dtype=np.int32)

    me = 1 if me_is_black else 2
    expected_parity = 0 if me_is_black else 1
    if plies.size and np.any(plies % 2 != expected_parity):
        raise ValueError("every sampled ply must fall on this player's turn")
    if plies.size and plies[-1] >= moves.size:
        raise ValueError("ply index past the end of the game")

    boards, kos = snapshots(moves, plies)
    channels = num_channels(history_planes)
    out = np.zeros((len(plies), channels, NUM_POINTS), dtype=np.float32)
    _fill_planes(boards, kos, plies, moves, me, out, history_planes)
    return out.reshape(len(plies), channels, BOARD_SIZE, BOARD_SIZE)


def sample_plies(
    n_moves: int,
    me_is_black: bool,
    k: int,
    rng: np.random.Generator,
    *,
    opening_moves: int = 60,
    opening_fraction: float = 0.5,
) -> np.ndarray:
    """Pick ``k`` of this player's plies, oversampling the opening.

    Fuseki choice is the most stereotyped part of a game, so half the budget goes
    to the first ``opening_moves`` plies and half to the rest. Falls back to
    sampling with replacement only when a game is too short to fill the quota.
    """
    parity = 0 if me_is_black else 1
    own = np.arange(parity, n_moves, 2, dtype=np.int32)
    if own.size == 0:
        raise ValueError("game has no moves for this player")

    split = np.searchsorted(own, opening_moves)
    early, late = own[:split], own[split:]

    n_early = min(int(round(k * opening_fraction)), early.size)
    n_late = min(k - n_early, late.size)
    n_early = min(k - n_late, early.size)  # give the remainder back to the opening

    picks = [
        rng.choice(early, size=n_early, replace=False),
        rng.choice(late, size=n_late, replace=False),
    ]
    chosen = np.concatenate(picks)

    if chosen.size < k:  # very short game: pad by resampling
        extra = rng.choice(own, size=k - chosen.size, replace=True)
        chosen = np.concatenate([chosen, extra])

    chosen.sort()
    return chosen.astype(np.int32)


def opening_features(moves: np.ndarray, n_opening: int = 20) -> np.ndarray:
    """Small orientation/habit descriptor to pair with a canonicalised trunk.

    Holds what :func:`canonical_transform` deliberately throws away: which corner
    this player opens in and how their first moves spread over the board.
    """
    head = moves[:n_opening]
    rows, cols = np.divmod(head.astype(np.int32), BOARD_SIZE)
    mid = BOARD_SIZE // 2

    quadrant = (rows > mid).astype(np.int32) * 2 + (cols > mid).astype(np.int32)
    hist = np.bincount(quadrant, minlength=4).astype(np.float32)
    hist /= max(len(head), 1)

    first_row, first_col = divmod(int(moves[0]), BOARD_SIZE)
    edge_dist = np.minimum(np.minimum(rows, cols), BOARD_SIZE - 1 - np.minimum(rows, cols))

    return np.concatenate(
        [
            hist,
            [first_row / (BOARD_SIZE - 1), first_col / (BOARD_SIZE - 1)],
            [float(edge_dist.mean()) / mid, float(edge_dist.std()) / mid],
        ]
    ).astype(np.float32)
