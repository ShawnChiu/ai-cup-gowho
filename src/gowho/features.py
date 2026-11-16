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


#: ``features.situation`` -> how many planes it appends after the base layout.
#: ``captures`` adds my/their capture counts as constant planes; the influence
#: variant adds my/their distance-based territory estimate on top.
SITUATION_CHANNELS = {"none": 0, "captures": 2, "captures_influence": 4}

#: Capture counts are divided by this, so a typical game stays under 1.
CAPTURE_SCALE = 50.0

#: Influence reaches this many points (Manhattan) out from a stone, halving per step.
INFLUENCE_RADIUS = 4


def situation_channels(situation: str = "none") -> int:
    if situation not in SITUATION_CHANNELS:
        raise ValueError(
            f"features.situation must be one of {tuple(SITUATION_CHANNELS)}, got {situation!r}"
        )
    return SITUATION_CHANNELS[situation]


def num_channels(
    history_planes: int = N_HISTORY, situation: str = "none", handicap_plane: bool = False
) -> int:
    """Return the input channel count for a chosen history length, situation and handicap."""
    if history_planes < 0:
        raise ValueError("history_planes must be non-negative")
    return C_HISTORY + history_planes + 6 + situation_channels(situation) + int(handicap_plane)


def played_channel(history_planes: int = N_HISTORY) -> int:
    """Index of the played-move plane, which situation planes are appended after."""
    return C_HISTORY + history_planes + 5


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


def _build_influence_offsets() -> tuple[np.ndarray, np.ndarray]:
    """``(361, n)`` points within INFLUENCE_RADIUS of each point (-1 padded) and their weights."""
    rows, cols = np.divmod(np.arange(NUM_POINTS), BOARD_SIZE)
    dist = np.abs(rows[:, None] - rows[None, :]) + np.abs(cols[:, None] - cols[None, :])
    width = int((dist <= INFLUENCE_RADIUS).sum(axis=1).max())
    points = np.full((NUM_POINTS, width), -1, np.int16)
    weights = np.zeros((NUM_POINTS, width), np.float32)
    for p in range(NUM_POINTS):
        near = np.flatnonzero(dist[p] <= INFLUENCE_RADIUS)
        points[p, : near.size] = near
        weights[p, : near.size] = 0.5 ** dist[p, near]
    return points, weights


_INF_POINTS, _INF_WEIGHTS = _build_influence_offsets()


@njit(cache=True)
def _fill_situation(boards, plies, moves, me, out, c0, influence, inf_points, inf_weights):
    """Append capture (and optionally influence) planes starting at channel ``c0``.

    Captures are not tracked by the replay, but they fall out of it: stones a
    colour has placed before ply ``t`` minus the ones still on the board.
    Influence gives every point the sum of ``0.5 ** distance`` over each
    side's stones within INFLUENCE_RADIUS; the difference, clipped to [0, 1],
    is split into a "mine" plane and a "theirs" plane.
    """
    them = 3 - me
    me_parity = 0 if me == 1 else 1
    inf_me = np.zeros(NUM_POINTS, np.float32)
    inf_them = np.zeros(NUM_POINTS, np.float32)
    for i in range(boards.shape[0]):
        board = boards[i]
        t = plies[i]
        placed_me = 0
        placed_them = 0
        for j in range(t):
            if moves[j] < NUM_POINTS:  # a pass places nothing
                if j % 2 == me_parity:
                    placed_me += 1
                else:
                    placed_them += 1
        on_me = 0
        on_them = 0
        for p in range(NUM_POINTS):
            if board[p] == me:
                on_me += 1
            elif board[p] == them:
                on_them += 1
        # Stones of theirs gone from the board are the ones I took, and vice versa.
        my_captures = (placed_them - on_them) / CAPTURE_SCALE
        their_captures = (placed_me - on_me) / CAPTURE_SCALE
        for p in range(NUM_POINTS):
            out[i, c0, p] = my_captures
            out[i, c0 + 1, p] = their_captures

        if influence:
            inf_me[:] = 0.0
            inf_them[:] = 0.0
            for s in range(NUM_POINTS):
                v = board[s]
                if v == 0:
                    continue
                for k in range(inf_points.shape[1]):
                    q = inf_points[s, k]
                    if q < 0:
                        break
                    if v == me:
                        inf_me[q] += inf_weights[s, k]
                    else:
                        inf_them[q] += inf_weights[s, k]
            for p in range(NUM_POINTS):
                diff = inf_me[p] - inf_them[p]
                out[i, c0 + 2, p] = min(diff, 1.0) if diff > 0 else 0.0
                out[i, c0 + 3, p] = min(-diff, 1.0) if diff < 0 else 0.0


def game_planes(
    moves: np.ndarray,
    plies: np.ndarray,
    me_is_black: bool,
    *,
    transform: int = 0,
    history_planes: int = N_HISTORY,
    situation: str = "none",
    handicap_plane: bool = False,
    handicap: int = 0,
) -> np.ndarray:
    """Build input planes for one game at the given plies.

    Args:
        moves: packed move sequence for the game.
        plies: **ascending** ply indices, each of which must be this player's
            turn (``ply % 2 == 0`` for black).
        me_is_black: whether ``player_id`` held black in this game.
        transform: dihedral transform to apply first, e.g. from
            :func:`canonical_transform` or a random augmentation.
        situation: extra planes appended after the base layout, one of
            :data:`SITUATION_CHANNELS`.
        handicap_plane: append one last constant plane, 1 when the game was
            played with ``HD[1]`` (white gave black the first move without
            komi) and 0 otherwise. ``HD[2]`` and up are 0 too: those records
            carry no handicap stones, so the board they replay is not the real
            one anyway, and the official questions never have them.
        handicap: the game's ``HD[n]`` value; only read with ``handicap_plane``.

    Returns:
        ``(len(plies), num_channels(history_planes, situation, handicap_plane), 19, 19)``
        float32.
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
    channels = num_channels(history_planes, situation, handicap_plane)
    out = np.zeros((len(plies), channels, NUM_POINTS), dtype=np.float32)
    _fill_planes(boards, kos, plies, moves, me, out, history_planes)
    if situation != "none":
        _fill_situation(
            boards,
            plies,
            moves,
            me,
            out,
            played_channel(history_planes) + 1,
            situation == "captures_influence",
            _INF_POINTS,
            _INF_WEIGHTS,
        )
    if handicap_plane and handicap == 1:
        out[:, -1] = 1.0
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

    ``opening_fraction=0`` is strict: the opening gets nothing, not even the
    remainder a short game leaves over, and the padding resamples the later
    plies. Only a game that never leaves the opening falls back to it.
    """
    early, late, n_early, n_late, strict_late = _ply_pools(
        n_moves, me_is_black, k, opening_moves, opening_fraction
    )
    own = np.concatenate([early, late])

    picks = [
        rng.choice(early, size=n_early, replace=False),
        rng.choice(late, size=n_late, replace=False),
    ]
    chosen = np.concatenate(picks)

    if chosen.size < k:  # very short game: pad by resampling
        pool = late if strict_late else own
        extra = rng.choice(pool, size=k - chosen.size, replace=True)
        chosen = np.concatenate([chosen, extra])

    chosen.sort()
    return chosen.astype(np.int32)


def _ply_pools(
    n_moves: int, me_is_black: bool, k: int, opening_moves: int, opening_fraction: float
) -> tuple[np.ndarray, np.ndarray, int, int, bool]:
    """This player's opening and later plies, and how many of each a draw takes."""
    parity = 0 if me_is_black else 1
    own = np.arange(parity, n_moves, 2, dtype=np.int32)
    if own.size == 0:
        raise ValueError("game has no moves for this player")

    split = np.searchsorted(own, opening_moves)
    early, late = own[:split], own[split:]
    strict_late = opening_fraction == 0 and late.size > 0

    n_early = min(int(round(k * opening_fraction)), early.size)
    n_late = min(k - n_early, late.size)
    if not strict_late:
        n_early = min(k - n_late, early.size)  # give the remainder back to the opening
    return early, late, n_early, n_late, strict_late


def stratified_ply_draws(
    n_moves: int,
    me_is_black: bool,
    k: int,
    rng: np.random.Generator,
    *,
    draws: int,
    opening_moves: int = 60,
    opening_fraction: float = 0.5,
) -> list[np.ndarray]:
    """``draws`` ply sets like :func:`sample_plies`, together covering the game.

    Each draw has the same opening/later split as :func:`sample_plies`, so the
    model sees the mix it was trained on, but the draws walk through one
    shuffle of each pool instead of sampling independently: no ply repeats
    until every ply of that pool has been used. A player makes ~30 moves in
    the first 60 plies and ~80 after, so with ``k=32`` about five draws cover
    the whole game, where five independent draws would leave roughly a fifth
    of the later plies unseen.
    """
    if draws < 1:
        raise ValueError(f"draws must be at least 1, got {draws}")
    early, late, n_early, n_late, strict_late = _ply_pools(
        n_moves, me_is_black, k, opening_moves, opening_fraction
    )
    early_order = rng.permutation(early)
    late_order = rng.permutation(late)
    pad_pool = late if strict_late else np.concatenate([early, late])
    out = []
    for draw in range(draws):
        parts = []
        if n_early:
            parts.append(
                np.take(early_order, np.arange(draw * n_early, (draw + 1) * n_early), mode="wrap")
            )
        if n_late:
            parts.append(
                np.take(late_order, np.arange(draw * n_late, (draw + 1) * n_late), mode="wrap")
            )
        chosen = np.concatenate(parts) if parts else np.empty(0, dtype=np.int32)
        if chosen.size < k:  # very short game: pad by resampling, as sample_plies does
            chosen = np.concatenate([chosen, rng.choice(pad_pool, size=k - chosen.size)])
        chosen.sort()
        out.append(chosen.astype(np.int32))
    return out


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
