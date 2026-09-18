"""Go rules engine: captures, liberties and simple ko.

The SGF records only give us moves, so board state has to be reconstructed by
replaying. At the training throughput we need (~5,000 positions/second to keep
the 3070 Ti fed) this is the hot path, hence numba.

Two things keep it fast:

* a game is replayed **once** and all requested plies are snapshotted in that
  single pass -- replaying from move 0 for each sampled ply would be ~10x worse;
* ``cache=True`` persists the JIT output to disk. The Windows training box uses
  spawn-based DataLoader workers, so without it every worker would pay the
  compile cost on startup.

``tests/reference_board.py`` holds an independent, deliberately naive
set-based implementation that the test suite cross-checks against this one.
"""

from __future__ import annotations

import numpy as np

from .sgf import BOARD_SIZE, NUM_POINTS

try:  # pragma: no cover - exercised implicitly by whichever branch is taken
    from numba import njit

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        """No-op stand-in so the module still imports (and runs, slowly)."""
        if args and callable(args[0]):
            return args[0]

        def decorator(func):
            return func

        return decorator


EMPTY, BLACK, WHITE = 0, 1, 2


@njit(cache=True)
def _build_neighbours():
    nei = np.full((NUM_POINTS, 4), -1, np.int32)
    cnt = np.zeros(NUM_POINTS, np.int32)
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            p = r * BOARD_SIZE + c
            k = 0
            if r > 0:
                nei[p, k] = p - BOARD_SIZE
                k += 1
            if r < BOARD_SIZE - 1:
                nei[p, k] = p + BOARD_SIZE
                k += 1
            if c > 0:
                nei[p, k] = p - 1
                k += 1
            if c < BOARD_SIZE - 1:
                nei[p, k] = p + 1
                k += 1
            cnt[p] = k
    return nei, cnt


_NEI, _NCNT = _build_neighbours()


@njit(cache=True)
def _collect_group(board, start, nei, ncnt, stack, group, seen, mark):
    """Flood-fill the group containing ``start``.

    ``seen`` is an epoch-stamped scratch array so it never needs clearing; the
    same stamp marks both group stones and counted liberties, which is safe
    because a liberty is empty and therefore never pushed onto the stack.

    Returns ``(group_size, liberty_count)`` with the stones written to ``group``.
    """
    colour = board[start]
    n_group = 0
    n_libs = 0
    stack[0] = start
    sp = 1
    seen[start] = mark
    while sp > 0:
        sp -= 1
        p = stack[sp]
        group[n_group] = p
        n_group += 1
        for i in range(ncnt[p]):
            q = nei[p, i]
            v = board[q]
            if v == EMPTY:
                if seen[q] != mark:
                    seen[q] = mark
                    n_libs += 1
            elif v == colour and seen[q] != mark:
                seen[q] = mark
                stack[sp] = q
                sp += 1
    return n_group, n_libs


@njit(cache=True)
def _play(board, pos, colour, nei, ncnt, stack, group, seen, mark_box):
    """Place a stone and resolve captures in place.

    Returns ``(ko_point, captured_count, is_suicide)``. ``ko_point`` is the point
    forbidden to the opponent on the next move, or -1.
    """
    opp = 3 - colour
    board[pos] = colour

    n_cap = 0
    last_cap = -1
    for i in range(ncnt[pos]):
        q = nei[pos, i]
        if board[q] == opp:
            mark_box[0] += 1
            ng, nl = _collect_group(board, q, nei, ncnt, stack, group, seen, mark_box[0])
            if nl == 0:
                for j in range(ng):
                    last_cap = group[j]
                    board[group[j]] = EMPTY
                n_cap += ng

    mark_box[0] += 1
    ng_self, nl_self = _collect_group(board, pos, nei, ncnt, stack, group, seen, mark_box[0])

    # Simple ko: a lone stone captured exactly one lone stone and now sits in
    # atari, so recapturing immediately would repeat the position.
    ko = -1
    if n_cap == 1 and ng_self == 1 and nl_self == 1:
        ko = last_cap

    return ko, n_cap, 1 if nl_self == 0 else 0


@njit(cache=True)
def _snapshots(moves, plies, nei, ncnt):
    n_moves = moves.shape[0]
    n_snap = plies.shape[0]

    boards = np.zeros((n_snap, NUM_POINTS), np.int8)
    kos = np.full(n_snap, -1, np.int16)
    suicides = 0

    board = np.zeros(NUM_POINTS, np.int8)
    stack = np.empty(NUM_POINTS, np.int32)
    group = np.empty(NUM_POINTS, np.int32)
    seen = np.zeros(NUM_POINTS, np.int64)
    mark_box = np.zeros(1, np.int64)

    idx = 0
    while idx < n_snap and plies[idx] == 0:  # empty board, ko -1: already correct
        idx += 1

    for t in range(n_moves):
        colour = BLACK if t % 2 == 0 else WHITE
        ko, _n_cap, suicide = _play(
            board, moves[t], colour, nei, ncnt, stack, group, seen, mark_box
        )
        suicides += suicide
        while idx < n_snap and plies[idx] == t + 1:
            boards[idx] = board
            kos[idx] = ko
            idx += 1
        if idx >= n_snap:
            break

    return boards, kos, suicides


@njit(cache=True)
def _liberty_map(board, nei, ncnt):
    libs = np.zeros(NUM_POINTS, np.int16)
    stack = np.empty(NUM_POINTS, np.int32)
    group = np.empty(NUM_POINTS, np.int32)
    seen = np.zeros(NUM_POINTS, np.int64)
    done = np.zeros(NUM_POINTS, np.uint8)
    mark = 0
    for p in range(NUM_POINTS):
        if board[p] != EMPTY and done[p] == 0:
            mark += 1
            ng, nl = _collect_group(board, p, nei, ncnt, stack, group, seen, mark)
            for j in range(ng):
                libs[group[j]] = nl
                done[group[j]] = 1
    return libs


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------


class IllegalMoveError(ValueError):
    """Raised when replaying a record produces a suicide or an occupied point."""


def snapshots(moves: np.ndarray, plies: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replay ``moves`` once and return the board state *before* each ply.

    Args:
        moves: ``uint16`` point indices, as returned by :func:`gowho.sgf.parse_moves`.
        plies: **ascending** ply indices to snapshot. ``plies[i] == t`` yields the
            position the player faced when choosing move ``t``, i.e. the state
            after ``moves[:t]`` have been played.

    Returns:
        ``(boards, kos)`` where ``boards`` is ``(len(plies), 361)`` of
        ``{0, 1, 2}`` and ``kos`` is ``(len(plies),)`` holding the forbidden ko
        point or -1.
    """
    moves = np.ascontiguousarray(moves, dtype=np.uint16)
    plies = np.ascontiguousarray(plies, dtype=np.int32)
    if plies.size and (np.any(np.diff(plies) < 0) or plies[0] < 0 or plies[-1] > moves.size):
        raise ValueError("plies must be ascending and within [0, len(moves)]")

    boards, kos, suicides = _snapshots(moves, plies, _NEI, _NCNT)
    if suicides:
        raise IllegalMoveError(f"{suicides} suicide move(s) while replaying")
    return boards, kos


def replay(moves: np.ndarray, n: int | None = None) -> np.ndarray:
    """Board state after the first ``n`` moves (all of them by default)."""
    n = len(moves) if n is None else n
    boards, _ = snapshots(moves, np.array([n], dtype=np.int32))
    return boards[0]


def liberty_map(board: np.ndarray) -> np.ndarray:
    """Liberty count of the group occupying each point (0 on empty points)."""
    return _liberty_map(np.ascontiguousarray(board, dtype=np.int8), _NEI, _NCNT)


@njit(cache=True)
def _legal_moves_fast(board, libs, colour, ko, nei, ncnt):
    """Legality from the liberty map, without trial plays.

    An empty point is legal for ``colour`` unless it is the ko point or playing
    there would be suicide, and it is *not* suicide when any neighbour is empty,
    or is a friendly group with more than one liberty, or is an enemy group in
    atari (which the move captures).
    """
    opp = 3 - colour
    legal = np.zeros(NUM_POINTS, np.uint8)
    for p in range(NUM_POINTS):
        if board[p] != EMPTY or p == ko:
            continue
        ok = False
        for i in range(ncnt[p]):
            q = nei[p, i]
            v = board[q]
            if v == EMPTY or v == colour and libs[q] > 1 or v == opp and libs[q] == 1:
                ok = True
            if ok:
                break
        legal[p] = 1 if ok else 0
    return legal


def legal_moves_fast(board: np.ndarray, colour: int, libs: np.ndarray, ko: int = -1) -> np.ndarray:
    """Boolean legality mask derived from a precomputed liberty map."""
    return _legal_moves_fast(
        np.ascontiguousarray(board, dtype=np.int8),
        np.ascontiguousarray(libs, dtype=np.int16),
        colour,
        ko,
        _NEI,
        _NCNT,
    ).astype(bool)


def legal_moves(board: np.ndarray, colour: int, ko: int = -1) -> np.ndarray:
    """Boolean legality mask via trial plays.

    Obviously correct but ~361x more work than :func:`legal_moves_fast`; kept so
    the test suite can cross-check the fast path.
    """
    board = np.ascontiguousarray(board, dtype=np.int8)
    legal = np.zeros(NUM_POINTS, dtype=bool)
    scratch = np.empty(NUM_POINTS, np.int32)
    group = np.empty(NUM_POINTS, np.int32)
    seen = np.zeros(NUM_POINTS, np.int64)
    mark_box = np.zeros(1, np.int64)

    for p in range(NUM_POINTS):
        if board[p] != EMPTY or p == ko:
            continue
        trial = board.copy()
        _ko, _n_cap, suicide = _play(trial, p, colour, _NEI, _NCNT, scratch, group, seen, mark_box)
        legal[p] = not suicide
    return legal
