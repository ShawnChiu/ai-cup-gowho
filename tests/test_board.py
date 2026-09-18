import numpy as np
import pytest

from gowho import board
from gowho.sgf import coord_to_point as P

from . import reference_board as ref


def snapshot(moves, ply):
    boards, kos = board.snapshots(np.asarray(moves, np.uint16), np.array([ply], np.int32))
    return boards[0], int(kos[0])


def test_single_stone_capture():
    # black surrounds a lone white stone at tengen
    moves = [P(8, 9), P(9, 9), P(10, 9), P(0, 0), P(9, 8), P(0, 2), P(9, 10)]
    before, _ = snapshot(moves, 6)
    after, _ = snapshot(moves, 7)
    assert before[P(9, 9)] == board.WHITE
    assert after[P(9, 9)] == board.EMPTY
    assert (after == board.BLACK).sum() == 4


def test_whole_group_capture():
    # a two-stone white group in the corner, filled in by black
    moves = [
        P(0, 2),
        P(0, 0),
        P(1, 0),
        P(0, 1),
        P(1, 1),
        P(18, 18),
        P(1, 2),  # unrelated, keeps parity
        P(18, 17),
        P(0, 2),
    ]
    after, _ = snapshot(moves, 9)
    assert after[P(0, 0)] == board.EMPTY
    assert after[P(0, 1)] == board.EMPTY


def test_simple_ko_is_reported_and_illegal():
    moves = [
        P(2, 5),
        P(2, 4),
        P(4, 5),
        P(4, 4),
        P(3, 6),
        P(3, 3),
        P(15, 15),
        P(3, 5),
        P(3, 4),  # black captures at (3,5), creating a ko there
    ]
    after, ko = snapshot(moves, 9)
    assert ko == P(3, 5)
    libs = board.liberty_map(after)
    assert not board.legal_moves_fast(after, board.WHITE, libs, ko=ko)[P(3, 5)]
    # ...and it is legal again once the ko is not in force
    assert board.legal_moves_fast(after, board.WHITE, libs, ko=-1)[P(3, 5)]


def test_suicide_is_illegal():
    # white walls off the 1-1 point; black playing there would have no liberties
    after, _ = snapshot([P(5, 5), P(0, 1), P(5, 7), P(1, 0)], 4)
    assert not board.legal_moves(after, board.BLACK)[P(0, 0)]
    assert board.legal_moves(after, board.WHITE)[P(0, 0)]


def test_corner_and_edge_liberty_counts():
    after, _ = snapshot([P(0, 0), P(0, 5), P(9, 9), P(18, 18)], 4)
    libs = board.liberty_map(after)
    assert libs[P(0, 0)] == 2  # corner
    assert libs[P(0, 5)] == 3  # edge
    assert libs[P(9, 9)] == 4  # centre


def test_fast_and_trial_play_legality_agree():
    rng = np.random.default_rng(7)
    moves = rng.choice(361, size=120, replace=False).astype(np.uint16)
    state, ko = snapshot(moves, 120)
    libs = board.liberty_map(state)
    for colour in (board.BLACK, board.WHITE):
        np.testing.assert_array_equal(
            board.legal_moves_fast(state, colour, libs, ko=ko),
            board.legal_moves(state, colour, ko=ko),
        )


def random_legal_game(seed, n_moves=200):
    """Build a legal random game using only the reference engine.

    Random scattered stones would otherwise wander into suicides and ko
    violations, which both engines reject, so the game is generated against the
    implementation we are not testing.
    """
    rng = np.random.default_rng(seed)
    state: dict[int, int] = {}
    ko = -1
    moves = []
    while len(moves) < n_moves:
        colour = 1 if len(moves) % 2 == 0 else 2
        point = int(rng.integers(361))
        if point in state or point == ko:
            continue
        trial = dict(state)
        new_ko, _captured, suicide = ref.play(trial, point, colour)
        if suicide:
            continue
        state, ko = trial, new_ko
        moves.append(point)
    return np.array(moves, np.uint16)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_matches_the_independent_reference_implementation(seed):
    """The real safety net: a naive set-based engine sharing no code with ours."""
    moves = random_legal_game(seed)

    for ply in (0, 1, 37, 120, 200):
        state, ko = snapshot(moves, ply)
        ref_board, ref_ko = ref.replay(moves, ply)
        np.testing.assert_array_equal(state, np.array(ref.board_array(ref_board), np.int8))
        np.testing.assert_array_equal(
            board.liberty_map(state), np.array(ref.liberty_array(ref_board), np.int16)
        )
        assert ko == ref_ko
