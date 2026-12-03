import numpy as np
import pytest

from gowho import features as F
from gowho.sgf import coord_to_point as P


def simple_game(n=60):
    """A legal, spread-out game: stones on distinct points, no contact fights."""
    points = [P(r, c) for r in range(2, 17, 2) for c in range(2, 17, 2)]
    return np.array(points[:n], np.uint16)


def test_plane_shape_and_channel_meanings():
    moves = simple_game()
    plies = np.array([0, 2, 10], np.int32)
    x = F.game_planes(moves, plies, me_is_black=True)

    assert x.shape == (3, F.NUM_CHANNELS, 19, 19)
    assert x[0, F.C_ME].sum() == 0  # empty board before move 0
    assert x[2, F.C_ME].sum() == 5  # black has played plies 0,2,4,6,8
    assert x[2, F.C_THEM].sum() == 5
    assert x[2, F.C_PLAYED].sum() == 1
    assert x[2, F.C_PLAYED].ravel()[moves[10]] == 1
    assert x[:, F.C_IS_BLACK].min() == 1  # constant plane, black
    assert x[:, F.C_ONES].min() == 1


def test_history_channel_count_is_configurable():
    moves = simple_game()
    plies = np.array([10], np.int32)

    x = F.game_planes(moves, plies, me_is_black=True, history_planes=8)

    assert x.shape == (1, F.num_channels(8), 19, 19)
    assert x[0, F.C_HISTORY : F.C_HISTORY + 8].sum() == 8


def test_white_perspective_swaps_me_and_them():
    moves = simple_game()
    black = F.game_planes(moves, np.array([10], np.int32), me_is_black=True)
    white = F.game_planes(moves, np.array([11], np.int32), me_is_black=False)
    # at ply 10 black has 5 stones; at ply 11 black has 6 and white 5
    assert black[0, F.C_ME].sum() == 5
    assert white[0, F.C_ME].sum() == 5  # white's own stones
    assert white[0, F.C_THEM].sum() == 6
    assert white[0, F.C_IS_BLACK].max() == 0


def test_plies_must_be_the_players_own_turns():
    moves = simple_game()
    with pytest.raises(ValueError):
        F.game_planes(moves, np.array([1], np.int32), me_is_black=True)
    with pytest.raises(ValueError):
        F.game_planes(moves, np.array([2], np.int32), me_is_black=False)


def test_history_planes_hold_the_four_previous_moves():
    moves = simple_game()
    x = F.game_planes(moves, np.array([10], np.int32), me_is_black=True)[0]
    for h in range(F.N_HISTORY):
        assert x[F.C_HISTORY + h].ravel()[moves[10 - 1 - h]] == 1


def test_d4_is_a_group_and_identity_is_a_no_op():
    moves = simple_game(20)
    assert np.array_equal(F.apply_d4(moves, 0), moves)
    seen = {tuple(F.apply_d4(moves, k).tolist()) for k in range(8)}
    assert len(seen) == 8  # this position has no accidental symmetry


def test_canonical_transform_is_orientation_invariant():
    moves = simple_game(20)
    canon = F.apply_d4(moves, F.canonical_transform(moves))
    for k in range(8):
        rotated = F.apply_d4(moves, k)
        assert np.array_equal(F.apply_d4(rotated, F.canonical_transform(rotated)), canon)


def test_sample_plies_stays_on_side_and_oversamples_the_opening():
    rng = np.random.default_rng(0)
    plies = F.sample_plies(200, me_is_black=True, k=32, rng=rng)
    assert len(plies) == 32
    assert (plies % 2 == 0).all()
    assert (np.diff(plies) >= 0).all()
    assert (plies < 60).sum() >= 16

    white = F.sample_plies(200, me_is_black=False, k=32, rng=rng)
    assert (white % 2 == 1).all()


def test_sample_plies_handles_a_game_shorter_than_the_quota():
    rng = np.random.default_rng(0)
    assert len(F.sample_plies(12, me_is_black=True, k=32, rng=rng)) == 32


def test_sample_plies_with_no_opening_quota_stays_out_of_the_opening():
    rng = np.random.default_rng(0)
    plies = F.sample_plies(200, me_is_black=False, k=32, rng=rng, opening_fraction=0)
    assert (plies >= 60).all()
    # 70 moves leave white 5 plies past move 60: pad from those, not the opening.
    short = F.sample_plies(70, me_is_black=False, k=32, rng=rng, opening_fraction=0)
    assert len(short) == 32 and (short >= 60).all()
    # A game that never leaves the opening still yields something.
    assert len(F.sample_plies(40, me_is_black=False, k=32, rng=rng, opening_fraction=0)) == 32


def test_opening_features_are_bounded_and_orientation_sensitive():
    moves = simple_game(30)
    feats = F.opening_features(moves)
    assert feats.shape == (8,)
    assert np.isfinite(feats).all()
    assert not np.allclose(feats, F.opening_features(F.apply_d4(moves, 2)))


@pytest.mark.parametrize(
    "situation,extra", [("none", 0), ("captures", 2), ("captures_influence", 4)]
)
def test_situation_planes_are_appended_after_the_base_layout(situation, extra):
    moves = simple_game()
    x = F.game_planes(moves, np.array([10], np.int32), me_is_black=True, situation=situation)

    assert x.shape == (1, F.NUM_CHANNELS + extra, 19, 19)
    np.testing.assert_array_equal(
        x[:, : F.NUM_CHANNELS], F.game_planes(moves, np.array([10], np.int32), me_is_black=True)
    )


def test_capture_planes_count_from_the_players_own_seat():
    # Black takes the white corner stone at (0, 0) with its second move.
    moves = np.array([P(0, 1), P(0, 0), P(1, 0), P(5, 5), P(9, 9), P(9, 11)], np.uint16)
    first = F.NUM_CHANNELS

    black = F.game_planes(moves, np.array([4], np.int32), me_is_black=True, situation="captures")
    white = F.game_planes(moves, np.array([5], np.int32), me_is_black=False, situation="captures")

    assert black[0, first].min() == black[0, first].max() == pytest.approx(1 / F.CAPTURE_SCALE)
    assert black[0, first + 1].max() == 0
    assert white[0, first].max() == 0
    assert white[0, first + 1].min() == pytest.approx(1 / F.CAPTURE_SCALE)


def test_influence_planes_split_the_board_between_the_two_sides():
    moves = np.array([P(3, 3), P(15, 15), P(9, 9)], np.uint16)
    plies = np.array([2], np.int32)
    x = F.game_planes(moves, plies, me_is_black=True, situation="captures_influence")[0]
    mine, theirs = x[F.NUM_CHANNELS + 2], x[F.NUM_CHANNELS + 3]

    assert mine[3, 3] == 1 and theirs[3, 3] == 0
    assert theirs[15, 15] == 1 and mine[15, 15] == 0
    assert mine[3, 5] == pytest.approx(0.25)  # two steps out
    assert mine[9, 9] == theirs[9, 9] == 0  # out of reach of both
    assert not np.any((mine > 0) & (theirs > 0))


def test_unknown_situation_is_rejected():
    with pytest.raises(ValueError, match="situation"):
        F.num_channels(situation="territory")


def test_handicap_plane_adds_one_channel_after_everything_else():
    assert F.num_channels(situation="captures", handicap_plane=True) == (
        F.num_channels(situation="captures") + 1
    )
    # The played-move plane does not move, so the encoder finds it where it was.
    assert F.played_channel() == F.C_PLAYED


@pytest.mark.parametrize("handicap,expected", [(1, 1.0), (0, 0.0), (3, 0.0)])
def test_handicap_plane_is_on_only_for_hd1(handicap, expected):
    moves = simple_game()
    plies = np.array([0, 10], np.int32)
    plain = F.game_planes(moves, plies, me_is_black=True, situation="captures")
    x = F.game_planes(
        moves,
        plies,
        me_is_black=True,
        situation="captures",
        handicap_plane=True,
        handicap=handicap,
    )

    assert x.shape == (2, plain.shape[1] + 1, 19, 19)
    np.testing.assert_array_equal(x[:, :-1], plain)
    assert np.all(x[:, -1] == expected)


def test_stratified_draws_cover_the_game_before_repeating():
    from gowho.features import sample_plies, stratified_ply_draws

    rng = np.random.default_rng(0)
    draws = stratified_ply_draws(220, True, 32, rng, draws=6, opening_moves=60)
    own_early = set(range(0, 60, 2))
    own_late = set(range(60, 220, 2))
    seen = np.concatenate(draws)
    # 30 opening plies, 16 per draw: covered after two draws; 80 later plies
    # at 16 per draw: covered after five.
    assert set(np.concatenate(draws[:2])) >= own_early
    assert set(np.concatenate(draws[:5])) >= own_late
    assert set(seen) <= own_early | own_late
    for plies in draws:
        assert len(plies) == 32 and len(set(plies)) == 32
        assert (plies < 60).sum() == 16
        assert np.all(np.diff(plies) > 0)
    # Same opening/later quota as an independent draw.
    single = sample_plies(220, True, 32, np.random.default_rng(1), opening_moves=60)
    assert (single < 60).sum() == 16


def test_stratified_draws_pad_short_games_like_sample_plies():
    from gowho.features import stratified_ply_draws

    draws = stratified_ply_draws(20, False, 32, np.random.default_rng(0), draws=3)
    for plies in draws:
        assert len(plies) == 32
        assert np.all(plies % 2 == 1) and plies.max() < 20
