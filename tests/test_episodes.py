import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gowho.models.episodes import EpisodeBatchSampler, episode_loss  # noqa: E402


def _sampler(**kwargs):
    players = np.repeat(np.arange(5), [8, 8, 8, 8, 3])  # player 4 is too light
    args = {
        "players_per_batch": 3,
        "support": 4,
        "query_sizes": (1, 3),
        "n_batches": 20,
        "seed": 0,
    }
    args.update(kwargs)
    return players, EpisodeBatchSampler(players, **args)


def test_batches_are_whole_players_with_distinct_games():
    players, sampler = _sampler()
    assert 4 not in sampler.eligible
    sizes = set()
    for batch in sampler:
        per_player = len(batch) // 3
        sizes.add(per_player - 4)
        assert len(batch) == 3 * per_player
        groups = np.asarray(batch).reshape(3, per_player)
        owners = players[groups]
        assert (owners == owners[:, :1]).all()
        assert len(set(owners[:, 0])) == 3
        assert len(set(batch)) == len(batch)
    assert sizes == {1, 3}


def test_epochs_draw_different_batches_reproducibly():
    _, sampler = _sampler()
    first = list(sampler)
    assert list(sampler) == first
    sampler.set_epoch(1)
    assert list(sampler) != first


def test_too_few_eligible_players_is_an_error():
    with pytest.raises(ValueError, match="players_per_batch"):
        _sampler(players_per_batch=5)


def test_loss_rewards_questions_that_match_their_own_prototype():
    rng = np.random.default_rng(0)
    centres = torch.from_numpy(rng.normal(size=(4, 16))).float()
    games = centres.repeat_interleave(6, dim=0) + 0.05 * torch.randn(24, 16)
    good = episode_loss(games, players_per_batch=4, support=4)
    # Same games, but every player's question taken from the next player.
    shuffled = games.view(4, 6, 16).clone()
    shuffled[:, 4:] = shuffled.roll(1, dims=0)[:, 4:]
    bad = episode_loss(shuffled.view(24, 16), players_per_batch=4, support=4)
    assert good < 0.1 < bad


def test_loss_rejects_a_layout_that_leaves_no_question():
    with pytest.raises(ValueError, match="no question"):
        episode_loss(torch.zeros(8, 4), players_per_batch=2, support=4)


def test_colour_loss_scores_question_games_against_their_own_colour():
    rng = np.random.default_rng(0)
    black_c = torch.from_numpy(rng.normal(size=(3, 16))).float()
    white_c = torch.from_numpy(rng.normal(size=(3, 16))).float()
    # 3 players x (4 gallery + 2 question): galleries mostly black, questions
    # white, so a colour-blind prototype sits on the wrong side.
    colour = torch.tensor([True, True, True, False, False, False] * 3)
    centre = torch.where(
        colour.view(3, 6, 1),
        black_c.repeat_interleave(6, 0).view(3, 6, 16),
        white_c.repeat_interleave(6, 0).view(3, 6, 16),
    )
    games = (centre + 0.05 * torch.randn(3, 6, 16)).view(18, 16)
    split = episode_loss(games, 3, 4, is_black=colour, colour_shrinkage=0.0)
    blind = episode_loss(games, 3, 4)
    # A player's black and white games point different ways, so matching by
    # colour is the easier task.
    assert split < blind
    huge = episode_loss(games, 3, 4, is_black=colour, colour_shrinkage=1e6)
    assert torch.isfinite(huge)


def test_colour_loss_needs_the_colours():
    with pytest.raises(ValueError, match="is_black"):
        episode_loss(torch.randn(8, 4), 2, 2, colour_shrinkage=10.0)


def test_alignment_loss_pulls_a_players_two_colours_together():
    from gowho.models.episodes import colour_alignment_loss

    same = torch.randn(1, 16).repeat(6, 1)
    colour = torch.tensor([True, False, True, False, True, False])
    assert colour_alignment_loss(same, 1, colour) == pytest.approx(0.0, abs=1e-6)
    apart = torch.cat([torch.eye(16)[:1].repeat(3, 1), -torch.eye(16)[:1].repeat(3, 1)])
    split = torch.tensor([True, True, True, False, False, False])
    assert colour_alignment_loss(apart, 1, split) == pytest.approx(2.0)
    # A player seen in one colour only contributes nothing.
    assert colour_alignment_loss(apart, 1, torch.ones(6, dtype=torch.bool)) == 0
