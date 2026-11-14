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
