"""Move-sequence model: exact features, symmetry handling and the training path."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from gowho.board import legal_moves, liberty_map, replay  # noqa: E402
from gowho.data import RANKS, GameStore  # noqa: E402
from gowho.moveseq.evaluation import EvalGames, GameBatch, prototype_scores  # noqa: E402
from gowho.moveseq.features import WINDOW, move_features, store_features  # noqa: E402
from gowho.moveseq.inference import (  # noqa: E402
    embed_games,
    encode_sgfs,
    load_checkpoint,
    save_checkpoint,
)
from gowho.moveseq.model import (  # noqa: E402
    PAD,
    MoveSequenceModel,
    PoolTeacher,
    attach_pool_teacher,
    pad_games,
)
from gowho.moveseq.training import (  # noqa: E402
    PlayerBatches,
    WeightAverage,
    extra_games,
    next_move_logits,
    prototype_loss,
    train_moveseq,
    within_handicap,
)
from gowho.sgf import moves_to_sgf  # noqa: E402
from gowho.utils.config import Config  # noqa: E402
from gowho.utils.seed import seed_everything  # noqa: E402

N_GAMES = 6
N_MOVES = 40
SMALL = {"dim": 16, "layers": 1, "heads": 4, "ffn": 32, "dropout": 0.0}


def _fighting_game(seed: int, n_moves: int = 90) -> np.ndarray:
    """Random legal play squeezed into a 6x6 corner, so stones get captured."""
    rng = np.random.default_rng(seed)
    corner = np.array([r * 19 + c for r in range(6) for c in range(6)])
    moves: list[int] = []
    for t in range(n_moves):
        legal = legal_moves(replay(np.array(moves, dtype=np.uint16)), 1 + t % 2)
        options = corner[legal[corner]]
        if not len(options):
            break
        moves.append(int(rng.choice(options)))
    return np.array(moves, dtype=np.uint16)


def _spread_game(game: int) -> np.ndarray:
    """A legal-by-construction game: stones 7 points apart never touch."""
    return ((np.arange(N_MOVES) * 7 + game) % 361).astype(np.uint16)


@pytest.mark.parametrize("version", [1, 2])
def test_features_match_an_independent_replay(version):
    moves = _fighting_game(seed=version)
    features = move_features([moves], version)[0]
    half = WINDOW[version] // 2
    cells = WINDOW[version] ** 2
    captured_any = False
    for t, pos in enumerate(moves):
        pos = int(pos)
        colour = 1 + t % 2
        before, after = replay(moves, t), replay(moves, t + 1)
        word = int(features[t, 0])
        if version == 1:
            own_bits, opp_bits = word, word >> cells
        else:
            own_bits, opp_bits = word, int(features[t, 1])
        k = 0
        for dr in range(-half, half + 1):
            for dc in range(-half, half + 1):
                r, c = pos // 19 + dr, pos % 19 + dc
                stone = before[r * 19 + c] if 0 <= r < 19 and 0 <= c < 19 else 0
                assert (own_bits >> k) & 1 == (stone == colour), (t, dr, dc)
                assert (opp_bits >> k) & 1 == (stone == 3 - colour), (t, dr, dc)
                k += 1
        captured = int((before == 3 - colour).sum() - (after == 3 - colour).sum())
        captured_any |= captured > 0
        assert (word >> 50) & 7 == min(captured, 7)
        assert (word >> 53) & 15 == min(int(liberty_map(after)[pos]), 15)
    assert captured_any, "the test game should contain captures"
    assert not features[len(moves) :].any()


def test_version_2_keeps_version_1_scalars():
    moves = _fighting_game(seed=3)
    v1, v2 = move_features([moves], 1)[0], move_features([moves], 2)[0]
    np.testing.assert_array_equal(v1[:, 0] >> 50, v2[:, 0] >> 50)


def test_features_truncate_long_games():
    moves = _spread_game(0)
    short = move_features([moves], 1, max_moves=10)
    assert short.shape == (1, 10, 1)
    np.testing.assert_array_equal(short[0], move_features([moves], 1)[0, :10])


@pytest.mark.parametrize("exact", [0, 1, 2])
def test_forward_and_backward(exact):
    model = MoveSequenceModel(5, exact_features=exact, **SMALL)
    games = [_spread_game(0), _spread_game(1)[:25]]
    moves = torch.from_numpy(pad_games(games, 40)).long()
    features = torch.from_numpy(move_features(games, exact, 40)) if exact else None
    black, handicap = torch.tensor([True, False]), torch.tensor([False, True])

    embeddings = model.encode(moves, black, handicap, features)
    logits = model.logits(embeddings, torch.tensor([1, 2]))

    assert embeddings.shape == (2, 16)
    assert logits.shape == (2, 5)
    logits.mean().backward()


def test_exact_model_refuses_to_run_without_features():
    model = MoveSequenceModel(3, exact_features=1, **SMALL)
    moves = torch.from_numpy(pad_games([_spread_game(0)], 40)).long()
    with pytest.raises(ValueError, match="exact move features"):
        model.encode(moves, torch.tensor([True]), torch.tensor([False]))


def test_padding_does_not_change_the_embedding():
    model = MoveSequenceModel(3, exact_features=1, **SMALL).eval()
    game = _fighting_game(seed=5, n_moves=30)
    black, handicap = np.array([True]), np.array([False])
    short = embed_games(model, pad_games([game], 40), black, handicap, move_features([game], 1, 40))
    long = embed_games(model, pad_games([game], 80), black, handicap, move_features([game], 1, 80))
    np.testing.assert_allclose(short, long, atol=1e-5)


@pytest.mark.parametrize("exact", [1, 2])
def test_d4_argument_equals_transforming_the_game(exact):
    """``d4`` must permute the stored windows exactly as a replay of the turned game would."""
    model = MoveSequenceModel(3, exact_features=exact, **SMALL).eval()
    game = _fighting_game(seed=7, n_moves=60)
    moves = torch.from_numpy(pad_games([game], 64)).long()
    features = torch.from_numpy(move_features([game], exact, 64))
    black, handicap = torch.tensor([False]), torch.tensor([False])
    for k in range(8):
        turned = model.d4_points[k][torch.from_numpy(game.astype(np.int64))].numpy()
        with torch.no_grad():
            via_argument = model.encode(moves, black, handicap, features, torch.tensor([k]))
            via_replay = model.encode(
                torch.from_numpy(pad_games([turned], 64)).long(),
                black,
                handicap,
                torch.from_numpy(move_features([turned], exact, 64)),
            )
        torch.testing.assert_close(via_argument, via_replay, atol=1e-5, rtol=0)


def test_checkpoint_round_trip_and_prototype_format(tmp_path):
    model = MoveSequenceModel(4, exact_features=1, approx_patch=False, **SMALL)
    save_checkpoint(tmp_path / "new.pt", model)
    loaded = load_checkpoint(tmp_path / "new.pt", torch.device("cpu"))
    assert loaded.kwargs == model.kwargs

    # The first prototype stored its settings under other names and the ArcFace
    # weight at the top level; those checkpoints must stay usable.
    state = {
        ("weight" if key == "identity_head.weight" else key): value
        for key, value in model.state_dict().items()
    }
    settings = {"d": 16, "layers": 1, "heads": 4, "ffn": 32, "dropout": 0.0, "patch": 0, "exact": 1}
    torch.save({"state": state, "n_players": 4, "cfg": settings}, tmp_path / "old.pt")
    old = load_checkpoint(tmp_path / "old.pt", torch.device("cpu"))
    sgfs = [moves_to_sgf(_spread_game(g)) for g in range(2)]
    np.testing.assert_allclose(
        encode_sgfs(old, sgfs, ["B", "W"]), encode_sgfs(loaded, sgfs, ["B", "W"]), atol=1e-6
    )


def test_encoding_does_not_depend_on_batching():
    model = MoveSequenceModel(3, exact_features=1, **SMALL).eval()
    sgfs = [moves_to_sgf(_spread_game(g)[: 20 + 5 * g]) for g in range(3)]
    colors = ["B", "W", "B"]
    together = encode_sgfs(model, sgfs, colors, batch_size=2)
    alone = np.concatenate([encode_sgfs(model, [s], [c]) for s, c in zip(sgfs, colors)])
    np.testing.assert_allclose(together, alone, atol=1e-5)


def test_prototype_scores_pick_the_owner():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(4, 8))
    owner = np.repeat(np.arange(4), 6)
    gallery = centres[owner] + 0.05 * rng.normal(size=(24, 8))
    black = np.tile([True, False], 12)
    queries = centres[[2, 2, 0]] + 0.05 * rng.normal(size=(3, 8))
    scores = prototype_scores(
        gallery,
        owner,
        black,
        queries,
        np.array([0, 0, 1]),
        np.array([True, False, True]),
        4,
        hubness_k=5,
    )
    assert scores.shape == (2, 4)
    assert scores.argmax(1).tolist() == [2, 0]


def test_game_batch_reads_colour_and_handicap():
    sgfs = [moves_to_sgf(_spread_game(0), handicap=1), moves_to_sgf(_spread_game(1), handicap=0)]
    batch = GameBatch.from_sgfs(sgfs, ["W", "B"], exact_features=2, max_moves=48)
    assert batch.moves.shape == (2, 48)
    assert batch.moves[0, N_MOVES] == PAD
    assert batch.black.tolist() == [False, True]
    assert batch.handicap.tolist() == [True, False]
    assert batch.features.shape == (2, 48, 2)


def test_eval_games_embeddings_reproduce_scores_and_save_layout(tmp_path):
    sgfs = [moves_to_sgf(_spread_game(g)) for g in range(5)]
    batch = lambda rows, colours: GameBatch.from_sgfs(  # noqa: E731
        [sgfs[r] for r in rows], colours, exact_features=1, max_moves=48
    )
    games = EvalGames(
        candidate_ids=np.array(["a", "b"]),
        question_ids=np.array(["q0", "q1"]),
        truth=np.array(["a", "b"]),
        query_sizes=np.array([1, 2]),
        gallery=batch([0, 1, 2, 3], ["B", "W", "B", "W"]),
        gallery_owner=np.array([0, 0, 1, 1]),
        queries=batch([4, 1, 2], ["B", "W", "B"]),
        query_question=np.array([0, 1, 1]),
    )
    model = MoveSequenceModel(3, exact_features=1, **SMALL).eval()
    gallery, queries = games.embed(model, batch_size=2)
    np.testing.assert_allclose(games.scores_of(gallery, queries), games.scores(model))
    games.save_embeddings(tmp_path / "emb.npz", gallery, queries)
    saved = np.load(tmp_path / "emb.npz")
    np.testing.assert_array_equal(saved["fwd_gal"], gallery)
    assert saved["gal_black"].tolist() == [True, False, True, False]
    assert saved["q_question"].tolist() == [0, 1, 1]
    assert saved["cids"].tolist() == ["a", "b"]
    assert saved["gal_hd1"].tolist() == [False] * 4
    assert "opp_gal" not in saved

    # the opponent side is the same games embedded from the other colour
    opp_gallery, opp_queries = games.embed_opponents(model, batch_size=2)
    flipped = GameBatch.from_sgfs([sgfs[r] for r in [0, 1, 2, 3]], ["W", "B", "W", "B"], 1, 48)
    np.testing.assert_allclose(opp_gallery, flipped.embed(model, batch_size=2), atol=1e-6)
    assert not np.allclose(opp_gallery, gallery)
    games.save_embeddings(tmp_path / "opp.npz", gallery, queries, (opp_gallery, opp_queries))
    saved = np.load(tmp_path / "opp.npz")
    np.testing.assert_array_equal(saved["opp_q"], opp_queries)
    assert saved["q_hd1"].shape == (3,)


@pytest.fixture
def cfg(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    np.concatenate([_spread_game(g) for g in range(N_GAMES)]).tofile(root / "moves.u16")
    (np.arange(N_GAMES + 1, dtype=np.int64) * N_MOVES).tofile(root / "offsets.i64")
    pd.DataFrame(
        {
            "player_id": [f"p{g % 2}" for g in range(N_GAMES)],
            "game_id": [f"g{g}" for g in range(N_GAMES)],
            "rank": ["1D"] * N_GAMES,
            "color": ["B" if g % 2 == 0 else "W" for g in range(N_GAMES)],
            "n_moves": [N_MOVES] * N_GAMES,
            "player_idx": [g % 2 for g in range(N_GAMES)],
            "rank_idx": [RANKS.index("1D")] * N_GAMES,
            "hd": [0, 1, 0, 0, 1, 0],
        }
    ).to_parquet(root / "meta.parquet", index=False)
    splits = tmp_path / "splits.csv"
    pd.DataFrame(
        {"player_idx": [0, 1], "split": ["train", "train"], "is_candidate": [False, False]}
    ).to_csv(splits, index=False)
    return Config(
        {
            "seed": 0,
            "data": {"store_dir": str(root)},
            "split": {"path": str(splits)},
            "moveseq": {**SMALL, "exact_features": 1, "max_moves": 48},
            "train": {
                "device": "cpu",
                "epochs": 2,
                "batch_size": 2,
                "warmup_steps": 1,
                "val_games": 1,
                "log_every": 1,
                "eval_every_epochs": 0,
                "d4": True,
                "feature_cache": str(tmp_path / "features.npy"),
                "checkpoint_every_epochs": 1,
                "checkpoint_dir": str(tmp_path / "ckpt"),
                "checkpoint": str(tmp_path / "ckpt" / "final.pt"),
            },
        }
    )


def test_train_writes_a_loadable_checkpoint(cfg, tmp_path):
    output = train_moveseq(cfg)

    model = load_checkpoint(output, torch.device("cpu"))
    assert model.identity_head.weight.shape == (2, 16)
    assert model.max_moves == 48
    assert (tmp_path / "ckpt" / "epoch_001.pt").exists()
    assert (tmp_path / "features_v1.npy").exists()
    embeddings = encode_sgfs(model, [moves_to_sgf(_spread_game(0))], ["B"])
    assert embeddings.shape == (1, 16)
    assert np.isfinite(embeddings).all()


def test_player_splits_adds_the_players_of_other_splits(cfg, tmp_path):
    pd.DataFrame(
        {"player_idx": [0, 1], "split": ["train", "val"], "is_candidate": [False, False]}
    ).to_csv(cfg.get_path("split.path"), index=False)
    only_train = load_checkpoint(train_moveseq(cfg), torch.device("cpu"))
    assert only_train.identity_head.weight.shape == (1, 16)

    cfg["train"]["player_splits"] = ["train", "val"]
    cfg["train"]["checkpoint"] = str(tmp_path / "tv" / "final.pt")
    cfg["train"]["checkpoint_dir"] = str(tmp_path / "tv")
    both = load_checkpoint(train_moveseq(cfg), torch.device("cpu"))
    assert both.identity_head.weight.shape == (2, 16)


def test_unknown_model_setting_is_an_error(cfg):
    cfg["moveseq"]["layer"] = 2
    with pytest.raises(ValueError, match="unknown moveseq settings"):
        train_moveseq(cfg)


def test_feature_cache_is_rebuilt_for_other_rows(cfg, tmp_path):
    store = GameStore.open(cfg.get_path("data.store_dir"))
    cache = tmp_path / "cache.npy"
    first = np.array(store_features(store, np.array([0, 1, 2]), 1, 48, cache))
    again = np.array(store_features(store, np.array([0, 1, 2]), 1, 48, cache))
    other = np.array(store_features(store, np.array([3, 4]), 1, 48, cache))

    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(first, move_features([_spread_game(g) for g in range(3)], 1, 48))
    np.testing.assert_array_equal(other, move_features([_spread_game(g) for g in (3, 4)], 1, 48))


def test_prototype_loss_matches_a_direct_computation():
    torch.manual_seed(0)
    embeddings = torch.randn(3 * 4, 8)
    loss = prototype_loss(embeddings, per_player=4, temperature=0.1)

    e = torch.nn.functional.normalize(embeddings, dim=-1).view(3, 4, 8)
    total = 0.0
    for j in range(3):
        for i in range(4):
            sims = []
            for k in range(3):
                games = [e[k, m] for m in range(4) if not (k == j and m == i)]
                centre = torch.nn.functional.normalize(torch.stack(games).sum(0), dim=0)
                sims.append(torch.dot(e[j, i], centre))
            logits = torch.stack(sims) / 0.1
            total += -torch.log_softmax(logits, 0)[j]
    assert loss.item() == pytest.approx(total.item() / 12, rel=1e-5)


def test_prototype_loss_is_low_when_players_separate():
    centres = torch.eye(4)
    separated = centres.repeat_interleave(3, 0) + 0.01 * torch.randn(12, 4)
    mixed = torch.randn(12, 4)
    assert prototype_loss(separated, 3, 0.05) < 0.01 < prototype_loss(mixed, 3, 0.05)


def test_player_batches_group_distinct_games_of_distinct_players():
    targets = np.array([0] * 10 + [1] * 5 + [2] * 2 + [3] * 7)
    sampler = PlayerBatches(targets, players=3, per_player=3, seed=0)
    for _ in range(50):
        index = sampler.sample()
        groups = targets[index].reshape(3, 3)
        assert (groups == groups[:, :1]).all()
        assert len(set(groups[:, 0])) == 3
        assert 2 not in groups
        assert len(set(index)) == 9
    with pytest.raises(ValueError, match="only 3 players"):
        PlayerBatches(targets, players=4, per_player=3, seed=0)


def test_player_batches_can_draw_players_uniformly():
    targets = np.array([0] * 90 + [1] * 5 + [2] * 5)
    seen = {
        uniform: np.bincount(
            np.concatenate(
                [targets[PlayerBatches(targets, 1, 2, s, uniform).sample()] for s in range(600)]
            ),
            minlength=3,
        )
        for uniform in (False, True)
    }
    assert seen[False][0] > 0.8 * seen[False].sum()
    assert np.allclose(seen[True] / seen[True].sum(), 1 / 3, atol=0.06)


def test_prototype_finetune_starts_from_a_checkpoint(cfg, tmp_path):
    first = train_moveseq(cfg)
    start = load_checkpoint(first, torch.device("cpu")).state_dict()
    cfg["train"].update(
        {
            "init_checkpoint": str(first),
            "epochs": 1,
            "learning_rate": 0.0,
            "lr_schedule": "none",
            "checkpoint": str(tmp_path / "pf" / "final.pt"),
            "proto": {
                "players": 2,
                "games_per_player": 2,
                "arcface_weight": 0.5,
                "sampling": "players",
            },
        }
    )
    tuned = load_checkpoint(train_moveseq(cfg), torch.device("cpu")).state_dict()
    # Zero learning rate: the weights must be exactly the loaded ones.
    for key, value in start.items():
        torch.testing.assert_close(tuned[key], value)

    cfg["moveseq"]["dim"] = 32
    with pytest.raises(ValueError, match="was trained with"):
        train_moveseq(cfg)


def _external_store(root, n_players=3, games_each=2):
    """A store shaped like build-external's output."""
    root.mkdir()
    n = n_players * games_each
    np.concatenate([_spread_game(g + 10) for g in range(n)]).tofile(root / "moves.u16")
    (np.arange(n + 1, dtype=np.int64) * N_MOVES).tofile(root / "offsets.i64")
    pd.DataFrame(
        {
            "player_id": [f"fox:p{g // games_each}" for g in range(n)],
            "game_id": [f"1d:{g}" for g in range(n)],
            "rank": ["3段"] * n,
            "color": ["B" if g % 2 == 0 else "W" for g in range(n)],
            "hd": [g % 2 for g in range(n)],
            "n_moves": [N_MOVES] * n,
            "player_idx": [g // games_each for g in range(n)],
            "rank_idx": [-1] * n,
        }
    ).to_parquet(root / "meta.parquet", index=False)
    return root


def test_external_players_become_extra_classes(cfg, tmp_path):
    cfg["train"].update(
        {
            "extra_store": str(_external_store(tmp_path / "fox")),
            "extra_players": 2,
            "extra_seed": 1,
            "d4": False,
        }
    )
    model = load_checkpoint(train_moveseq(cfg), torch.device("cpu"))
    assert model.identity_head.weight.shape == (2 + 2, 16)
    # The external games' features are cached next to their store.
    assert (tmp_path / "fox" / "features_v1.npy").exists()
    assert (tmp_path / "fox" / "features_v1.rows.npy").exists()

    cfg["train"]["extra_players"] = "all"
    model = load_checkpoint(train_moveseq(cfg), torch.device("cpu"))
    assert model.identity_head.weight.shape == (2 + 3, 16)

    cfg["train"]["extra_players"] = 4
    with pytest.raises(ValueError, match="holds 3 players"):
        train_moveseq(cfg)


def test_extra_games_per_epoch_trains_every_external_player(cfg, tmp_path):
    cfg["train"].update(
        {
            "extra_store": str(_external_store(tmp_path / "fox")),
            "extra_players": "all",
            "extra_games_per_epoch": 2,
            "epochs": 3,
            "d4": False,
        }
    )
    model = load_checkpoint(train_moveseq(cfg), torch.device("cpu"))
    # All three external players get a class even though an epoch sees two games.
    assert model.identity_head.weight.shape == (2 + 3, 16)
    # The features of every external game are cached once, a draw is read from there.
    assert len(np.load(tmp_path / "fox" / "features_v1.rows.npy")) == 6

    cfg["train"]["extra_games_per_epoch"] = 7
    with pytest.raises(ValueError, match="extra_games_per_epoch must be 1..6"):
        train_moveseq(cfg)
    cfg["train"]["extra_games_per_epoch"] = 2
    cfg["train"]["proto"] = {"players": 2, "games_per_player": 2}
    with pytest.raises(ValueError, match="does not work with train.proto"):
        train_moveseq(cfg)


def test_extra_games_draws_whole_players(cfg, tmp_path):
    cfg["train"].update({"extra_store": str(_external_store(tmp_path / "fox")), "extra_players": 2})
    extra = extra_games(cfg, first_class=5, seed=0)
    assert extra.n_players == 2
    assert sorted(set(extra.targets.tolist())) == [5, 6]
    owners = GameStore.open(tmp_path / "fox").meta["player_idx"].to_numpy()[extra.rows]
    # Every chosen player brings both of their games.
    assert len(extra.rows) == 4 and len(set(owners.tolist())) == 2
    cfg["train"]["extra_players"] = 0
    assert extra_games(cfg, first_class=5, seed=0) is None


def test_weight_average_follows_the_model():
    model = nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.zero_()
    average = WeightAverage(model, 0.99)
    with torch.no_grad():
        model.weight.fill_(1.0)
    average.update(model)  # warm-up decay min(0.99, 2 / 11)
    expected = 1.0 - 2 / 11
    torch.testing.assert_close(average.model.weight, torch.full((1, 2), expected))
    assert not average.model.weight.requires_grad
    assert model.weight.requires_grad


def test_weight_average_rejects_a_bad_decay():
    with pytest.raises(ValueError, match="ema_decay"):
        WeightAverage(nn.Linear(2, 1), 1.0)


def test_train_with_weight_average_saves_the_average(cfg):
    plain = load_checkpoint(train_moveseq(cfg), torch.device("cpu"))
    cfg["train"]["ema_decay"] = 0.9
    averaged = load_checkpoint(train_moveseq(cfg), torch.device("cpu"))

    # Same seed and data: only the saved weights differ, and both still encode.
    assert not torch.equal(plain.identity_head.weight, averaged.identity_head.weight)
    embeddings = encode_sgfs(averaged, [moves_to_sgf(_spread_game(0))], ["B"])
    assert np.isfinite(embeddings).all()


def test_resume_dir_carries_on_where_the_run_stopped(cfg, tmp_path):
    cfg["train"]["epochs"] = 3
    cfg["train"]["ema_decay"] = 0.9

    def train():
        seed_everything(0)  # as the CLI does: the model's initialisation and dropout
        return torch.load(train_moveseq(cfg), weights_only=False)["state"]

    straight = train()
    cfg["train"]["resume_dir"] = str(tmp_path / "resume")
    train()  # leaves resume.pt from epoch 2 behind, as a crash in epoch 3 would
    saved = torch.load(tmp_path / "resume" / "resume.pt", weights_only=False)
    assert saved["epoch"] == 2
    resumed = train()

    for name, tensor in straight.items():
        torch.testing.assert_close(resumed[name], tensor, msg=name)
    cfg["train"]["epochs"] = 4
    with pytest.raises(ValueError, match="steps, not"):
        train_moveseq(cfg)


def test_max_handicap_drops_games_above_it(cfg):
    store = GameStore.open(cfg.get_path("data.store_dir"))
    assert within_handicap(cfg, store).all()  # unset keeps every game
    cfg["train"]["max_handicap"] = 0
    assert within_handicap(cfg, store).tolist() == [True, False, True, True, False, True]
    model = load_checkpoint(train_moveseq(cfg), torch.device("cpu"))
    assert model.identity_head.weight.shape == (2, 16)


def test_max_handicap_needs_the_hd_column(cfg):
    store = GameStore.open(cfg.get_path("data.store_dir"))
    store.meta.drop(columns="hd", inplace=True)
    cfg["train"]["max_handicap"] = 1
    with pytest.raises(ValueError, match="hd column"):
        within_handicap(cfg, store)


def _pool(path, n_players=3, games_each=2):
    """A candidates.csv of ``n_players`` unseen players."""
    rows = [
        {
            "player_id": f"c{p}",
            "sgf_content": moves_to_sgf(_spread_game(20 + p * games_each + g)),
            "color": "B" if g % 2 == 0 else "W",
        }
        for p in range(n_players)
        for g in range(games_each)
    ]
    pd.DataFrame(rows[::-1]).to_csv(path, index=False)
    return path


def test_enroll_appends_candidates_at_their_mean_embedding(cfg, tmp_path):
    first = train_moveseq(cfg)
    start = load_checkpoint(first, torch.device("cpu"))
    cfg["train"].update(
        {
            "init_checkpoint": str(first),
            "enroll": str(_pool(tmp_path / "candidates.csv")),
            "steps": 2,
            "batch_size": 4,
            "learning_rate": 0.0,
            "lr_schedule": "none",
            "d4": False,
            "checkpoint": str(tmp_path / "enrolled" / "final.pt"),
        }
    )
    output = train_moveseq(cfg)
    tuned = load_checkpoint(output, torch.device("cpu"))
    head = tuned.identity_head.weight.detach()
    assert head.shape == (2 + 3, 16)
    # Zero learning rate: the old classes are untouched, the new rows are the inits.
    torch.testing.assert_close(head[:2], start.identity_head.weight)
    candidates = pd.read_csv(tmp_path / "candidates.csv").sort_values("player_id")
    for k, (player_id, games) in enumerate(candidates.groupby("player_id", sort=True)):
        e = encode_sgfs(start, games["sgf_content"].tolist(), games["color"].tolist())
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        direction = torch.nn.functional.normalize(head[2 + k], dim=0).numpy()
        assert direction @ (e.mean(0) / np.linalg.norm(e.mean(0))) > 0.999, player_id
    assert torch.load(output, weights_only=False)["enrolled"] == ["c0", "c1", "c2"]


def test_enroll_trains_on_the_gallery(cfg, tmp_path):
    first = train_moveseq(cfg)
    cfg["train"].update(
        {
            "init_checkpoint": str(first),
            "enroll": str(_pool(tmp_path / "candidates.csv")),
            "steps": 3,
            "batch_size": 4,
            "enroll_batch": 3,
            "checkpoint": str(tmp_path / "enrolled" / "final.pt"),
        }
    )
    tuned = load_checkpoint(train_moveseq(cfg), torch.device("cpu"))
    start = load_checkpoint(first, torch.device("cpu"))
    assert not torch.equal(tuned.identity_head.weight[:2], start.identity_head.weight)


def test_enroll_needs_a_start_and_a_length(cfg, tmp_path):
    first = train_moveseq(cfg)
    cfg["train"]["steps"] = 2
    with pytest.raises(ValueError, match="only for train.enroll"):
        train_moveseq(cfg)
    cfg["train"]["enroll"] = str(_pool(tmp_path / "candidates.csv"))
    with pytest.raises(ValueError, match="init_checkpoint"):
        train_moveseq(cfg)
    cfg["train"].update({"init_checkpoint": str(first), "steps": None})
    with pytest.raises(ValueError, match="needs train.steps"):
        train_moveseq(cfg)


def test_causal_tokens_ignore_later_moves():
    model = MoveSequenceModel(3, exact_features=1, **SMALL).eval()
    game = _fighting_game(seed=3, n_moves=30)
    changed = game.copy()
    changed[20:] = _fighting_game(seed=4, n_moves=30)[20:]
    black, handicap = torch.tensor([True, True]), torch.tensor([False, False])
    moves = torch.from_numpy(pad_games([game, changed], 40)).long()
    features = torch.from_numpy(move_features([game, changed], 1, 40))
    with torch.no_grad():
        causal, _ = model.encode_tokens(moves, black, handicap, features, causal=True)
        full, _ = model.encode_tokens(moves, black, handicap, features)
    torch.testing.assert_close(causal[0, :20], causal[1, :20])
    assert not torch.allclose(full[0, :20], full[1, :20])


def test_encode_is_the_mean_of_the_players_tokens():
    model = MoveSequenceModel(3, exact_features=1, **SMALL).eval()
    games = [_spread_game(0), _spread_game(1)[:25]]
    moves = torch.from_numpy(pad_games(games, 40)).long()
    features = torch.from_numpy(move_features(games, 1, 40))
    black, handicap = torch.tensor([True, False]), torch.tensor([False, True])
    with torch.no_grad():
        hidden, mine = model.encode_tokens(moves, black, handicap, features)
        weight = mine.float()[..., None]
        expected = model.out_norm((hidden * weight).sum(1) / weight.sum(1))
        torch.testing.assert_close(model.encode(moves, black, handicap, features), expected)


def test_next_move_targets_are_the_following_moves():
    model = MoveSequenceModel(3, exact_features=0, **SMALL).eval()
    head = torch.nn.Linear(16, 361)
    games = [_spread_game(0)[:10], _spread_game(1)[:6]]
    moves = torch.from_numpy(pad_games(games, 12)).long()
    logits, played = next_move_logits(
        model, head, moves, torch.tensor([True, False]), torch.tensor([False, False])
    )
    assert logits.shape == (9 + 5, 361)
    np.testing.assert_array_equal(
        played.numpy(), np.concatenate([games[0][1:], games[1][1:]]).astype(np.int64)
    )


def test_next_move_pretraining_then_arcface_init(cfg, tmp_path):
    cfg["train"].update(
        {
            "objective": "nextmove",
            "d4": False,
            "checkpoint_hours": 1e-9,
            "min_hourly_gain": 2.0,
            "checkpoint": str(tmp_path / "pre" / "final.pt"),
        }
    )
    pre = train_moveseq(cfg)
    # Two checks are needed before a gain can be measured; a gain of 2 is never met.
    assert (tmp_path / "ckpt" / "hour_01.pt").exists()
    assert (tmp_path / "ckpt" / "hour_02.pt").exists()
    assert not (tmp_path / "ckpt" / "hour_03.pt").exists()
    assert torch.load(pre, weights_only=False)["objective"] == "nextmove"
    start = load_checkpoint(pre, torch.device("cpu")).state_dict()
    cfg["train"].update(
        {
            "objective": "arcface",
            "init_checkpoint": str(pre),
            "epochs": 1,
            "learning_rate": 0.0,
            "lr_schedule": "none",
            "checkpoint": str(tmp_path / "arc" / "final.pt"),
        }
    )
    tuned = load_checkpoint(train_moveseq(cfg), torch.device("cpu")).state_dict()
    for key, value in start.items():
        torch.testing.assert_close(tuned[key], value)


def test_init_skip_head_starts_from_other_players(cfg, tmp_path):
    cfg["train"].update(
        {"objective": "nextmove", "d4": False, "checkpoint": str(tmp_path / "pre" / "final.pt")}
    )
    pre = train_moveseq(cfg)
    # Pretend the checkpoint was trained on five players instead of two.
    saved = torch.load(pre, weights_only=False)
    head = saved["state"]["identity_head.weight"]
    saved["state"]["identity_head.weight"] = torch.randn(5, head.shape[1])
    torch.save(saved, pre)
    encoder = {k: v for k, v in saved["state"].items() if not k.startswith("identity_head.")}
    cfg["train"].update(
        {
            "objective": "arcface",
            "init_checkpoint": str(pre),
            "epochs": 1,
            "learning_rate": 0.0,
            "lr_schedule": "none",
            "checkpoint": str(tmp_path / "arc" / "final.pt"),
        }
    )
    with pytest.raises(RuntimeError, match="identity_head"):
        train_moveseq(cfg)
    cfg["train"]["init_skip_head"] = True
    tuned = load_checkpoint(train_moveseq(cfg), torch.device("cpu")).state_dict()
    assert tuned["identity_head.weight"].shape[0] == 2
    for key, value in encoder.items():
        torch.testing.assert_close(tuned[key], value)


def test_frozen_encoder_trains_only_the_saved_next_move_head(cfg, tmp_path):
    cfg["train"].update(
        {"objective": "nextmove", "d4": False, "checkpoint": str(tmp_path / "pre" / "final.pt")}
    )
    pre = train_moveseq(cfg)
    saved = torch.load(pre, weights_only=False)
    assert set(saved["next_head"]) == {"0.weight", "0.bias", "1.weight", "1.bias"}
    assert 0.0 <= saved["next_move_top1"] <= 1.0
    cfg["train"].update(
        {
            "init_checkpoint": str(pre),
            "freeze_encoder": True,
            "learning_rate": 0.01,
            "checkpoint": str(tmp_path / "head" / "final.pt"),
        }
    )
    head = torch.load(train_moveseq(cfg), weights_only=False)
    for key, value in saved["state"].items():
        torch.testing.assert_close(head["state"][key], value)
    assert not torch.equal(head["next_head"]["1.weight"], saved["next_head"]["1.weight"])
    # A head started from the saved one at learning rate 0 stays exactly that head.
    cfg["train"].update(
        {
            "init_next_head": str(pre),
            "learning_rate": 0.0,
            "lr_schedule": "none",
            "checkpoint": str(tmp_path / "same" / "final.pt"),
        }
    )
    same = torch.load(train_moveseq(cfg), weights_only=False)
    for key, value in saved["next_head"].items():
        torch.testing.assert_close(same["next_head"][key], value)


def test_next_head_options_need_next_move_objective(cfg):
    cfg["train"]["freeze_encoder"] = True
    with pytest.raises(ValueError, match="need train.objective=nextmove"):
        train_moveseq(cfg)


def test_enroll_rejects_next_move_objective(cfg, tmp_path):
    first = train_moveseq(cfg)
    cfg["train"].update(
        {
            "objective": "nextmove",
            "d4": False,
            "init_checkpoint": str(first),
            "enroll": str(_pool(tmp_path / "candidates.csv")),
            "steps": 2,
        }
    )
    with pytest.raises(ValueError, match="objective=arcface only"):
        train_moveseq(cfg)


def test_next_move_pretraining_stops_at_max_hours(cfg, tmp_path):
    cfg["train"].update({"objective": "nextmove", "d4": False, "max_hours": 0.0})
    train_moveseq(cfg)
    assert not (tmp_path / "ckpt" / "epoch_001.pt").exists()


def test_next_move_pretraining_rejects_d4(cfg):
    cfg["train"]["objective"] = "nextmove"
    with pytest.raises(ValueError, match="without train.proto and train.d4"):
        train_moveseq(cfg)
    cfg["train"]["objective"] = "both"
    with pytest.raises(ValueError, match="arcface or nextmove"):
        train_moveseq(cfg)


def _teacher(gamma=1.0, seed=0):
    torch.manual_seed(seed)
    encoder = MoveSequenceModel(3, exact_features=1, **SMALL)
    head = torch.nn.Sequential(torch.nn.LayerNorm(16), torch.nn.Linear(16, 361))
    return PoolTeacher(encoder, head, gamma)


def test_pool_teacher_probability_is_the_causal_chance_of_the_played_move():
    teacher = _teacher()
    games = [_spread_game(0)[:10], _spread_game(1)[:6]]
    moves = torch.from_numpy(pad_games(games, 12)).long()
    black, handicap = torch.tensor([True, False]), torch.tensor([False, False])
    features = torch.from_numpy(move_features(games, 1, 12))
    p = teacher.probability(moves, black, handicap, features)
    with torch.no_grad():
        hidden, _ = teacher.encoder.encode_tokens(moves, black, handicap, features, causal=True)
        logp = torch.log_softmax(teacher.head(hidden).float(), -1)
    assert p.shape == moves.shape and (p[:, 0] == 0).all()
    assert (p[1, 6:] == 0).all() and (p[0, 10:] == 0).all()
    torch.testing.assert_close(p[0, 4], logp[0, 3, games[0][4]].exp())
    torch.testing.assert_close(p[1, 5], logp[1, 4, games[1][5]].exp())


def test_pool_teacher_weights_the_mean_of_the_players_tokens():
    model = MoveSequenceModel(3, exact_features=1, **SMALL).eval()
    games = [_spread_game(0), _spread_game(1)[:25]]
    moves = torch.from_numpy(pad_games(games, 40)).long()
    features = torch.from_numpy(move_features(games, 1, 40))
    black, handicap = torch.tensor([True, False]), torch.tensor([False, True])
    plain = model.encode(moves, black, handicap, features)
    teacher = _teacher(gamma=2.0)
    attach_pool_teacher(model, teacher)
    with torch.no_grad():
        hidden, mine = model.encode_tokens(moves, black, handicap, features)
        w = mine.float() * (1 - teacher.probability(moves, black, handicap, features)) ** 2
        expected = model.out_norm((hidden * w[..., None]).sum(1) / w.sum(1)[..., None])
        torch.testing.assert_close(model.encode(moves, black, handicap, features), expected)
    assert not torch.allclose(model.encode(moves, black, handicap, features), plain)
    teacher.gamma = 0.0
    torch.testing.assert_close(model.encode(moves, black, handicap, features), plain)
    # The teacher is not part of the model's parameters or state.
    assert len(model.state_dict()) == len(
        MoveSequenceModel(3, exact_features=1, **SMALL).state_dict()
    )
    attach_pool_teacher(model, None)
    torch.testing.assert_close(model.encode(moves, black, handicap, features), plain)


def test_pool_weight_teacher_trains_and_comes_back_with_the_checkpoint(cfg, tmp_path):
    cfg["train"].update(
        {"objective": "nextmove", "d4": False, "checkpoint": str(tmp_path / "pre" / "final.pt")}
    )
    pre = train_moveseq(cfg)
    teacher_state = torch.load(pre, weights_only=False)["state"]
    cfg["train"].update(
        {
            "objective": "arcface",
            "init_checkpoint": str(pre),
            "pool_weight_teacher": str(pre),
            "pool_gamma": 0.5,
            "checkpoint": str(tmp_path / "arc" / "final.pt"),
        }
    )
    out = train_moveseq(cfg)
    saved = torch.load(out, weights_only=False)
    assert saved["pool_teacher"] == {"path": str(pre), "gamma": 0.5}
    model = load_checkpoint(out, torch.device("cpu"))
    teacher = model.pool_teacher
    assert teacher.gamma == 0.5
    for key, value in teacher_state.items():
        torch.testing.assert_close(teacher.encoder.state_dict()[key], value)
    assert not any(k.startswith("pool_teacher") for k in saved["state"])


def test_pool_weight_teacher_needs_arcface(cfg, tmp_path):
    cfg["train"].update({"objective": "nextmove", "d4": False, "pool_weight_teacher": "x.pt"})
    with pytest.raises(ValueError, match="pool_weight_teacher works with train.objective=arcface"):
        train_moveseq(cfg)
