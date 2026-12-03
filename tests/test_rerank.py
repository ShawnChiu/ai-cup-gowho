"""Top-k reranker: encoder tokens, the cross-attention model, episodes and training."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from gowho.data import RANKS  # noqa: E402
from gowho.moveseq.evaluation import EvalGames, GameBatch  # noqa: E402
from gowho.moveseq.features import move_features  # noqa: E402
from gowho.moveseq.inference import save_checkpoint  # noqa: E402
from gowho.moveseq.model import MoveSequenceModel, pad_games  # noqa: E402
from gowho.rerank.model import RerankModel, pad_tokens  # noqa: E402
from gowho.rerank.scoring import combine_rerank, rerank_scores, top_k_candidates  # noqa: E402
from gowho.rerank.tokens import own_move_tokens  # noqa: E402
from gowho.rerank.training import EpisodeSampler, load_reranker, train_reranker  # noqa: E402
from gowho.utils.config import Config  # noqa: E402

SMALL = {"dim": 16, "layers": 1, "heads": 4, "ffn": 32, "dropout": 0.0, "max_moves": 48}
N_MOVES = 40


def _game(seed: int) -> np.ndarray:
    return ((np.arange(N_MOVES) * 7 + seed) % 361).astype(np.uint16)


def _inputs(n: int = 3):
    games = [_game(g) for g in range(n)]
    moves = torch.from_numpy(pad_games(games, 48)).long()
    black = torch.tensor([True, False, True][:n])
    handicap = torch.zeros(n, dtype=torch.bool)
    features = torch.from_numpy(move_features(games, 1, 48))
    return moves, black, handicap, features


def test_encode_is_the_pooled_tokens():
    torch.manual_seed(0)
    model = MoveSequenceModel(4, **SMALL).eval()
    moves, black, handicap, features = _inputs()
    with torch.no_grad():
        hidden, own = model.encode_tokens(moves, black, handicap, features)
        pooled = torch.stack([hidden[i][own[i]].mean(0) for i in range(len(moves))])
        assert torch.allclose(
            model.encode(moves, black, handicap, features), model.out_norm(pooled), atol=1e-5
        )
    # Black's moves are the even plies, White's the odd ones; padding is never "own".
    assert own[0, :N_MOVES].tolist() == [t % 2 == 0 for t in range(N_MOVES)]
    assert own[1, :N_MOVES].tolist() == [t % 2 == 1 for t in range(N_MOVES)]
    assert not own[:, N_MOVES:].any()


def test_own_move_tokens_keep_one_vector_per_own_move():
    torch.manual_seed(0)
    model = MoveSequenceModel(4, **SMALL)
    moves, black, handicap, features = _inputs()
    tokens = own_move_tokens(
        model, moves.numpy(), black.numpy(), handicap.numpy(), features.numpy(), batch_size=2
    )
    assert [t.shape for t in tokens] == [(N_MOVES // 2, 16)] * 3
    assert tokens[0].dtype == torch.float16


def test_grid_matches_aligned_pairs_and_ignores_padding():
    torch.manual_seed(0)
    model = RerankModel(16, dim=8, layers=2, heads=2, ffn=16).eval()
    q_sets = [torch.randn(5, 16), torch.randn(3, 16)]
    g_sets = [torch.randn(7, 16), torch.randn(4, 16), torch.randn(9, 16)]
    q, q_mask = pad_tokens(q_sets)
    g, g_mask = pad_tokens(g_sets)
    with torch.no_grad():
        grid = model.grid(q, q_mask, g, g_mask)
        assert grid.shape == (2, 3)
        for i in range(2):
            for j in range(3):
                alone = model(
                    q_sets[i][None],
                    torch.ones(1, len(q_sets[i]), dtype=torch.bool),
                    g_sets[j][None],
                    torch.ones(1, len(g_sets[j]), dtype=torch.bool),
                )
                assert torch.allclose(grid[i, j], alone[0], atol=1e-5)


def test_pad_tokens_limit_draws_a_subset():
    sets = [torch.arange(10.0)[:, None], torch.arange(3.0)[:, None]]
    out, mask = pad_tokens(sets, limit=4, generator=torch.Generator().manual_seed(0))
    assert out.shape == (2, 4, 1)
    assert mask.sum(1).tolist() == [4, 3]
    assert len(set(out[0, :, 0].tolist())) == 4


def test_episodes_are_disjoint_and_owned():
    player_rows = [np.arange(p * 20, p * 20 + 20) for p in range(6)]
    neighbours = np.array([[q for q in range(6) if q != p] for p in range(6)])
    sampler = EpisodeSampler(player_rows, neighbours, players_per_episode=4, gallery_size=10)
    for _ in range(20):
        ep = sampler.sample()
        assert len(set(ep.players.tolist())) == 4
        for p, gallery, query in zip(ep.players, ep.gallery_rows, ep.query_rows):
            assert len(gallery) == 10 and len(query) in (1, 2, 3, 5)
            assert not set(gallery) & set(query)
            assert set(gallery) | set(query) <= set(player_rows[p].tolist())
    with pytest.raises(ValueError, match="fewer than 15 games"):
        EpisodeSampler([np.arange(14)] * 6, neighbours, players_per_episode=4)


def test_combine_keeps_unreranked_candidates_below_the_top_k():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(30, 12))
    columns = top_k_candidates(base, 4)
    assert (np.take_along_axis(base, columns, 1) == -np.sort(-base, 1)[:, :4]).all()
    rerank = np.full(base.shape, np.nan)
    np.put_along_axis(rerank, columns, rng.normal(size=columns.shape) * 5, 1)
    combined = combine_rerank(base, rerank, weight=2.0, scale=1.0)
    for i in range(len(base)):
        others = np.setdiff1d(np.arange(12), columns[i])
        assert combined[i, others].max() <= combined[i, columns[i]].min() + 1e-12


N_PLAYERS = 6
GAMES_PER_PLAYER = 16


@pytest.fixture
def cfg(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    n = N_PLAYERS * GAMES_PER_PLAYER
    np.concatenate([_game(g) for g in range(n)]).tofile(root / "moves.u16")
    (np.arange(n + 1, dtype=np.int64) * N_MOVES).tofile(root / "offsets.i64")
    owner = np.arange(n) // GAMES_PER_PLAYER
    pd.DataFrame(
        {
            "player_id": [f"p{p}" for p in owner],
            "game_id": [f"g{g}" for g in range(n)],
            "rank": ["1D"] * n,
            "color": ["B" if g % 2 == 0 else "W" for g in range(n)],
            "n_moves": [N_MOVES] * n,
            "player_idx": owner,
            "rank_idx": [RANKS.index("1D")] * n,
            "hd": [0] * n,
        }
    ).to_parquet(root / "meta.parquet", index=False)
    splits = tmp_path / "splits.csv"
    pd.DataFrame(
        {
            "player_idx": range(N_PLAYERS),
            "split": ["train"] * (N_PLAYERS - 1) + ["val"],
            "is_candidate": [False] * (N_PLAYERS - 1) + [True],
        }
    ).to_csv(splits, index=False)
    torch.manual_seed(0)
    save_checkpoint(tmp_path / "encoder.pt", MoveSequenceModel(4, exact_features=1, **SMALL))
    return Config(
        {
            "seed": 0,
            "data": {"store_dir": str(root)},
            "split": {"path": str(splits)},
            "rerank": {
                "encoder": str(tmp_path / "encoder.pt"),
                "dim": 8,
                "layers": 1,
                "heads": 2,
                "ffn": 16,
            },
            "train": {
                "device": "cpu",
                "steps": 3,
                "players_per_episode": 3,
                "neighbours": 3,
                "proto_games": 4,
                "query_tokens": 16,
                "gallery_tokens": 64,
                "warmup_steps": 1,
                "log_every": 1,
                "checkpoint_every_steps": 2,
                "feature_cache": str(tmp_path / "features.npy"),
                "checkpoint_dir": str(tmp_path / "ckpt"),
                "checkpoint": str(tmp_path / "ckpt" / "final.pt"),
            },
        }
    )


def test_train_then_rerank_a_mock_set(cfg, tmp_path):
    out = train_reranker(cfg)
    assert (tmp_path / "ckpt" / "step_000002.pt").exists()
    reranker = load_reranker(out, torch.device("cpu"))
    # Only training players went into the episodes: player 5 (val) has no rows in the cache.
    cached_rows = np.load(tmp_path / "features_v1.rows.npy")
    assert cached_rows.max() < (N_PLAYERS - 1) * GAMES_PER_PLAYER

    encoder = MoveSequenceModel(4, exact_features=1, **SMALL)
    encoder.load_state_dict(torch.load(tmp_path / "encoder.pt", weights_only=False)["state"])
    sgf_games = [_game(g) for g in range(9)]

    def batch(rows):
        games = [sgf_games[r] for r in rows]
        return GameBatch(
            moves=pad_games(games, 48),
            black=np.array([r % 2 == 0 for r in rows]),
            handicap=np.zeros(len(rows), bool),
            features=move_features(games, 1, 48),
        )

    games = EvalGames(
        candidate_ids=np.array(["a", "b", "c"]),
        question_ids=np.array(["q0", "q1"]),
        truth=np.array(["a", "c"]),
        query_sizes=np.array([1, 2]),
        gallery=batch([0, 1, 2, 3, 4, 5]),
        gallery_owner=np.array([0, 0, 1, 1, 2, 2]),
        queries=batch([6, 7, 8]),
        query_question=np.array([0, 1, 1]),
    )
    base = np.array([[0.9, 0.1, 0.5], [0.2, 0.3, 0.8]])
    scores = rerank_scores(encoder, reranker, games, base, top_k=2)
    assert np.isnan(scores[0, 1]) and np.isnan(scores[1, 0])
    assert np.isfinite(scores[0, [0, 2]]).all() and np.isfinite(scores[1, [1, 2]]).all()
    with pytest.raises(ValueError, match="do not match"):
        rerank_scores(encoder, reranker, games, base[:1], top_k=2)


def test_select_rows_filters_handicap_and_caps_games():

    from gowho.rerank.training import select_rows

    meta = pd.DataFrame({"player_idx": [0, 0, 0, 1, 1, 1, 1, 2], "hd": [0, 2, -1, 1, 1, 0, 3, 5]})
    full = select_rows(meta)
    assert {k: v.tolist() for k, v in full.items()} == {0: [0, 1, 2], 1: [3, 4, 5, 6], 2: [7]}
    even = select_rows(meta, max_handicap=1)
    assert {k: v.tolist() for k, v in even.items()} == {0: [0, 2], 1: [3, 4, 5]}
    capped = select_rows(meta, max_handicap=1, max_games=2, seed=3)
    assert capped[0].tolist() == [0, 2]
    assert (
        len(capped[1]) == 2
        and set(capped[1]) <= {3, 4, 5}
        and capped[1].tolist() == sorted(capped[1])
    )


def test_stem_and_extra_store_train_then_score(cfg, tmp_path):
    from gowho.rerank.training import load_stem

    # A second store: four players of 16 games, numbered like the first.
    extra = tmp_path / "extra"
    extra.mkdir()
    n = 4 * GAMES_PER_PLAYER
    np.concatenate([_game(100 + g) for g in range(n)]).tofile(extra / "moves.u16")
    (np.arange(n + 1, dtype=np.int64) * N_MOVES).tofile(extra / "offsets.i64")
    owner = np.arange(n) // GAMES_PER_PLAYER
    pd.DataFrame(
        {
            "player_id": [f"x{p}" for p in owner],
            "game_id": [f"x{g}" for g in range(n)],
            "rank": ["1D"] * n,
            "color": ["B" if g % 2 else "W" for g in range(n)],
            "n_moves": [N_MOVES] * n,
            "player_idx": owner,
            "rank_idx": [RANKS.index("1D")] * n,
            "hd": [0] * (n - 1) + [3],
        }
    ).to_parquet(extra / "meta.parquet", index=False)
    cfg["rerank"]["stem"] = {"dim": 8, "layers": 1, "heads": 2, "ffn": 16, "dropout": 0.0}
    cfg["train"].update(
        extra_store=str(extra),
        extra_players=3,
        extra_seed=1,
        extra_max_games_per_player=15,
        max_handicap=1,
        extra_feature_cache=str(tmp_path / "extra_features.npy"),
    )
    out = train_reranker(cfg)
    stem = load_stem(out, torch.device("cpu"))
    assert stem is not None and stem.embedding_dim == 8
    assert load_stem(tmp_path / "ckpt" / "step_000002.pt", torch.device("cpu")) is not None
    # The stem was trained: its weights moved away from the seeded initialisation.
    torch.manual_seed(0)
    init = MoveSequenceModel(1, exact_features=1, max_moves=48, **cfg["rerank"]["stem"])
    moved = sum(
        float((a.detach() - b).abs().sum()) for a, b in zip(stem.parameters(), init.parameters())
    )
    assert moved > 0
    # Three of four extra players, at most 15 games each, the HD 3 game dropped.
    extra_rows = np.load(tmp_path / "extra_features_v1.rows.npy")
    assert len(extra_rows) == 3 * 15 and n - 1 not in extra_rows
    reranker = load_reranker(out, torch.device("cpu"))
    assert reranker.kwargs["in_dim"] == 8
    tokens = own_move_tokens(stem, *[x.numpy() for x in _inputs()])
    assert tokens[0].dtype == torch.float16 and tokens[0].shape[1] == 8


def test_own_move_tokens_grad_keeps_the_graph():
    torch.manual_seed(0)
    model = MoveSequenceModel(4, exact_features=1, **SMALL)
    tokens = own_move_tokens(model, *[x.numpy() for x in _inputs()], grad=True)
    assert tokens[0].dtype == torch.float32 and tokens[0].requires_grad
    sum(t.sum() for t in tokens).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert not own_move_tokens(model, *[x.numpy() for x in _inputs()])[0].requires_grad
