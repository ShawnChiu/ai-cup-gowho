"""Style-conditioned move likelihood: causality, the loss, training and scoring."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from gowho.data import RANKS  # noqa: E402
from gowho.moveseq.evaluation import EvalGames, GameBatch  # noqa: E402
from gowho.moveseq.features import move_features  # noqa: E402
from gowho.moveseq.inference import save_checkpoint  # noqa: E402
from gowho.moveseq.model import MoveSequenceModel, pad_games  # noqa: E402
from gowho.stylelik.model import StyleLikModel  # noqa: E402
from gowho.stylelik.scoring import stylelik_scores  # noqa: E402
from gowho.stylelik.training import (  # noqa: E402
    GroupSampler,
    load_model,
    step_loss,
    train_stylelik,
)
from gowho.utils.config import Config  # noqa: E402

SMALL = {"dim": 16, "layers": 1, "heads": 4, "ffn": 32, "dropout": 0.0, "max_moves": 48}
N_MOVES = 40


def _game(seed: int) -> np.ndarray:
    return ((np.arange(N_MOVES) * 7 + seed) % 361).astype(np.uint16)


def _model(z_dim: int = 8) -> StyleLikModel:
    torch.manual_seed(0)
    return StyleLikModel(z_dim, rank=4, exact_features=1, **SMALL).eval()


def _inputs(games):
    moves = torch.from_numpy(pad_games(games, 48)).long()
    black = torch.tensor([i % 2 == 0 for i in range(len(games))])
    handicap = torch.zeros(len(games), dtype=torch.bool)
    features = torch.from_numpy(move_features(games, 1, 48))
    return moves, black, handicap, features


def test_positions_do_not_see_the_move_they_predict():
    model = _model()
    game = _game(3)
    changed = game.copy()
    changed[20:] = (changed[20:] + 100) % 361
    h1, t1, g1 = model.positions(*_inputs([game]))
    h2, t2, g2 = model.positions(*_inputs([changed]))
    # Black (row 0) owns the even plies; position i predicts own ply 2 * (i + 1).
    assert t1.tolist() == game[2::2].astype(int).tolist()
    assert (g1 == 0).all()
    # States predicting plies <= 20 see only plies < 20, which did not change.
    same = (np.arange(2, N_MOVES, 2) <= 20).sum()
    assert torch.allclose(h1[:same], h2[:same], atol=1e-5)
    assert not torch.allclose(h1[same:], h2[same:], atol=1e-3)


def test_log_probs_shared_and_per_position_z_agree():
    model = _model()
    h, target, _ = model.positions(*_inputs([_game(1), _game(2)]))
    z = torch.randn(3, 8)
    shared = model.log_probs(h, target, z)
    per = model.log_probs(h, target, z[None].expand(len(h), 3, 8))
    assert shared.shape == (len(h), 3)
    assert torch.allclose(shared, per, atol=1e-5)
    assert (shared <= 0).all()


def test_step_loss_runs_and_backpropagates_into_z_head():
    model = _model()
    model.train()
    games = [_game(g) for g in range(6)]
    z = torch.randn(6, 8)
    loss, stats = step_loss(model, *_inputs(games), z, group_size=3, null_weight=0.1, contrast=0.5)
    loss.backward()
    assert np.isfinite(float(loss.detach()))
    assert set(stats) == {"move", "contrast", "pick", "gain"}
    assert model.z_proj.weight.grad.abs().sum() > 0
    assert model.null_z.grad.abs().sum() > 0


def test_groups_have_disjoint_target_and_style_games():
    rows = [np.arange(p * 20, (p + 1) * 20) for p in range(4)]
    neighbours = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    sampler = GroupSampler(rows, neighbours, group_size=3, z_games=(2, 4), seed=1)
    for _ in range(10):
        targets, styles = sampler.sample()
        assert len(targets) == len(styles) == 3
        for t, s in zip(targets, styles):
            assert 2 <= len(s) <= 4 and t not in s
            assert len({x // 20 for x in [t, *s]}) == 1
    with pytest.raises(ValueError, match="fewer than"):
        GroupSampler([np.arange(3)] * 4, neighbours, group_size=3, z_games=(2, 4))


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
            "stylelik": {
                "encoder": str(tmp_path / "encoder.pt"),
                "dim": 16,
                "layers": 1,
                "heads": 4,
                "ffn": 32,
                "rank": 4,
            },
            "train": {
                "device": "cpu",
                "steps": 3,
                "group_size": 3,
                "groups_per_step": 2,
                "neighbours": 3,
                "z_games": [3, 5],
                "warmup_steps": 1,
                "log_every": 1,
                "checkpoint_every_steps": 2,
                "feature_cache": str(tmp_path / "features.npy"),
                "embedding_cache": str(tmp_path / "emb.npz"),
                "checkpoint_dir": str(tmp_path / "ckpt"),
                "checkpoint": str(tmp_path / "ckpt" / "final.pt"),
            },
        }
    )


def test_train_then_score_a_mock_set(cfg, tmp_path):
    out = train_stylelik(cfg)
    assert (tmp_path / "ckpt" / "step_000002.pt").exists()
    cached = np.load(tmp_path / "emb.npz")
    # Only training players: player 5 (val) has no embedded games.
    assert cached["rows"].max() < (N_PLAYERS - 1) * GAMES_PER_PLAYER
    train_stylelik(cfg)  # second run reuses the embedding cache
    model = load_model(out, torch.device("cpu"))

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
    scores = stylelik_scores(encoder, model, games, base, top_k=2, batch_size=2)
    assert np.isnan(scores[0, 1]) and np.isnan(scores[1, 0])
    assert np.isfinite(scores[0, [0, 2]]).all() and np.isfinite(scores[1, [1, 2]]).all()
    with pytest.raises(ValueError, match="do not match"):
        stylelik_scores(encoder, model, games, base[:1], top_k=2)
