"""Opponent-anchored rank prior: kernel, posteriors, the pool term and the rank-prior command."""

import numpy as np
import pandas as pd
import pytest
import yaml

from gowho.data import RANKS
from gowho.rankprior import (
    RankPriorModel,
    build_kernel,
    community_term,
    game_likelihood,
    game_type,
    heads_pool_terms,
    load_head,
    opponent_graph,
    opponent_rank_distribution,
    pool_term,
    rank_posteriors,
    rank_prior_term,
)

N = 5


def test_game_type_rows():
    assert game_type([False, False, True, True], [True, False, True, False]).tolist() == [
        0,
        0,
        1,
        2,
    ]


def test_build_kernel_counts_and_normalises():
    player = np.array([2, 2, 1, 3])
    opponent = np.array([2, 1, 2, 2])
    hd1 = np.array([False, False, True, True])
    black = np.array([True, False, True, False])
    counts, kernel = build_kernel(player, opponent, hd1, black, n_ranks=N, pseudo_count=0.5)
    assert counts.shape == kernel.shape == (3, 2 * N - 1)
    centre = N - 1
    assert counts[0, centre] == 1 and counts[0, centre + 1] == 1
    assert counts[1, centre - 1] == 1 and counts[2, centre + 1] == 1
    assert counts.sum() == 4
    np.testing.assert_allclose(kernel.sum(axis=1), 1)
    np.testing.assert_allclose(kernel[0], (counts[0] + 0.5) / (counts[0].sum() + 0.5 * (2 * N - 1)))
    with pytest.raises(ValueError):
        build_kernel(np.array([N]), np.array([0]), [False], [True], n_ranks=N)


def _peaked_kernel(n=N):
    """Even games between equals, HD1 black one level below the opponent, white one above."""
    kernel = np.full((3, 2 * n - 1), 1e-3)
    kernel[0, n - 1] = kernel[1, n - 2] = kernel[2, n] = 1.0
    return kernel / kernel.sum(axis=1, keepdims=True)


def test_game_likelihood_shifts_by_game_type():
    dist = np.eye(N)[[2, 2, 2]]
    likelihood = game_likelihood(dist, [False, True, True], [True, True, False], _peaked_kernel())
    assert likelihood.argmax(axis=1).tolist() == [2, 1, 3]


def test_rank_posteriors_multiply_games_and_alpha_flattens():
    likelihood = np.array([[0.6, 0.4], [0.6, 0.4], [0.1, 0.9]])
    sharp = rank_posteriors(likelihood, [0, 0, 1], 2, alpha=1.0)
    np.testing.assert_allclose(sharp[0], np.array([0.36, 0.16]) / 0.52)
    np.testing.assert_allclose(sharp.sum(axis=1), 1)
    flat = rank_posteriors(likelihood, [0, 0, 1], 2, alpha=0.5)
    np.testing.assert_allclose(flat[0], [0.6, 0.4])


def test_rank_prior_term_is_zero_when_candidates_agree():
    question = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    same = np.tile([0.2, 0.5, 0.3], (4, 1))
    np.testing.assert_allclose(rank_prior_term(question, same), 0, atol=1e-9)
    candidates = np.eye(3)[[0, 2]] * 0.9 + 0.05
    term = rank_prior_term(question, candidates)
    assert term.argmax(axis=1).tolist() == [0, 1]


def test_opponent_rank_distribution_sums_the_head_by_rank():
    head = np.eye(4)
    class_rank = np.array([0, 0, 1, 2])
    dist, confidence = opponent_rank_distribution(
        np.array([[5.0, 0, 0, 0], [0, 0, 0, 1.0]]), head, class_rank, scale=32, n_ranks=3, batch=1
    )
    np.testing.assert_allclose(dist.sum(axis=1), 1)
    assert dist.argmax(axis=1).tolist() == [0, 2]
    assert (confidence > 0.99).all()


def _model(n_ranks=N):
    # four classes on the axes; their ranks
    return RankPriorModel(
        head=np.eye(4),
        class_rank=np.array([0, 1, 3, 4]),
        scale=32.0,
        kernel=_peaked_kernel(n_ranks),
        counts=np.zeros((3, 2 * n_ranks - 1)),
        min_confidence=0.9,
    )


def _pool():
    """Two candidates: one who plays rank-0 opponents, one who plays rank-4 opponents."""
    axis = np.eye(4)
    return {
        "opp_gal": axis[[0, 0, 0, 3, 3, 3]],
        "opp_q": axis[[3, 3, 0]],
        "gal_owner": np.array([0, 0, 0, 1, 1, 1]),
        "gal_black": np.array([True, False, True, False, True, False]),
        "gal_hd1": np.zeros(6, bool),
        "q_question": np.array([0, 0, 1]),
        "q_black": np.array([True, False, True]),
        "q_hd1": np.zeros(3, bool),
        "qids": np.array(["q0", "q1"]),
        "cids": np.array(["low", "high"]),
    }


def test_pool_term_prefers_the_candidate_of_the_same_rank(tmp_path):
    model = _model()
    model.save(tmp_path / "model.npz", extra=np.zeros(1))
    loaded = RankPriorModel.load(tmp_path / "model.npz")
    assert loaded.n_ranks == N
    term = pool_term(_pool(), loaded, alpha=0.5)
    assert term.shape == (2, 2)
    assert term.argmax(axis=1).tolist() == [1, 0]
    with pytest.raises(ValueError, match="opponent_embeddings"):
        pool_term({k: v for k, v in _pool().items() if k != "opp_q"}, loaded, 0.5)


def test_ensemble_rank_prior_is_realigned_and_reorders(tmp_path):
    from gowho.cli import main

    pool = _pool()
    _model().save(tmp_path / "model.npz")
    flipped = dict(pool, qids=pool["qids"][::-1], q_question=1 - pool["q_question"])
    np.savez(tmp_path / "opp_pub.npz", **flipped)
    # the identity scores lean the wrong way by a small margin
    np.savez(
        tmp_path / "cnn_pub.npz",
        scores=np.array([[0.1, 0.0], [0.0, 0.1]]),
        question_ids=pool["qids"],
        candidate_ids=pool["cids"],
        qids=pool["qids"],
        cids=pool["cids"],
        nq=np.array([2, 1]),
    )
    pd.DataFrame({"question_id": list(pool["qids"]), "top_1": ["x", "x"]}).to_csv(
        tmp_path / "base.csv", index=False
    )

    def run(weight: float) -> list[str]:
        cfg = tmp_path / "ens.yaml"
        cfg.write_text(
            "ensemble:\n"
            f"  cnn_groups: [{{weight: 1, files: ['{(tmp_path / 'cnn_{set}.npz').as_posix()}']}}]\n"
            "  sinkhorn_temperature: 0\n"
            f"  rank_prior: {{model: '{(tmp_path / 'model.npz').as_posix()}', "
            f"embeddings: '{(tmp_path / 'opp_{set}.npz').as_posix()}', weight: {weight}}}\n"
            "  submit:\n"
            "    sets: [pub]\n"
            f"    base: '{(tmp_path / 'base.csv').as_posix()}'\n"
            f"    out: '{(tmp_path / 'out.csv').as_posix()}'\n",
            encoding="utf-8",
        )
        assert main(["ensemble-submit", "--config", str(cfg)]) == 0
        return pd.read_csv(tmp_path / "out.csv")["top_1"].tolist()

    assert run(0.0) == ["low", "high"]
    assert run(5.0) == ["high", "low"]


def test_one_head_matches_pool_term_and_two_heads_average():
    model = _model()
    pool = _pool()
    rank, community = heads_pool_terms([pool], [model.head], model, 0.5)
    assert community is None
    assert np.allclose(rank, pool_term(pool, model, 0.5), atol=1e-5)
    # a second head that reads every opponent as class 1 (rank 1) pulls both sides together
    blind = np.tile(np.array([[0.0, 1.0, 0.0, 0.0]]), (4, 1)) + 1e-3 * np.eye(4)
    two, _ = heads_pool_terms([pool, pool], [model.head, load_unit(blind)], model, 0.5)
    assert np.abs(two).max() < np.abs(rank).max()
    with pytest.raises(ValueError, match="differ in q_question"):
        heads_pool_terms(
            [pool, dict(pool, q_question=1 - pool["q_question"])], [model.head] * 2, model, 0.5
        )


def test_wide_head_mixes_rank_distribution_only():
    model = _model()
    pool = _pool()
    base, _ = heads_pool_terms([pool], [model.head], model, 0.5)
    same = (pool, model.head, np.asarray(model.class_rank), 0.0)
    off, _ = heads_pool_terms([pool], [model.head], model, 0.5, wide=same)
    assert np.array_equal(off, base)
    # the same head as the wide one at any weight changes nothing (up to rounding)
    mixed, _ = heads_pool_terms([pool], [model.head], model, 0.5, wide=same[:3] + (0.5,))
    assert np.allclose(mixed, base, atol=1e-5)
    # a wide head that reads every opponent as one class moves the term
    blind = load_unit(np.tile(np.array([[0.0, 1.0, 0.0, 0.0]]), (4, 1)) + 1e-3 * np.eye(4))
    moved, _ = heads_pool_terms(
        [pool], [model.head], model, 0.5, wide=(pool, blind, np.asarray(model.class_rank), 0.5)
    )
    assert np.abs(moved).max() < np.abs(base).max()
    with pytest.raises(ValueError, match="sizes differ"):
        heads_pool_terms(
            [pool], [model.head], model, 0.5, wide=(pool, blind, np.zeros(2, int), 0.5)
        )


def load_unit(w):
    return w / np.linalg.norm(w, axis=1, keepdims=True)


def test_load_head_reads_rank_prior_files(tmp_path):
    _model().save(tmp_path / "m.npz")
    assert np.allclose(load_head(tmp_path / "m.npz", 3), np.eye(4)[:3])
    with pytest.raises(ValueError, match="fewer than"):
        load_head(tmp_path / "m.npz", 5)


def test_opponent_graph_is_symmetric_row_normalised_and_drops_unsure_games():
    graph = opponent_graph(
        np.array([0, 0, 1, -1, 2]),
        np.array([1, 2, 2, 0, 0]),
        np.array([0.95, 0.99, 0.5, 0.99, 0.91]),
        n_classes=3,
    ).toarray()
    # kept: 0-1, 0-2, 2-0 (the 1-2 game is unsure, the -1 owner is not a class)
    assert np.allclose(graph.sum(axis=1), 1)
    assert np.allclose(graph[0], [0, 1 / 3, 2 / 3])
    assert np.allclose(graph[1], [1, 0, 0])


def test_community_term_prefers_the_candidate_from_the_same_circle():
    # classes 0-1-2 play each other, so do 3-4-5
    owner, opponent = np.array([0, 0, 1, 3, 3, 4]), np.array([1, 2, 2, 4, 5, 5])
    graph = opponent_graph(owner, opponent, np.ones(6), n_classes=6)
    sure = np.eye(6, dtype=np.float32)
    gal = sure[[0, 0, 3, 3]]  # candidate 0 meets class 0, candidate 1 meets class 3
    q = np.vstack([sure[[1]], sure[[4]], np.full((1, 6), 1 / 6, np.float32)])
    term, coverage = community_term(
        gal, q, np.array([0, 0, 1, 1]), np.array([0, 1, 2]), graph, 2, 3
    )
    assert term.argmax(axis=1)[:2].tolist() == [0, 1]
    assert np.allclose(term[2], 0)  # no opponent above the threshold
    assert coverage == pytest.approx(2 / 3)


def test_ensemble_rank_prior_takes_extra_heads(tmp_path):
    from gowho.cli import main

    pool = _pool()
    _model().save(tmp_path / "model.npz")
    np.savez(tmp_path / "opp_pub.npz", **pool)
    np.savez(
        tmp_path / "cnn_pub.npz",
        scores=np.array([[0.1, 0.0], [0.0, 0.1]]),
        question_ids=pool["qids"],
        candidate_ids=pool["cids"],
        qids=pool["qids"],
        cids=pool["cids"],
        nq=np.array([2, 1]),
    )
    pd.DataFrame({"question_id": list(pool["qids"]), "top_1": ["x", "x"]}).to_csv(
        tmp_path / "base.csv", index=False
    )
    cfg = tmp_path / "ens.yaml"
    model, opp = (tmp_path / "model.npz").as_posix(), (tmp_path / "opp_{set}.npz").as_posix()
    cfg.write_text(
        "ensemble:\n"
        f"  cnn_groups: [{{weight: 1, files: ['{(tmp_path / 'cnn_{set}.npz').as_posix()}']}}]\n"
        "  sinkhorn_temperature: 0\n"
        f"  rank_prior: {{model: '{model}', embeddings: '{opp}', weight: 5.0,\n"
        f"    extra_heads: [{{head: '{model}', embeddings: '{opp}'}}]}}\n"
        "  submit:\n"
        "    sets: [pub]\n"
        f"    base: '{(tmp_path / 'base.csv').as_posix()}'\n"
        f"    out: '{(tmp_path / 'out.csv').as_posix()}'\n",
        encoding="utf-8",
    )
    assert main(["ensemble-submit", "--config", str(cfg)]) == 0
    assert pd.read_csv(tmp_path / "out.csv")["top_1"].tolist() == ["high", "low"]


torch = pytest.importorskip("torch")

N_MOVES = 40
SMALL = {"dim": 16, "layers": 1, "heads": 4, "ffn": 32, "dropout": 0.0}


@pytest.fixture
def store_cfg(tmp_path):
    """Two training players (1D and 3D) and one external player, eight games each."""
    from gowho.moveseq.inference import save_checkpoint
    from gowho.moveseq.model import MoveSequenceModel

    n_games = 24
    root = tmp_path / "store"
    root.mkdir()
    games = [((np.arange(N_MOVES) * 7 + g) % 361).astype(np.uint16) for g in range(n_games)]
    np.concatenate(games).tofile(root / "moves.u16")
    (np.arange(n_games + 1, dtype=np.int64) * N_MOVES).tofile(root / "offsets.i64")
    player = np.arange(n_games) % 3
    ranks = np.array(["1D", "3D", "5D"])[player]
    pd.DataFrame(
        {
            "player_id": [f"p{p}" for p in player],
            "game_id": [f"g{g}" for g in range(n_games)],
            "rank": ranks,
            "color": ["B" if g % 2 == 0 else "W" for g in range(n_games)],
            "n_moves": [N_MOVES] * n_games,
            "player_idx": player,
            "rank_idx": [RANKS.index(r) for r in ranks],
            "hd": [g % 4 // 2 + (g % 12 == 11) for g in range(n_games)],
        }
    ).to_parquet(root / "meta.parquet", index=False)
    pd.DataFrame(
        {"player_idx": [0, 1, 2], "split": ["train", "train", "val"], "is_candidate": [False] * 3}
    ).to_csv(tmp_path / "splits.csv", index=False)
    torch.manual_seed(0)
    model = MoveSequenceModel(3, exact_features=1, **SMALL).eval()
    save_checkpoint(tmp_path / "enc.pt", model)
    cfg = {
        "seed": 0,
        "data": {"store_dir": str(root)},
        "split": {"path": str(tmp_path / "splits.csv")},
        "train": {"val_games": 2, "amp": False},
        "rank_prior": {
            "encoder": str(tmp_path / "enc.pt"),
            "device": "cpu",
            "min_confidence": 0.0,
            "batch_size": 4,
            "out": str(tmp_path / "out" / "rank_prior.npz"),
        },
    }
    return tmp_path, cfg


def _run(tmp_path, cfg):
    from gowho.cli import main

    path = tmp_path / "rank_prior.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["rank-prior", "--config", str(path)]) == 0
    return np.load(cfg["rank_prior"]["out"])


def test_rank_prior_command_fits_a_kernel_on_training_players(store_cfg):
    tmp_path, cfg = store_cfg
    saved = _run(tmp_path, cfg)
    rows = saved["a_opp_rows"]
    meta = pd.read_parquet(tmp_path / "store" / "meta.parquet")
    # only the two training players' HD <= 1 games, minus the two holdout games
    assert set(meta.loc[rows, "player_idx"]) <= {0, 1}
    assert (meta.loc[rows, "hd"] <= 1).all()
    assert len(rows) == ((meta["player_idx"] < 2) & (meta["hd"] <= 1)).sum() - 2
    assert saved["head"].shape == (2, 16)
    np.testing.assert_allclose(np.linalg.norm(saved["head"], axis=1), 1, rtol=1e-5)
    assert saved["class_rank"].tolist() == [RANKS.index("1D"), RANKS.index("3D")]
    assert saved["counts"].sum() == len(rows)
    assert set(saved["a_opp"][1].astype(int)) <= {0, 1}

    # reading the saved head outputs back gives the same kernel
    again = _run(
        tmp_path, cfg | {"rank_prior": cfg["rank_prior"] | {"heads": cfg["rank_prior"]["out"]}}
    )
    np.testing.assert_array_equal(again["kernel"], saved["kernel"])


def test_rank_prior_heads_must_cover_the_games(store_cfg):
    tmp_path, cfg = store_cfg
    np.savez(tmp_path / "heads.npz", a_opp=np.ones((4, 1), np.float32), a_opp_rows=np.array([0]))
    with pytest.raises(SystemExit, match="does not cover"):
        _run(
            tmp_path,
            cfg | {"rank_prior": cfg["rank_prior"] | {"heads": str(tmp_path / "heads.npz")}},
        )
