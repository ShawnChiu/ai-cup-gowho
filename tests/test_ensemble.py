"""Mixing members, capped Sinkhorn, one-per-player sampling and the submit command."""

import numpy as np
import pandas as pd
import pytest

from gowho.cli import main
from gowho.ensemble import (
    Backend,
    combine,
    embedding_scores,
    fuse_rerank,
    load_member,
    local_features,
    mix_rerank,
    official_points,
    one_per_player_samples,
    one_per_player_score,
    sinkhorn_capped,
    sinkhorn_two_slot,
    top5_local_rerank,
)

#: The default hubness k=30 exceeds these toy galleries' other-player games.
SMALL = Backend(hubness_k=5)


def _embedding(rng, n_cand=6, per_cand=4, n_q=5, dim=8):
    centres = rng.normal(size=(n_cand, dim))
    owner = np.repeat(np.arange(n_cand), per_cand)
    truth = rng.permutation(n_cand)[:n_q]
    qidx = np.repeat(np.arange(n_q), 2)
    return {
        "G": centres[owner] + 0.1 * rng.normal(size=(len(owner), dim)),
        "Q": centres[truth[qidx]] + 0.1 * rng.normal(size=(len(qidx), dim)),
        "owner": owner,
        "gblack": np.arange(len(owner)) % 2 == 0,
        "qblack": np.arange(len(qidx)) % 2 == 0,
        "qidx": qidx,
        "cids": np.array([f"p{i}" for i in range(n_cand)]),
        "qids": np.array([f"q{i}" for i in range(n_q)]),
        "nq": np.full(n_q, 2),
    }, truth


def test_embedding_scores_find_the_owner():
    emb, truth = _embedding(np.random.default_rng(0))
    assert (embedding_scores(emb, SMALL).argmax(axis=1) == truth).all()


def test_score_file_is_realigned_by_id(tmp_path):
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(5, 6))
    q_order, c_order = rng.permutation(5), rng.permutation(6)
    qids = np.array([f"q{i}" for i in range(5)])
    cids = np.array([f"p{i}" for i in range(6)])
    path = tmp_path / "s.npz"
    np.savez(
        path,
        scores=scores[np.ix_(q_order, c_order)],
        question_ids=qids[q_order],
        candidate_ids=cids[c_order],
    )
    np.testing.assert_allclose(load_member(path, qids, cids), scores)
    with pytest.raises(ValueError):
        load_member(path, qids[:4], cids)


def test_bare_embedding_borrows_the_layout(tmp_path):
    emb, _ = _embedding(np.random.default_rng(2))
    path = tmp_path / "bare.npz"
    np.savez(path, G=emb["G"], Q=emb["Q"])
    got = load_member(path, emb["qids"], emb["cids"], SMALL, layout=emb)
    np.testing.assert_allclose(got, embedding_scores(emb, SMALL), rtol=1e-6)
    with pytest.raises(ValueError):
        load_member(path, emb["qids"], emb["cids"])


def test_combine_keeps_the_cnn_scale():
    rng = np.random.default_rng(3)
    a, b, s = (rng.normal(size=(4, 7)) for _ in range(3))
    np.testing.assert_allclose(combine([(1.0, [a, b])]), (a + b) / 2)
    np.testing.assert_allclose(combine([(3.0, [a]), (1.0, [b])]), 0.75 * a + 0.25 * b)
    cnn = (a + b) / 2
    mixed = combine([(1.0, [a, b])], [s], 0.5)
    assert mixed.std() == pytest.approx(cnn.std())
    target = (cnn - cnn.mean()) / cnn.std() + (s - s.mean()) / s.std()
    assert np.corrcoef(mixed.ravel(), target.ravel())[0, 1] == pytest.approx(1.0)


def test_sinkhorn_capped_balances_rows_and_caps_columns():
    rng = np.random.default_rng(4)
    scores = rng.normal(size=(5, 8))
    scores[:, 0] += 3  # every question likes candidate 0
    plan = np.exp(sinkhorn_capped(scores, 0.1, iters=300))
    np.testing.assert_allclose(plan.sum(axis=1), 1, atol=1e-2)
    assert plan.sum(axis=0).max() <= 1 + 1e-6
    with pytest.raises(ValueError):
        sinkhorn_capped(scores[:, :5])


def test_sinkhorn_two_slot_lets_a_candidate_take_two_questions():
    rng = np.random.default_rng(7)
    scores = rng.normal(size=(5, 8))
    scores[:2, 0] += 3  # two questions belong to candidate 0
    np.testing.assert_array_equal(sinkhorn_two_slot(scores, 0.1), sinkhorn_capped(scores, 0.1))
    np.testing.assert_array_equal(
        sinkhorn_two_slot(scores, 0.1, np.inf), sinkhorn_capped(scores, 0.1)
    )
    one = np.exp(sinkhorn_capped(scores, 0.1, iters=300))
    two = np.exp(sinkhorn_two_slot(scores, 0.1, 1.0, iters=300))
    np.testing.assert_allclose(two.sum(axis=1), 1, atol=1e-2)
    assert one[:, 0].sum() <= 1 + 1e-6 < two[:, 0].sum() <= 2 + 1e-6
    assert (np.argmax(two[:2], axis=1) == 0).all()


def test_mix_rerank_fills_missing_with_row_minimum_and_keeps_scale():
    rng = np.random.default_rng(8)
    scores = rng.normal(size=(4, 6))
    rerank = np.full((4, 6), np.nan)
    rerank[:, :3] = rng.normal(size=(4, 3))
    rerank[0, 5] = 10.0  # a strong reranker vote outside the base order
    out = mix_rerank(scores, rerank, 0.5)
    assert out.std() == pytest.approx(scores.std())
    finite = rerank[np.isfinite(rerank)]
    z = (rerank - finite.mean()) / finite.std()
    filled = np.where(np.isfinite(z), z, np.nanmin(z, axis=1, keepdims=True))
    expected = scores + 0.5 * filled
    np.testing.assert_allclose(out, expected * (scores.std() / expected.std()))
    assert np.argmax(mix_rerank(scores, rerank, 10.0)[0]) == 5
    with pytest.raises(ValueError):
        mix_rerank(scores, np.full((4, 6), np.nan), 0.5)


def test_top5_local_rerank_keeps_the_five_and_follows_the_games():
    rng = np.random.default_rng(3)
    n_cand, dim = 8, 6
    centres = rng.normal(size=(n_cand, dim)) * 3
    owner = np.repeat(np.arange(n_cand), 6)
    gallery = local_features([centres[owner] + rng.normal(size=(len(owner), dim))], owner % 2)
    truth = np.array([4, 1])
    query_question = np.array([0, 0, 1, 1])
    near = centres[truth[query_question]] + 0.1 * rng.normal(size=(4, dim))
    queries = local_features([near], [0, 1, 0, 1])
    # base order 0..7: the truth sits inside the top 5 but not first
    scores = np.tile(-np.arange(n_cand, dtype=float), (2, 1))
    np.testing.assert_array_equal(
        top5_local_rerank(scores, gallery, owner, queries, query_question, weight=0),
        np.tile(np.arange(5), (2, 1)),
    )
    order = top5_local_rerank(scores, gallery, owner, queries, query_question, weight=5.0, c=1.0)
    np.testing.assert_array_equal(np.sort(order, axis=1), np.tile(np.arange(5), (2, 1)))
    np.testing.assert_array_equal(order[:, 0], truth)


def test_official_points():
    scores = np.array([[3.0, 2.0, 1.0, 0.0, -1.0, -2.0]] * 3)
    np.testing.assert_allclose(official_points(scores, np.array([0, 2, 5])), [1, np.exp(-2), 0])


def test_one_per_player_samples_never_repeat_an_answer():
    rng = np.random.default_rng(5)
    sizes = np.repeat([1, 2, 3, 5], 30)
    truth = rng.integers(0, 60, size=len(sizes))
    samples = one_per_player_samples(sizes, truth, n_samples=3, per_size=5, seed=1)
    again = one_per_player_samples(sizes, truth, n_samples=3, per_size=5, seed=1)
    for s, t in zip(samples, again, strict=True):
        np.testing.assert_array_equal(s, t)
        assert len(set(truth[s])) == len(s) == 20
        assert sorted(np.bincount(sizes[s])[[1, 2, 3, 5]]) == [5] * 4
    perfect = np.eye(60)[truth] * 10
    assert one_per_player_score(perfect, truth, samples).tolist() == [1.0] * 3


def test_ensemble_submit_replaces_only_configured_sets(tmp_path):
    emb, truth = _embedding(np.random.default_rng(6))
    np.savez(tmp_path / "cnn_pub.npz", **emb)
    base = pd.DataFrame(
        {"question_id": ["old_q"] + list(emb["qids"])}
        | {f"top_{i}": [f"x{i}"] * 6 for i in range(1, 6)}
    )
    base.to_csv(tmp_path / "base.csv", index=False)
    cfg = tmp_path / "ens.yaml"
    cfg.write_text(
        "ensemble:\n"
        "  backend: {hubness_k: 5}\n"
        f"  cnn_groups: [{{weight: 1, files: ['{(tmp_path / 'cnn_{set}.npz').as_posix()}']}}]\n"
        "  sinkhorn_temperature: 0.05\n"
        "  submit:\n"
        "    sets: [pub]\n"
        f"    base: '{(tmp_path / 'base.csv').as_posix()}'\n"
        f"    out: '{(tmp_path / 'out.csv').as_posix()}'\n",
        encoding="utf-8",
    )
    assert main(["ensemble-submit", "--config", str(cfg)]) == 0
    out = pd.read_csv(tmp_path / "out.csv")
    assert out.iloc[0].tolist() == base.iloc[0].tolist()
    assert out["top_1"].iloc[1:].tolist() == list(emb["cids"][truth])


def test_ensemble_submit_mixes_reranker_and_two_slot_sinkhorn(tmp_path):
    emb, truth = _embedding(np.random.default_rng(9))
    np.savez(tmp_path / "cnn_pub.npz", **emb)
    # the reranker strongly prefers candidate p5 for q0, which the embeddings do not
    rerank = np.full((len(emb["qids"]), len(emb["cids"])), np.nan)
    rerank[:, :] = 0.0
    rerank[0, 5] = 50.0
    np.savez(
        tmp_path / "rr_pub.npz",
        scores=rerank[::-1],
        question_ids=emb["qids"][::-1],
        candidate_ids=emb["cids"],
    )
    base = pd.DataFrame(
        {"question_id": list(emb["qids"])} | {f"top_{i}": [f"x{i}"] * 5 for i in range(1, 6)}
    )
    base.to_csv(tmp_path / "base.csv", index=False)
    cfg = tmp_path / "ens.yaml"
    cfg.write_text(
        "ensemble:\n"
        "  backend: {hubness_k: 5}\n"
        f"  cnn_groups: [{{weight: 1, files: ['{(tmp_path / 'cnn_{set}.npz').as_posix()}']}}]\n"
        f"  rerank: {{file: '{(tmp_path / 'rr_{set}.npz').as_posix()}', weight: 5.0}}\n"
        "  sinkhorn_temperature: 0.05\n"
        "  sinkhorn_second_slot: 5.0\n"
        "  submit:\n"
        "    sets: [pub]\n"
        f"    base: '{(tmp_path / 'base.csv').as_posix()}'\n"
        f"    out: '{(tmp_path / 'out.csv').as_posix()}'\n",
        encoding="utf-8",
    )
    assert main(["ensemble-submit", "--config", str(cfg)]) == 0
    out = pd.read_csv(tmp_path / "out.csv")
    assert out["top_1"].iloc[0] == "p5"


def test_ensemble_submit_local_rerank_reorders_inside_the_top5(tmp_path):
    emb, truth = _embedding(np.random.default_rng(9), n_cand=8, per_cand=6)
    np.savez(tmp_path / "cnn_pub.npz", **emb)
    n_q = len(emb["qids"])
    np.savez(  # questions in reverse order: the scores must be realigned by id
        tmp_path / "games_pub.npz",
        fwd_gal=emb["G"],
        fwd_q=emb["Q"],
        gal_owner=emb["owner"],
        gal_black=emb["gblack"],
        q_question=n_q - 1 - emb["qidx"],
        q_black=emb["qblack"],
        qids=emb["qids"][::-1],
        cids=emb["cids"],
    )
    base = pd.DataFrame(
        {"question_id": list(emb["qids"])} | {f"top_{i}": [f"x{i}"] * 5 for i in range(1, 6)}
    )
    base.to_csv(tmp_path / "base.csv", index=False)

    def run(weight: float) -> pd.DataFrame:
        cfg = tmp_path / "ens.yaml"
        cfg.write_text(
            "ensemble:\n"
            "  backend: {hubness_k: 5}\n"
            f"  cnn_groups: [{{weight: 1, files: ['{(tmp_path / 'cnn_{set}.npz').as_posix()}']}}]\n"
            f"  save_scores: '{(tmp_path / 'mix_{set}.npz').as_posix()}'\n"
            "  sinkhorn_temperature: 0.05\n"
            f"  local_rerank: {{weight: {weight}, c: 1.0, embeddings: "
            f"['{(tmp_path / 'games_{set}.npz').as_posix()}']}}\n"
            "  submit:\n"
            "    sets: [pub]\n"
            f"    base: '{(tmp_path / 'base.csv').as_posix()}'\n"
            f"    out: '{(tmp_path / 'out.csv').as_posix()}'\n",
            encoding="utf-8",
        )
        assert main(["ensemble-submit", "--config", str(cfg)]) == 0
        return pd.read_csv(tmp_path / "out.csv").set_index("question_id")

    plain, reranked = run(0.0), run(2.0)
    assert (tmp_path / "mix_pub.npz").exists()
    for q in emb["qids"]:
        assert sorted(plain.loc[q]) == sorted(reranked.loc[q])
    assert reranked["top_1"].loc[list(emb["qids"])].tolist() == list(emb["cids"][truth])


def test_fuse_rerank_averages_z_scores_and_keeps_missing():
    rng = np.random.default_rng(3)
    a = np.full((3, 5), np.nan)
    a[:, :2] = rng.normal(size=(3, 2))
    b = a * 10 + 4  # the same reranker on another scale
    fused = fuse_rerank([a, b])
    finite = np.isfinite(a)
    z = (a[finite] - a[finite].mean()) / a[finite].std()
    assert np.allclose(fused[finite], z)
    assert np.isnan(fused[~finite]).all()
    b[0, 4] = 1.0
    with pytest.raises(ValueError, match="same candidates"):
        fuse_rerank([a, b])


def test_rerank_stages_accept_one_mapping_or_a_list():
    from gowho.cli import _rerank_stages
    from gowho.utils.config import Config

    assert _rerank_stages(Config({"ensemble": {}})) == []
    one = {"file": "r.npz", "weight": 0.25}
    assert _rerank_stages(Config({"ensemble": {"rerank": one}})) == [one]
    stages = [{"files": ["a.npz", "b.npz"], "weight": 0.25}, {"file": "c.npz", "weight": 0.0}]
    assert _rerank_stages(Config({"ensemble": {"rerank": stages}})) == stages[:1]
    with pytest.raises(SystemExit):
        _rerank_stages(Config({"ensemble": {"rerank": [{"weight": 1.0}]}}))
