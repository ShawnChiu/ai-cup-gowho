import numpy as np
import pytest

from gowho import matching as M
from gowho.baselines.ngram import OpeningNgramMatcher


def toy_embeddings(n_candidates=6, per_candidate=5, dim=8, seed=0):
    """Well-separated candidate clusters with a little noise."""
    rng = np.random.default_rng(seed)
    centres = M.l2_normalize(rng.normal(size=(n_candidates, dim)))
    owner = np.repeat(np.arange(n_candidates), per_candidate)
    gallery = M.l2_normalize(centres[owner] + 0.05 * rng.normal(size=(len(owner), dim)))
    return centres, gallery, owner


def test_prototypes_recover_the_cluster_centres():
    centres, gallery, owner = toy_embeddings()
    protos = M.prototypes(gallery, owner, len(centres))
    assert protos.shape == centres.shape
    assert ((protos * centres).sum(axis=1) > 0.99).all()


def test_both_scorers_pick_the_right_candidate():
    centres, gallery, owner = toy_embeddings()
    protos = M.prototypes(gallery, owner, len(centres))
    rng = np.random.default_rng(1)

    for target in range(len(centres)):
        query = M.l2_normalize(centres[target] + 0.05 * rng.normal(size=(4, len(centres[0]))))
        assert np.argmax(M.score_prototype(query, protos)) == target
        assert np.argmax(M.score_pairwise(query, gallery, owner, len(centres), top_k=3)) == target


def test_csls_penalises_a_hub_candidate():
    # candidate 0 is close to every query; candidate 1 is the true match for query 0
    scores = np.array([[0.9, 0.85, 0.1], [0.9, 0.2, 0.15], [0.9, 0.2, 0.15]])
    assert np.argmax(scores[0]) == 0
    assert np.argmax(M.csls(scores, k=2)[0]) == 1


def test_rank_prior_reorders_but_never_removes():
    scores = np.array([[0.50, 0.52]])
    logp = np.log(np.array([[0.9, 0.1]]))
    candidate_rank = np.array([0, 1])

    adjusted = M.apply_rank_prior(scores, logp, candidate_rank, weight=1.0)
    assert np.argmax(adjusted[0]) == 0  # the rank-compatible candidate wins
    assert np.isfinite(adjusted).all()  # the other one is demoted, not eliminated
    np.testing.assert_allclose(M.apply_rank_prior(scores, logp, candidate_rank, weight=0.0), scores)


def test_rank_filter_keeps_nearby_candidates_without_changing_embeddings():
    scores = np.array([[0.9, 0.8, 0.7, 0.6]])
    rank_logits = np.array([[0.1, 0.8, 0.1]])
    candidate_rank = np.array([0, 1, 2, 4])

    filtered = M.filter_by_rank(scores, rank_logits, candidate_rank, tolerance=1)

    np.testing.assert_array_equal(
        filtered,
        np.array([[0.9, 0.8, 0.7, -np.inf]]),
    )
    np.testing.assert_array_equal(scores, np.array([[0.9, 0.8, 0.7, 0.6]]))


def test_rank_filter_rejects_invalid_tolerance():
    with pytest.raises(ValueError, match="tolerance"):
        M.filter_by_rank(np.zeros((1, 1)), np.zeros((1, 2)), np.array([0]), -1)


def test_fuse_scores_blends_aligned_models_and_normalizes_scales():
    ngram = np.array([[1.0, 0.0, 0.0]])
    cnn = np.array([[0.0, 20.0, 0.0]])

    fused = M.fuse_scores(ngram, cnn, ngram_weight=1.0, cnn_weight=0.0)

    assert np.argmax(fused[0]) == 0
    np.testing.assert_allclose(fused.mean(axis=1), 0.0, atol=1e-6)


def test_fuse_scores_rejects_misaligned_inputs_or_zero_weights():
    with pytest.raises(ValueError, match="same shape"):
        M.fuse_scores(np.zeros((1, 2)), np.zeros((1, 3)))
    with pytest.raises(ValueError, match="weights"):
        M.fuse_scores(np.zeros((1, 2)), np.zeros((1, 2)), ngram_weight=0, cnn_weight=0)


def test_sinkhorn_balances_a_contested_column():
    # both queries prefer candidate 0; a one-to-one matching must split them
    scores = np.array([[0.9, 0.8, 0.1], [0.95, 0.4, 0.2]])
    assert np.argmax(scores[0]) == np.argmax(scores[1]) == 0

    balanced = M.sinkhorn(scores, temperature=0.05)
    assert len({int(np.argmax(row)) for row in balanced}) == 2


def test_ngram_score_aggregation_preserves_default_and_supports_votes():
    matcher = OpeningNgramMatcher(min_df=1).fit(
        {
            "a": ["(;SZ[19];B[aa];W[ab])"],
            "b": ["(;SZ[19];B[pp];W[pq])"],
        }
    )

    query = [["(;SZ[19];B[aa])", "(;SZ[19];B[pp])"]]
    np.testing.assert_allclose(matcher.score(query), matcher.score(query, "mean"))
    assert np.argmax(matcher.score(query, "score_mean")) == 0
    assert np.array_equal(np.floor(matcher.score(query, "vote")), np.array([[1.0, 1.0]]))


def test_ngram_vote_ties_break_on_similarity_not_column_order():
    matcher = OpeningNgramMatcher(min_df=1).fit(
        {
            "a": ["(;SZ[19];B[aa];W[bb];B[cc])"],
            "b": ["(;SZ[19];B[pp];W[pq];B[qq])"],
            "z": ["(;SZ[19];B[pp];W[pq];B[dd];W[de])"],
        }
    )
    # one game votes for "a", the other for "z"; "z" is the closer match overall
    query = [["(;SZ[19];B[aa];W[bb])", "(;SZ[19];B[pp];W[pq];B[dd];W[de])"]]

    votes = matcher.score(query, "vote")[0]
    mean = matcher.score(query, "score_mean")[0]
    assert mean[2] > mean[0]
    assert list(matcher.candidate_ids[np.argsort(-votes)]) == ["z", "a", "b"]
    # a vote always outweighs any similarity bonus
    assert votes[0] > votes[1]


def test_ngram_score_rejects_unknown_query_aggregation():
    matcher = OpeningNgramMatcher(min_df=1).fit({"a": ["(;SZ[19];B[aa])"]})

    with pytest.raises(ValueError, match="query_aggregation"):
        matcher.score([["(;SZ[19];B[aa])"]], "median")


def test_handicap_log_likelihood_matches_a_hand_computed_example():
    # rates 1/4 and 0, mean 1/8; with s=2: p0 = (1 + 0.25) / 6, p1 = 0.25 / 6
    gallery = [[1, 0, 0, 0], [0, 0, 0, 0]]
    query = [[1, 0], [0, 3, 0]]  # HD[3] counts as "not a handicap game"
    loglik = M.handicap_log_likelihood(query, gallery, prior_strength=2.0)

    p = np.array([1.25 / 6, 0.25 / 6])
    expected = np.stack([np.log(p) + np.log(1 - p), 3 * np.log(1 - p)])
    np.testing.assert_allclose(loglik, expected, rtol=1e-6)
    assert loglik.shape == (2, 2)


def test_handicap_prior_with_zero_weight_leaves_scores_alone():
    scores = np.array([[0.3, -0.1, 0.2]])
    loglik = M.handicap_log_likelihood([[1, 1]], [[1], [0], [0, 1]])
    assert M.apply_handicap_prior(scores, loglik, 0.0) is scores
    adjusted = M.apply_handicap_prior(scores, loglik, 0.5)
    np.testing.assert_allclose(adjusted, scores + 0.5 * loglik)


def test_handicap_rates_of_zero_or_one_stay_finite():
    gallery = [[0, 0, 0], [1, 1, 1], [1, 0, 0]]
    loglik = M.handicap_log_likelihood([[1, 1, 1], [0, 0, 0]], gallery)
    assert np.isfinite(loglik).all()
    # the always-handicap candidate fits the all-HD[1] query best, and vice versa
    assert np.argmax(loglik[0]) == 1
    assert np.argmax(loglik[1]) == 0
    # no candidate ever took a handicap: the clip, not the smoothing, keeps it finite
    assert np.isfinite(M.handicap_log_likelihood([[1]], [[0], [0, 0]])).all()


def test_ngram_own_moves_matches_colour_and_ignores_the_opponent():
    matcher = OpeningNgramMatcher(min_df=1, own_moves=True).fit(
        {
            # "a" plays aa/cc as black; "b" plays the same points as white
            "a": ["(;SZ[19];B[aa];W[pp];B[cc];W[qq])"],
            "b": ["(;SZ[19];B[pp];W[aa];B[qq];W[cc])"],
        },
        {"a": ["B"], "b": ["W"]},
    )
    # same own moves as "a", different opponent moves
    black = matcher.score([["(;SZ[19];B[aa];W[dd];B[cc];W[ee])"]], question_colors=[["B"]])
    white = matcher.score([["(;SZ[19];B[dd];W[aa];B[ee];W[cc])"]], question_colors=[["W"]])
    assert np.argmax(black) == 0
    assert np.argmax(white) == 1
    assert black[0, 1] == 0.0


def test_ngram_own_moves_needs_colours():
    matcher = OpeningNgramMatcher(min_df=1, own_moves=True)
    with pytest.raises(ValueError, match="colour"):
        matcher.fit({"a": ["(;SZ[19];B[aa])"]})


def test_colour_prototypes_shrink_towards_the_all_game_mean():
    emb = M.l2_normalize(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    owner = np.array([0, 0, 0])
    black = np.array([True, True, False])
    raw = M.colour_prototypes(emb, owner, black, 1, shrinkage=0.0)
    np.testing.assert_allclose(raw[0, 0], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(raw[1, 0], [0.0, 1.0], atol=1e-6)
    shrunk = M.colour_prototypes(emb, owner, black, 1, shrinkage=1.0)
    # white side: (1 white game + 3 x the mean) leans towards black's direction
    assert 0 < shrunk[1, 0, 0] < shrunk[1, 0, 1]


def test_colour_prototypes_need_shrinkage_for_a_missing_colour():
    emb = np.eye(2)
    with pytest.raises(ValueError, match="one colour"):
        M.colour_prototypes(emb, np.array([0, 1]), np.array([True, True]), 2, shrinkage=0.0)
    assert M.colour_prototypes(emb, np.array([0, 1]), np.array([True, True]), 2).shape == (2, 2, 2)


def test_colour_scoring_matches_the_query_colour():
    # candidate 0 plays "x" as black and "y" as white; candidate 1 the reverse
    x, y = [1.0, 0.0], [0.0, 1.0]
    emb = np.array([x, y, y, x])
    protos = M.colour_prototypes(
        emb, np.array([0, 0, 1, 1]), np.array([True, False, True, False]), 2, shrinkage=0.0
    )
    scores = M.score_colour_prototypes(
        np.array([y, y]), np.array([False, True]), protos, np.array([0, 1])
    )
    assert scores[0].argmax() == 0  # "y" as white -> candidate 0
    assert scores[1].argmax() == 1  # "y" as black -> candidate 1


def test_gallery_hubness_flags_the_candidate_near_everyone():
    rng = np.random.default_rng(0)
    centres = M.l2_normalize(rng.normal(size=(4, 16)))
    hub = M.l2_normalize(centres.mean(axis=0, keepdims=True))
    emb = M.l2_normalize(np.vstack([np.repeat(centres, 3, axis=0), np.repeat(hub, 3, axis=0)]))
    owner = np.repeat(np.arange(5), 3)
    black = np.ones(len(emb), dtype=bool)
    protos = M.colour_prototypes(emb, owner, black, 5)
    penalty = M.gallery_hubness(emb, owner, black, protos, k=6)
    assert penalty.argmax() == 4
