"""The shared scoring rule, k-reciprocal bonus and WCCN/LDA backend."""

from __future__ import annotations

import numpy as np
import pytest

from gowho.matching import fit_backend, k_reciprocal_bonus, l2_normalize
from gowho.scoring import (
    Rule,
    ScoringInputs,
    describe_rules,
    parse_rule_tokens,
    score_by_size,
    score_questions,
)


def _inputs(seed: int = 0, n: int = 12, games: int = 6, noise: float = 0.15) -> ScoringInputs:
    rng = np.random.default_rng(seed)
    centres = l2_normalize(rng.normal(size=(n, 16)))
    owner = np.repeat(np.arange(n), games)
    gallery = l2_normalize(centres[owner] + noise * rng.normal(size=(len(owner), 16)))
    question = np.repeat(np.arange(n), 2)
    queries = l2_normalize(centres[question] + noise * rng.normal(size=(len(question), 16)))
    return ScoringInputs(
        gallery=gallery.astype(np.float32),
        owner=owner,
        gallery_black=np.tile([True, False], len(owner) // 2),
        queries=queries.astype(np.float32),
        question=question,
        query_black=np.tile([True, False], n),
        n_candidates=n,
        gallery_hd=np.zeros(len(owner), dtype=np.int8),
        query_hd=np.zeros(len(question), dtype=np.int8),
    )


def test_tokens_round_trip_through_describe():
    rules = parse_rule_tokens(
        ["shrinkage=1=5,2=10", "pool=softmax_mean", "znorm=true", "krecip_k=5"], [1, 2]
    )
    assert rules[1].shrinkage == 5 and rules[2].shrinkage == 10
    assert rules[1].pool == "softmax_mean" and rules[2].znorm is True
    assert parse_rule_tokens(describe_rules(rules).split(), [1, 2]) == rules
    assert describe_rules(dict.fromkeys([1, 2], Rule())) == "(defaults)"


@pytest.mark.parametrize(
    "token", ["nope=1", "shrinkage", "shrinkage=1=5", "pool=max", "znorm=maybe"]
)
def test_bad_tokens_are_refused(token):
    with pytest.raises(ValueError):
        parse_rule_tokens([token], [1, 2])


@pytest.mark.parametrize(
    "rule",
    [
        Rule(),
        Rule(method="mean", hub_weight=0),
        Rule(pool="softmax_mean"),
        Rule(csls_k=3),
        Rule(krecip_k=3),
        Rule(znorm=True, hd_weight=0.1),
        Rule(method="pairwise"),
    ],
)
def test_every_rule_finds_the_owner(rule):
    inputs = _inputs()
    scores = score_questions(inputs, rule)
    assert scores.shape == (12, 12)
    assert (scores.argmax(axis=1) == np.arange(12)).mean() > 0.7


def test_by_size_uses_each_sizes_rule_and_ensembles():
    inputs = _inputs()
    sizes = np.array([1] * 6 + [2] * 6)
    rules = {1: Rule(), 2: Rule(method="mean", hub_weight=0)}
    out = score_by_size([inputs], sizes, rules)
    np.testing.assert_allclose(out[:6], score_questions(inputs, rules[1])[:6])
    np.testing.assert_allclose(out[6:], score_questions(inputs, rules[2])[6:])
    two = score_by_size([inputs, _inputs(seed=0)], sizes, rules)
    assert two.shape == out.shape
    with pytest.raises(ValueError):
        score_by_size([inputs], sizes, {1: Rule()})


def test_k_reciprocal_marks_only_mutual_pairs():
    # Candidate 0 is everyone's best match (a hub); each question's true
    # candidate is its second choice but ranks that question first.
    scores = np.array(
        [
            [0.9, 0.8, 0.1, 0.1],
            [0.9, 0.1, 0.8, 0.1],
            [0.9, 0.1, 0.1, 0.8],
            [0.95, 0.1, 0.1, 0.1],
        ]
    )
    bonus = k_reciprocal_bonus(scores, k=2, k_back=1)
    assert bonus[0, 1] == bonus[1, 2] == bonus[2, 3] == 1
    assert bonus[:3, 0].sum() == 0  # the hub ranks only question 3 first
    assert bonus[3, 0] == 1


def test_wccn_downweights_within_player_directions():
    rng = np.random.default_rng(0)
    n, games = 40, 8
    owner = np.repeat(np.arange(n), games)
    centres = np.zeros((n, 4))
    centres[:, 0] = rng.normal(size=n)  # dim 0 separates players
    x = centres[owner] + 0.05 * rng.normal(size=(len(owner), 4))
    x[:, 1] += 3 * rng.normal(size=len(owner))  # dim 1 is per-game noise
    x[:, 2:] += 1.0  # keep vectors away from the origin
    for kind in ("wccn", "lda"):
        backend = fit_backend(x, owner, kind=kind, dims=2)
        y = backend(l2_normalize(x))
        within = np.mean([y[owner == p].std(axis=0).sum() for p in range(n)])
        between = np.linalg.norm(y[owner == 0].mean(0) - y[owner == 1].mean(0))
        assert np.isfinite(y).all() and between > 0 and within < 1.5, kind
    with pytest.raises(ValueError):
        fit_backend(x[:9], owner[:9])  # player 1 has one game
    with pytest.raises(ValueError):
        fit_backend(x, owner, kind="pca")


def test_backend_rule_needs_a_matching_backend():
    inputs = _inputs()
    rng = np.random.default_rng(1)
    bg_owner = np.repeat(np.arange(30), 5)
    bg = l2_normalize(rng.normal(size=(30, 16))[bg_owner] + 0.15 * rng.normal(size=(150, 16)))
    backend = fit_backend(bg, bg_owner, kind="wccn")
    scores = score_questions(inputs, Rule(backend="wccn"), backend)
    assert (scores.argmax(axis=1) == np.arange(12)).mean() > 0.6
    with pytest.raises(ValueError):
        score_questions(inputs, Rule(backend="wccn"))
    with pytest.raises(ValueError):
        score_questions(inputs, Rule(backend="lda"), backend)
