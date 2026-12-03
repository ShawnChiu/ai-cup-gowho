"""Turning embeddings into a 400-way ranking.

This stage matters as much as the encoder. The same embeddings can gain several
points of Top-5 purely from how query and gallery games are pooled and how the
resulting score matrix is normalised, and none of it needs retraining.

Several ideas live here, cheapest first:

* **pooling** -- averaging a candidate's gallery games into one prototype is the
  obvious move, but scoring every query game against every gallery game and
  pooling the top matches usually beats it;
* **CSLS** -- in a 400-way retrieval there are always hub candidates that sit
  close to everything; subtracting each side's local mean removes them;
* **rank prior** -- a rank head reduces 400 candidates to an effective ~40.
  Applied as a soft log-probability bonus, never a hard filter, so a wrong rank
  prediction costs a little accuracy instead of removing the answer entirely;
* **handicap prior** -- how often a player takes black with no komi (``HD[1]``)
  is a habit that shows in their gallery; a smoothed Bernoulli log-likelihood
  of the query's HD tags is added as a soft bonus, like the rank prior;
* **k-reciprocal re-ranking** -- a candidate in a question's top list that
  ranks that question high in return (:func:`k_reciprocal_bonus`);
* **a trained backend** -- WCCN or LDA fitted on training players' embeddings
  (:func:`fit_backend`) so the cosine weighs player-separating directions;
* **question pooling** -- a question's games can be averaged, or turned into
  per-game softmax distributions first and those averaged
  (:func:`pool_questions`), which lets a decisive game outweigh a vague one;
* **balanced assignment** -- the Public set has 400 questions and 400 candidates.
  *If* the organisers made that a bijection, Sinkhorn balancing beats independent
  argmax. This is an untested guess about the data; verify it against the
  leaderboard before trusting it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def prototypes(embeddings: np.ndarray, owner: np.ndarray, n_candidates: int) -> np.ndarray:
    """Mean of each candidate's gallery embeddings, re-normalised.

    Args:
        embeddings: ``(n_gallery, d)``, already L2-normalised.
        owner: ``(n_gallery,)`` candidate index per gallery game.
        n_candidates: number of candidates.
    """
    dim = embeddings.shape[1]
    sums = np.zeros((n_candidates, dim), dtype=np.float64)
    np.add.at(sums, owner, embeddings)
    counts = np.bincount(owner, minlength=n_candidates).reshape(-1, 1)
    if np.any(counts == 0):
        raise ValueError("a candidate has no gallery games")
    return l2_normalize(sums / counts).astype(np.float32)


def score_prototype(query: np.ndarray, protos: np.ndarray) -> np.ndarray:
    """Pool the query games first, then compare once. ``query`` is ``(n_q, d)``."""
    return l2_normalize(query.mean(axis=0, keepdims=True)) @ protos.T


def score_pairwise(
    query: np.ndarray,
    gallery: np.ndarray,
    owner: np.ndarray,
    n_candidates: int,
    *,
    top_k: int = 10,
) -> np.ndarray:
    """Score every query game against every gallery game, then pool.

    For each candidate, takes the mean of the ``top_k`` highest query-gallery
    similarities. Keeps the signal from a few strongly matching games instead of
    letting a candidate's off-style games dilute their prototype.

    Returns ``(n_candidates,)``.
    """
    sims = query @ gallery.T  # (n_q, n_gallery)
    out = np.empty(n_candidates, dtype=np.float32)
    for cand in range(n_candidates):
        block = sims[:, owner == cand].ravel()
        k = min(top_k, block.size)
        out[cand] = np.partition(block, -k)[-k:].mean()
    return out


def csls(scores: np.ndarray, k: int = 10) -> np.ndarray:
    """Cross-domain similarity local scaling, to suppress hub candidates.

    ``csls(q, c) = 2 s(q, c) - r(q) - r(c)`` where each ``r`` is the mean of that
    row's / column's ``k`` highest similarities.
    """
    if scores.shape[0] <= 1 or scores.shape[1] <= 1:
        return scores
    kq = min(k, scores.shape[1])
    kc = min(k, scores.shape[0])
    r_query = np.partition(scores, -kq, axis=1)[:, -kq:].mean(axis=1, keepdims=True)
    r_cand = np.partition(scores, -kc, axis=0)[-kc:, :].mean(axis=0, keepdims=True)
    return 2 * scores - r_query - r_cand


def colour_prototypes(
    embeddings: np.ndarray,
    owner: np.ndarray,
    is_black: np.ndarray,
    n_candidates: int,
    shrinkage: float = 10.0,
) -> np.ndarray:
    """One prototype per candidate *and colour*, shrunk towards their all-game mean.

    A player's black and white games embed differently, so a white query game is
    better compared with the player's white games. With ten mixed-colour games a
    side can hold zero to ten of them, so each colour's mean is pulled towards
    the all-game mean with ``shrinkage`` pseudo-games:
    ``(sum_c + s * mean_all) / (n_c + s)``.

    Args:
        embeddings: ``(n_gallery, d)``, already L2-normalised.
        owner: ``(n_gallery,)`` candidate index per gallery game.
        is_black: ``(n_gallery,)`` whether the player held black in that game.
        n_candidates: number of candidates.
        shrinkage: ``s``; 0 uses the raw per-colour mean (and fails for a
            candidate with no games of one colour).

    Returns:
        ``(2, n_candidates, d)``: black prototypes, then white, L2-normalised.
    """
    if shrinkage < 0:
        raise ValueError(f"shrinkage must be non-negative, got {shrinkage}")
    is_black = np.asarray(is_black, dtype=bool)
    dim = embeddings.shape[1]
    counts = np.bincount(owner, minlength=n_candidates).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("a candidate has no gallery games")
    total = np.zeros((n_candidates, dim), dtype=np.float64)
    np.add.at(total, owner, embeddings)
    mean_all = total / counts[:, None]
    out = np.empty((2, n_candidates, dim), dtype=np.float32)
    for side, mask in enumerate((is_black, ~is_black)):
        sums = np.zeros((n_candidates, dim), dtype=np.float64)
        np.add.at(sums, owner[mask], embeddings[mask])
        n = np.bincount(owner[mask], minlength=n_candidates).astype(np.float64)
        denom = n + shrinkage
        if np.any(denom == 0):
            raise ValueError("a candidate has no games of one colour; use shrinkage > 0")
        out[side] = l2_normalize((sums + shrinkage * mean_all) / denom[:, None])
    return out


def score_colour_prototypes(
    queries: np.ndarray, is_black: np.ndarray, protos: np.ndarray, question: np.ndarray
) -> np.ndarray:
    """Each query game against the same-colour prototypes, averaged per question.

    Args:
        queries: ``(n_games, d)`` query game embeddings, L2-normalised.
        is_black: ``(n_games,)`` the player's colour in each query game.
        protos: :func:`colour_prototypes` output.
        question: ``(n_games,)`` question index per game, covering ``0..n-1``.
    """
    per_game = colour_game_scores(queries, is_black, protos)
    n_questions = int(question.max()) + 1
    sums = np.zeros((n_questions, protos.shape[1]), dtype=np.float64)
    np.add.at(sums, question, per_game)
    counts = np.bincount(question, minlength=n_questions)
    if np.any(counts == 0):
        raise ValueError("a question has no games")
    return (sums / counts[:, None]).astype(np.float32)


def colour_game_scores(queries: np.ndarray, is_black: np.ndarray, protos: np.ndarray) -> np.ndarray:
    """Cosine of every query game with the same-colour prototypes: ``(n_games, n_candidates)``."""
    is_black = np.asarray(is_black, dtype=bool)
    return np.where(is_black[:, None], queries @ protos[0].T, queries @ protos[1].T)


def pool_questions(
    per_game: np.ndarray,
    question: np.ndarray,
    *,
    method: str = "mean",
    temperature: float = 0.05,
) -> np.ndarray:
    """Fold per-game candidate scores into one row per question.

    ``mean``
        Average the games' scores: what :func:`score_colour_prototypes` does.
        Adding the games' softmax log-probabilities ranks exactly the same --
        each game's normaliser is the same for every candidate -- so that is
        not offered separately.
    ``softmax_mean``
        Turn each game's row into a softmax over the candidates at
        ``temperature`` and average the probabilities; the row is the log of
        that mixture. A game that singles one candidate out puts its whole mass
        there, while a lukewarm game spreads it, so one decisive game can
        outvote several vague ones -- the opposite of averaging cosines, where
        every game moves every candidate by the same kind of amount.
    ``z_mean``
        Standardise each game's row (zero mean, unit spread) before averaging,
        so every game gets the same say whatever the spread of its cosines.

    Args:
        per_game: ``(n_games, n_candidates)``.
        question: ``(n_games,)`` question index per game, covering ``0..n-1``.
    """
    question = np.asarray(question)
    n_questions = int(question.max()) + 1
    counts = np.bincount(question, minlength=n_questions)
    if np.any(counts == 0):
        raise ValueError("a question has no games")
    rows = per_game.astype(np.float64)
    if method == "softmax_mean":
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        logits = rows / temperature
        rows = np.exp(logits - _logsumexp(logits, axis=1, keepdims=True))
    elif method == "z_mean":
        rows = znorm_rows(rows).astype(np.float64)
    elif method != "mean":
        raise ValueError(f"method must be 'mean', 'softmax_mean' or 'z_mean', got {method!r}")
    sums = np.zeros((n_questions, per_game.shape[1]), dtype=np.float64)
    np.add.at(sums, question, rows)
    pooled = sums / counts[:, None]
    if method == "softmax_mean":
        pooled = np.log(np.maximum(pooled, 1e-300))
    return pooled.astype(np.float32)


def znorm_rows(scores: np.ndarray) -> np.ndarray:
    """Centre each question's row and scale it to unit standard deviation.

    A 1-game question's scores spread wider than a 5-game question's, so a
    fixed hub penalty or fusion weight bites differently on each; on z-scores
    it means the same thing for every question.
    """
    centred = scores - scores.mean(axis=1, keepdims=True)
    return (centred / np.maximum(scores.std(axis=1, keepdims=True), 1e-12)).astype(np.float32)


def linear_probe_scores(
    gallery: np.ndarray,
    owner: np.ndarray,
    queries: np.ndarray,
    question: np.ndarray,
    *,
    c: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Train a multinomial logistic regression on the gallery, score questions with it.

    Uses the candidate pool only as labelled input to the scoring rule, as the
    competition Q&A allows (Q10): the encoder is untouched. Each query game
    gets a log-probability over the candidates and a question adds its games'.

    Returns:
        ``(n_questions, n_candidates)`` summed log-probabilities.
    """
    from sklearn.linear_model import LogisticRegression

    probe = LogisticRegression(C=c, max_iter=300, random_state=seed)
    probe.fit(gallery, owner)
    if not np.array_equal(probe.classes_, np.arange(int(owner.max()) + 1)):
        raise ValueError("every candidate needs at least one gallery game")
    per_game = probe.predict_log_proba(queries)
    question = np.asarray(question)
    n_questions = int(question.max()) + 1
    sums = np.zeros((n_questions, per_game.shape[1]), dtype=np.float64)
    np.add.at(sums, question, per_game)
    return sums.astype(np.float32)


def k_reciprocal_bonus(scores: np.ndarray, k: int = 5, k_back: int | None = None) -> np.ndarray:
    """1 where a candidate is in the question's top ``k`` *and* the question in theirs.

    Each candidate ranks the questions by the same scores; ``k_back`` (default
    ``k`` scaled by questions per candidate, at least 1) is how far down that
    list the question must sit. A candidate that is merely everyone's runner-up
    -- a hub -- appears in many top-``k`` lists but can rank only a few
    questions first, so the mutual condition singles out the real pairs.

    Uses the other questions of the same set as context (as :func:`csls` does);
    never mix Public and Private questions in one call.
    """
    n_questions, n_candidates = scores.shape
    k = max(1, min(k, n_candidates))
    if k_back is None:
        k_back = max(1, round(k * n_questions / n_candidates))
    k_back = max(1, min(k_back, n_questions))
    forward = np.zeros(scores.shape, dtype=bool)
    rows = np.arange(n_questions)[:, None]
    forward[rows, np.argpartition(-scores, k - 1, axis=1)[:, :k]] = True
    backward = np.zeros(scores.shape, dtype=bool)
    cols = np.arange(n_candidates)[None, :]
    backward[np.argpartition(-scores, k_back - 1, axis=0)[:k_back, :], cols] = True
    return (forward & backward).astype(np.float32)


@dataclass(frozen=True)
class EmbeddingBackend:
    """An affine map fitted on labelled background embeddings, then re-normalised."""

    kind: str
    mean: np.ndarray
    matrix: np.ndarray

    def __call__(self, embeddings: np.ndarray) -> np.ndarray:
        return l2_normalize((embeddings - self.mean) @ self.matrix)


def fit_backend(
    embeddings: np.ndarray,
    owner: np.ndarray,
    *,
    kind: str = "wccn",
    dims: int | None = None,
    regularization: float = 0.05,
) -> EmbeddingBackend:
    """Fit WCCN or LDA on embeddings of *training* players (never the test pool).

    ``wccn``
        Whiten by the within-player covariance: directions along which one
        player's games already scatter (colour, game phase, mood) are scaled
        down, so the cosine leans on directions that separate players.
    ``lda``
        Project onto the ``dims`` directions with the largest between- to
        within-player variance ratio, then whiten them.

    ``regularization`` shrinks the within-player covariance towards a multiple
    of the identity so few-game players do not blow up small eigenvalues.
    """
    x = l2_normalize(np.asarray(embeddings, dtype=np.float64))
    owner = np.asarray(owner)
    mean = x.mean(axis=0)
    centred = x - mean
    labels, inverse, counts = np.unique(owner, return_inverse=True, return_counts=True)
    if np.any(counts < 2):
        raise ValueError("every background player needs at least two games")
    class_means = np.zeros((len(labels), x.shape[1]))
    np.add.at(class_means, inverse, centred)
    class_means /= counts[:, None]
    within = centred - class_means[inverse]
    s_within = within.T @ within / len(x)
    d = x.shape[1]
    s_within = (1 - regularization) * s_within + regularization * np.trace(s_within) / d * np.eye(d)
    if kind == "wccn":
        values, vectors = np.linalg.eigh(s_within)
        matrix = vectors @ np.diag(values.clip(min=1e-12) ** -0.5) @ vectors.T
    elif kind == "lda":
        from scipy.linalg import eigh

        s_between = (class_means * counts[:, None]).T @ class_means / len(x)
        values, vectors = eigh(s_between, s_within)  # vectors.T @ s_within @ vectors = I
        keep = min(dims or d, d)
        matrix = vectors[:, np.argsort(values)[::-1][:keep]]
    else:
        raise ValueError(f"kind must be 'wccn' or 'lda', got {kind!r}")
    return EmbeddingBackend(
        kind=kind, mean=mean.astype(np.float32), matrix=matrix.astype(np.float32)
    )


def gallery_hubness(
    embeddings: np.ndarray,
    owner: np.ndarray,
    is_black: np.ndarray,
    protos: np.ndarray,
    k: int = 30,
) -> np.ndarray:
    """How close each candidate sits to *other* players' games: a hub penalty.

    CSLS takes a candidate's neighbourhood from the questions, so its strength
    depends on how many questions there are. This uses the gallery instead:
    every gallery game is scored against the same-colour prototypes, its own
    player masked out, and each candidate's penalty is the mean of its ``k``
    highest scores. Subtract ``weight * penalty`` from the score matrix.

    Returns:
        ``(n_candidates,)``.
    """
    is_black = np.asarray(is_black, dtype=bool)
    scores = np.where(is_black[:, None], embeddings @ protos[0].T, embeddings @ protos[1].T)
    scores[np.arange(len(scores)), owner] = -np.inf
    k = min(k, len(scores) - 1)
    return np.partition(scores, -k, axis=0)[-k:].mean(axis=0).astype(np.float32)


def apply_rank_prior(
    scores: np.ndarray,
    query_rank_logprob: np.ndarray,
    candidate_rank: np.ndarray,
    weight: float = 1.0,
) -> np.ndarray:
    """Add a soft rank-compatibility bonus.

    Args:
        scores: ``(n_questions, n_candidates)``.
        query_rank_logprob: ``(n_questions, n_ranks)`` log-probabilities.
        candidate_rank: ``(n_candidates,)`` predicted rank index per candidate.
        weight: 0 disables the prior; large values approach a hard filter, which
            is exactly what we do not want.
    """
    return scores + weight * query_rank_logprob[:, candidate_rank]


def handicap_log_likelihood(
    query_hd: Sequence[Sequence[int]],
    gallery_hd: Sequence[Sequence[int]],
    prior_strength: float = 2.0,
) -> np.ndarray:
    """Log-likelihood of each question's HD tags under each candidate's handicap rate.

    Only ``HD == 1`` counts as a handicap game; ``HD >= 2`` records have no setup
    stones and are treated like ``HD == 0``. A candidate's rate is smoothed
    towards the mean rate of all candidates,
    ``p_c = (k_c + s * m) / (n_c + s)``, so a gallery with no handicap games
    still gives a finite penalty rather than ``-inf``.

    Args:
        query_hd: one sequence of HD values per question.
        gallery_hd: one sequence of HD values per candidate.
        prior_strength: ``s``, the pseudo-count pulling each rate towards ``m``.

    Returns:
        ``(n_questions, n_candidates)`` summed ``log p_c`` / ``log(1 - p_c)``.
    """
    if prior_strength < 0:
        raise ValueError(f"prior_strength must be non-negative, got {prior_strength}")
    taken = np.array([np.count_nonzero(np.asarray(g) == 1) for g in gallery_hd], dtype=np.float64)
    played = np.array([len(g) for g in gallery_hd], dtype=np.float64)
    if np.any(played == 0):
        raise ValueError("a candidate has no gallery games")
    mean_rate = float(np.mean(taken / played))
    rate = (taken + prior_strength * mean_rate) / (played + prior_strength)
    # Only reachable when no candidate (or every one) ever took a handicap.
    rate = np.clip(rate, 1e-6, 1 - 1e-6)

    q_taken = np.array([np.count_nonzero(np.asarray(q) == 1) for q in query_hd], dtype=np.float64)
    q_other = np.array([len(q) for q in query_hd], dtype=np.float64) - q_taken
    return (
        q_taken[:, None] * np.log(rate)[None, :] + q_other[:, None] * np.log1p(-rate)[None, :]
    ).astype(np.float32)


def apply_handicap_prior(scores: np.ndarray, loglik: np.ndarray, weight: float) -> np.ndarray:
    """``scores + weight * loglik``; ``weight == 0`` returns ``scores`` unchanged."""
    if weight == 0:
        return scores
    if loglik.shape != scores.shape:
        raise ValueError(f"loglik has shape {loglik.shape}, scores {scores.shape}")
    return scores + weight * loglik


def filter_by_rank(
    scores: np.ndarray,
    query_rank_logits: np.ndarray,
    candidate_rank: np.ndarray,
    tolerance: int = 1,
) -> np.ndarray:
    """Keep identity scores for candidates near the predicted query rank.

    This is a hard inference-time pool restriction, intentionally separate from
    the embedding so the identity fingerprint is unchanged. ``tolerance=1``
    keeps the predicted rank and its immediate neighbours.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    if scores.ndim != 2 or query_rank_logits.ndim != 2:
        raise ValueError("scores and query_rank_logits must be 2-D")
    if scores.shape[0] != query_rank_logits.shape[0]:
        raise ValueError("scores and query_rank_logits must have the same number of queries")
    if scores.shape[1] != len(candidate_rank):
        raise ValueError("candidate_rank must align with score columns")

    predicted = np.argmax(query_rank_logits, axis=1)
    allowed = np.abs(np.asarray(candidate_rank)[None, :] - predicted[:, None]) <= tolerance
    filtered = np.array(scores, copy=True)
    filtered[~allowed] = -np.inf
    return filtered


def fuse_scores(
    ngram_scores: np.ndarray,
    cnn_scores: np.ndarray,
    *,
    ngram_weight: float = 0.5,
    cnn_weight: float = 0.5,
    normalize: bool = True,
) -> np.ndarray:
    """Fuse aligned n-gram and CNN candidate scores for ranking.

    The inputs must use identical query and candidate ordering. Row-wise
    z-score normalization makes the weights comparable when the two models'
    score scales differ; set ``normalize=False`` to blend raw scores.
    """
    ngram_scores = np.asarray(ngram_scores, dtype=np.float32)
    cnn_scores = np.asarray(cnn_scores, dtype=np.float32)
    if ngram_scores.ndim != 2 or cnn_scores.ndim != 2:
        raise ValueError("both score matrices must be 2-D")
    if ngram_scores.shape != cnn_scores.shape:
        raise ValueError("score matrices must have the same shape and ordering")
    if ngram_weight < 0 or cnn_weight < 0 or ngram_weight + cnn_weight <= 0:
        raise ValueError("score weights must be non-negative and not both zero")

    def scale(scores: np.ndarray) -> np.ndarray:
        centered = scores - scores.mean(axis=1, keepdims=True)
        deviation = scores.std(axis=1, keepdims=True)
        return centered / np.maximum(deviation, 1e-12)

    if normalize:
        ngram_scores = scale(ngram_scores)
        cnn_scores = scale(cnn_scores)
    total = ngram_weight + cnn_weight
    return (ngram_weight * ngram_scores + cnn_weight * cnn_scores) / total


def sinkhorn(scores: np.ndarray, temperature: float = 0.05, iters: int = 50) -> np.ndarray:
    """Balance a score matrix towards a one-to-one question/candidate matching.

    Only sensible when each candidate is the answer to at most one question.
    Returns log-domain scores that can still be ranked for Top-5.
    """
    log_p = scores / temperature
    for _ in range(iters):
        log_p -= _logsumexp(log_p, axis=1, keepdims=True)
        log_p -= _logsumexp(log_p, axis=0, keepdims=True)
    return log_p


def _logsumexp(x: np.ndarray, axis: int, keepdims: bool = False) -> np.ndarray:
    peak = np.max(x, axis=axis, keepdims=True)
    out = peak + np.log(np.exp(x - peak).sum(axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)
