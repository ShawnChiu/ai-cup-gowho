"""Mixing saved embeddings or score matrices into one ranking, and scoring the mix.

The submission pipeline that produced the best Public score so far is:

1. every member (a CNN checkpoint or a move-sequence model) is turned into a
   ``(questions, candidates)`` score matrix with the same backend -- L2-normalise,
   same-colour prototypes with shrinkage 10, gallery hubness 0.5 / k=30;
2. CNN members are averaged inside *groups* (e.g. split2 epochs, old-split
   models) and the groups are combined with fixed weights;
3. the sequence members are averaged, and CNN and sequence scores are mixed as
   ``(1 - w) * z(cnn) + w * z(seq)`` with a *global* z-score, then rescaled to the
   CNN matrix's standard deviation so the Sinkhorn temperature keeps its meaning;
4. optionally, a reranker's scores on each question's top candidates are mixed
   in (:func:`mix_rerank`);
5. :func:`sinkhorn_capped` balances questions against candidates (each
   candidate answers at most one question) and the Top-5 is read off;
   :func:`sinkhorn_two_slot` lets a candidate take a second question at a cost,
   for question sets where some players appear twice.

A member file is either an embedding ``.npz`` (``G``, ``Q``, ``owner``,
``gblack``, ``qblack``, ``qidx``, ``cids``, ``qids``) or a score ``.npz`` as saved
by ``moveseq-eval`` (``scores``, ``question_ids``, ``candidate_ids``). Score files
are realigned to the reference ordering by id. A bare ``G``/``Q`` file (older
sequence-model dumps) borrows the layout of the reference embedding file.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .matching import (
    _logsumexp,
    colour_prototypes,
    gallery_hubness,
    l2_normalize,
    score_colour_prototypes,
)

#: Keys an embedding file needs besides ``G`` and ``Q``.
LAYOUT_KEYS = ("owner", "gblack", "qblack", "qidx", "cids", "qids")

#: Official points for a hit at rank 1..5.
RANK_POINTS = np.exp(-np.arange(5))


@dataclass(frozen=True)
class Backend:
    """How an embedding file becomes a score matrix."""

    shrinkage: float = 10.0
    hubness: float = 0.5
    hubness_k: int = 30


DEFAULT_BACKEND = Backend()


def embedding_scores(emb: dict, backend: Backend = DEFAULT_BACKEND) -> np.ndarray:
    """Same-colour prototype scores with a gallery hubness penalty, ``float32``."""
    gallery = l2_normalize(np.asarray(emb["G"], dtype=np.float32))
    queries = l2_normalize(np.asarray(emb["Q"], dtype=np.float32))
    n = len(emb["cids"])
    protos = colour_prototypes(gallery, emb["owner"], emb["gblack"], n, shrinkage=backend.shrinkage)
    scores = score_colour_prototypes(queries, emb["qblack"], protos, emb["qidx"])
    if backend.hubness > 0:
        penalty = gallery_hubness(gallery, emb["owner"], emb["gblack"], protos, k=backend.hubness_k)
        scores = scores - backend.hubness * penalty
    return scores


def load_member(
    path: str | Path,
    question_ids: np.ndarray,
    candidate_ids: np.ndarray,
    backend: Backend = DEFAULT_BACKEND,
    layout: dict | None = None,
) -> np.ndarray:
    """One member's ``float64`` score matrix in the given question/candidate order.

    ``layout`` supplies :data:`LAYOUT_KEYS` for a file that holds only ``G`` and
    ``Q``; it must come from an embedding of the very same games.
    """
    data = dict(np.load(path))
    if "scores" not in data and "qids" not in data:
        if layout is None:
            raise ValueError(f"{path}: only G/Q stored and no layout given")
        if len(data["G"]) != len(layout["owner"]) or len(data["Q"]) != len(layout["qidx"]):
            raise ValueError(f"{path}: game counts differ from the layout file")
        data.update({k: layout[k] for k in LAYOUT_KEYS})
    if "scores" in data:
        qids, cids, scores = data["question_ids"], data["candidate_ids"], data["scores"]
    else:
        qids, cids, scores = data["qids"], data["cids"], embedding_scores(data, backend)
    qids, cids = np.asarray(qids).astype(str), np.asarray(cids).astype(str)
    q_pos = {q: i for i, q in enumerate(qids)}
    c_pos = {c: i for i, c in enumerate(cids)}
    want_q, want_c = np.asarray(question_ids).astype(str), np.asarray(candidate_ids).astype(str)
    if set(q_pos) != set(want_q) or set(c_pos) != set(want_c) or len(qids) != len(want_q):
        raise ValueError(f"{path}: questions or candidates differ from the reference")
    rows = [q_pos[q] for q in want_q]
    cols = [c_pos[c] for c in want_c]
    return np.asarray(scores, dtype=np.float64)[np.ix_(rows, cols)]


def global_z(scores: np.ndarray) -> np.ndarray:
    """Z-score over the whole matrix (not per row)."""
    return (scores - scores.mean()) / scores.std()


def combine(
    cnn_groups: Sequence[tuple[float, Sequence[np.ndarray]]],
    seq: Sequence[np.ndarray] = (),
    seq_weight: float = 0.0,
) -> np.ndarray:
    """CNN groups weighted, sequence members averaged, mixed on a common scale.

    The result has the CNN mix's standard deviation, so a Sinkhorn temperature
    tuned on CNN-only scores still applies.
    """
    if not cnn_groups:
        raise ValueError("need at least one CNN group")
    total = sum(weight for weight, _ in cnn_groups)
    if total <= 0 or any(weight < 0 for weight, _ in cnn_groups):
        raise ValueError("CNN group weights must be non-negative and not all zero")
    cnn = sum(weight / total * np.mean(members, axis=0) for weight, members in cnn_groups)
    if not seq or seq_weight <= 0:
        return cnn
    if not 0 < seq_weight <= 1:
        raise ValueError(f"seq_weight must be in (0, 1], got {seq_weight}")
    mixed = (1 - seq_weight) * global_z(cnn) + seq_weight * global_z(np.mean(seq, axis=0))
    return mixed * (cnn.std() / mixed.std())


def sinkhorn_capped(
    scores: np.ndarray, temperature: float = 0.05, iters: int = 100, cap: float = 1.0
) -> np.ndarray:
    """Rows sum to one; each candidate column receives at most ``cap`` in total.

    Unlike :func:`gowho.matching.sinkhorn` this works for more candidates than
    questions: a slack row absorbs the unused candidate mass. Returns log-domain
    scores to be ranked.
    """
    n, c = scores.shape
    if c * cap <= n:
        raise ValueError("need more candidate capacity than questions")
    logits = scores / temperature
    logits = logits - _logsumexp(logits, axis=1)[:, None]
    kernel = np.vstack([logits, np.zeros((1, c))])
    row_mass = np.concatenate([np.zeros(n), [np.log(c * cap - n)]])
    col_mass = np.full(c, np.log(cap))
    v = np.zeros(c)
    for _ in range(iters):
        u = row_mass - _logsumexp(kernel + v[None, :], axis=1)
        v = col_mass - _logsumexp(kernel + u[:, None], axis=0)
    return (kernel + u[:, None] + v[None, :])[:n]


def sinkhorn_two_slot(
    scores: np.ndarray, temperature: float = 0.05, penalty: float | None = None, iters: int = 100
) -> np.ndarray:
    """:func:`sinkhorn_capped` with a second, discounted slot per candidate.

    Every candidate becomes two columns of capacity one; the second column's
    logit is lowered by ``penalty`` (in units of ``scores / temperature``). A
    candidate's score is the log of its total mass over both slots. ``None`` or
    ``inf`` is the plain one-slot version.
    """
    if penalty is None or np.isinf(penalty):
        return sinkhorn_capped(scores, temperature, iters)
    c = scores.shape[1]
    out = sinkhorn_capped(np.hstack([scores, scores - penalty * temperature]), temperature, iters)
    return np.logaddexp(out[:, :c], out[:, c:])


def mix_rerank(scores: np.ndarray, rerank: np.ndarray, weight: float) -> np.ndarray:
    """Add a reranker's z-scored scores, keeping the input's standard deviation.

    ``rerank`` is NaN outside each question's reranked candidates. Its finite
    entries are z-scored over the whole matrix; a missing entry takes the lowest
    z of its row, so unreranked candidates never overtake reranked ones by the
    reranker term alone.
    """
    finite = np.isfinite(rerank)
    if not finite.any(axis=1).all():
        raise ValueError("every question needs at least one reranker score")
    z = (rerank - rerank[finite].mean()) / rerank[finite].std()
    row_min = np.min(np.where(finite, z, np.inf), axis=1, keepdims=True)
    mixed = scores + weight * np.where(finite, z, row_min)
    return mixed * (scores.std() / mixed.std())


def fuse_rerank(reranks: Sequence[np.ndarray]) -> np.ndarray:
    """Mean of rerankers' z-scored scores (B110, issue #132).

    Each matrix is z-scored over its finite entries; all must score the same
    candidates (NaN elsewhere, kept NaN). The result goes to :func:`mix_rerank`.
    """
    finite = np.isfinite(reranks[0])
    zs = []
    for r in reranks:
        if not np.array_equal(np.isfinite(r), finite):
            raise ValueError("fused rerankers must score the same candidates")
        r = np.asarray(r, dtype=np.float64)
        zs.append(np.where(finite, (r - r[finite].mean()) / r[finite].std(), np.nan))
    return sum(zs) / len(zs)


def local_features(embeddings: Sequence[np.ndarray], black: np.ndarray) -> np.ndarray:
    """Per-game features for :func:`top5_local_rerank`: L2-normalised members side by side, plus colour."""
    parts = [l2_normalize(np.asarray(e, dtype=np.float64)) for e in embeddings]
    return np.hstack([*parts, np.asarray(black, dtype=np.float64)[:, None]])


def _z_in_row(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=1, keepdims=True)
    sd[sd < 1e-12] = 1.0
    return (x - x.mean(axis=1, keepdims=True)) / sd


def top5_local_rerank(
    scores: np.ndarray,
    gallery_features: np.ndarray,
    gallery_owner: np.ndarray,
    query_features: np.ndarray,
    query_question: np.ndarray,
    weight: float = 0.5,
    c: float = 0.03,
    max_iter: int = 300,
) -> np.ndarray:
    """Reorder each question's top 5 with a classifier trained on just those five players.

    For question ``i`` the five best candidates of ``scores`` (read after
    Sinkhorn) get a 5-class logistic regression on their gallery games, features
    standardised on those games; ``g`` is the summed log-probability of the
    question's games. The new order sorts ``z(scores) + weight * z(g)``, both
    z-scored inside the five, so the set of five never changes. Returns
    ``(questions, 5)`` candidate indices.
    """
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    top5 = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    if weight == 0:
        return top5
    by_owner = {k: np.flatnonzero(gallery_owner == k) for k in np.unique(top5)}
    g = np.zeros(top5.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for i, row in enumerate(top5):
            # fit in a fixed class order so a question's result is reproducible
            players = np.sort(row)
            games = [by_owner[k] for k in players]
            x = gallery_features[np.concatenate(games)]
            y = np.repeat(np.arange(5), [len(r) for r in games])
            mu, sd = x.mean(axis=0), x.std(axis=0)
            sd[sd < 1e-8] = 1.0
            clf = LogisticRegression(C=c, max_iter=max_iter, solver="lbfgs").fit((x - mu) / sd, y)
            q = (query_features[query_question == i] - mu) / sd
            g[i] = clf.predict_log_proba(q).sum(axis=0)[np.searchsorted(players, row)]
    key = _z_in_row(np.take_along_axis(scores, top5, axis=1)) + weight * _z_in_row(g)
    return np.take_along_axis(top5, np.argsort(-key, axis=1, kind="stable"), axis=1)


def official_points(scores: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-question points: ``exp(-r)`` for the true candidate at rank ``r < 5``."""
    top5 = np.argsort(-scores, axis=1)[:, :5]
    return ((top5 == np.asarray(truth)[:, None]) * RANK_POINTS).sum(axis=1)


def one_per_player_samples(
    sizes: np.ndarray,
    truth: np.ndarray,
    n_samples: int = 40,
    per_size: int = 100,
    seed: int = 1,
) -> list[np.ndarray]:
    """Question subsets in which no player is the answer twice.

    Each subset has ``per_size`` questions of every size (1, 2, 3, 5 games),
    shuffled, mimicking a test set where each candidate is asked about at most
    once -- the regime in which Sinkhorn balancing is valid. The draw order is
    fixed, so the same ``seed`` always gives the same subsets.
    """
    rng = np.random.default_rng(seed)
    sizes, truth = np.asarray(sizes), np.asarray(truth)
    out = []
    for _ in range(n_samples):
        picked, used = [], set()
        for k in rng.permutation([1, 2, 3, 5] * per_size):
            pool = np.flatnonzero(sizes == k)
            while True:
                i = rng.choice(pool)
                if truth[i] not in used:
                    break
            picked.append(i)
            used.add(truth[i])
        out.append(np.array(picked))
    return out


def one_per_player_score(
    scores: np.ndarray,
    truth: np.ndarray,
    samples: Sequence[np.ndarray],
    temperature: float = 0.05,
    second_slot_penalty: float | None = None,
) -> np.ndarray:
    """Mean official points per subset after Sinkhorn on that subset alone."""
    return np.array(
        [
            official_points(
                sinkhorn_two_slot(scores[s], temperature, second_slot_penalty), truth[s]
            ).mean()
            for s in samples
        ]
    )
