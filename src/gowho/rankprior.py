"""Opponent-anchored rank prior: a player's rank read off who they played against.

What the identity scores cannot add is the *question* player's rank: guessing it
from their own moves repeats what the embedding already knows (B40, issue #54).
The other side of each game carries rank information from outside those moves.
The move-sequence model's ArcFace head often recognises the opponent as one of
the training players, whose rank file is a label rather than a guess, and the
server pairs players by rank: an even game (HD0) between equals, HD1 between
players one level apart with the weaker one in black.

* :func:`build_kernel` counts ``rank(player) - rank(opponent)`` per game type on
  training games whose opponent the head recognises with confidence;
* :func:`opponent_rank_distribution` turns an opponent-side embedding into a
  distribution over that opponent's rank (head softmax summed by rank file);
* :func:`game_likelihood` pushes it through the kernel to a likelihood of the
  player's rank, :func:`rank_posteriors` multiplies the games of a candidate's
  gallery or of a question;
* :func:`rank_prior_term` scores how well a question's and a candidate's rank
  agree, ``log sum_r P_q(r) P_c(r) - log sum_r P_q(r) pi(r)`` with ``pi`` the
  pool's mean candidate posterior.

``ensemble.rank_prior`` adds ``weight * sd(scores) * term`` to the mixed scores
before Sinkhorn. The research record is issue #154 (B126).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import RANKS

N_RANKS = len(RANKS)
GAME_TYPES = ("even", "hd1_black", "hd1_white")
"""Rows of the kernel: HD0, HD1 with the player in black, HD1 with the player in white."""

EMBEDDING_KEYS = (
    "opp_gal",
    "opp_q",
    "gal_owner",
    "gal_black",
    "gal_hd1",
    "q_question",
    "q_black",
    "q_hd1",
    "qids",
    "cids",
)
"""What :func:`pool_term` reads from a ``moveseq-eval`` embeddings file."""


def game_type(hd1: np.ndarray, black: np.ndarray) -> np.ndarray:
    """Kernel row of each game: 0 even, 1 HD1 with the player in black, 2 HD1 in white."""
    return np.where(np.asarray(hd1, bool), np.where(np.asarray(black, bool), 1, 2), 0)


def build_kernel(
    player_rank: np.ndarray,
    opponent_rank: np.ndarray,
    hd1: np.ndarray,
    black: np.ndarray,
    *,
    n_ranks: int = N_RANKS,
    pseudo_count: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """``(counts, kernel)``, both ``(3, 2 * n_ranks - 1)``, columns ``d = -(n-1) .. n-1``.

    ``counts[t, d + n - 1]`` is the number of games of type ``t`` in which the
    player is ``d`` levels above the opponent; ``kernel`` adds ``pseudo_count`` to
    every cell and normalises each row.
    """
    d = np.asarray(player_rank, np.int64) - np.asarray(opponent_rank, np.int64)
    if len(d) and np.abs(d).max() >= n_ranks:
        raise ValueError(f"rank differences must lie within ±{n_ranks - 1}")
    types = game_type(hd1, black)
    counts = np.zeros((len(GAME_TYPES), 2 * n_ranks - 1))
    for t in range(len(GAME_TYPES)):
        counts[t] = np.bincount(d[types == t] + n_ranks - 1, minlength=2 * n_ranks - 1)
    kernel = np.ones_like(counts) * pseudo_count
    kernel += counts
    return counts, kernel / kernel.sum(axis=1, keepdims=True)


def opponent_rank_distribution(
    opponents: np.ndarray,
    head: np.ndarray,
    class_rank: np.ndarray,
    *,
    scale: float = 32.0,
    n_ranks: int = N_RANKS,
    batch: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """``(distribution, confidence)``: the opponent's rank per game and the head's top softmax.

    ``head`` holds L2-normalised class weights; ``class_rank`` the rank index of
    each class. The softmax runs over these classes only.
    """
    x = opponents / np.linalg.norm(opponents, axis=1, keepdims=True)
    onehot = np.eye(n_ranks)[np.asarray(class_rank)]
    dist = np.zeros((len(x), n_ranks))
    confidence = np.zeros(len(x))
    for start in range(0, len(x), batch):
        logits = float(scale) * (x[start : start + batch] @ head.T)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        dist[start : start + batch] = p @ onehot
        confidence[start : start + batch] = p.max(axis=1)
    return dist, confidence


def game_likelihood(
    distribution: np.ndarray, hd1: np.ndarray, black: np.ndarray, kernel: np.ndarray
) -> np.ndarray:
    """``(n_games, n_ranks)``: ``L[g, r] = sum_k P(opponent = k) * kernel[type, r - k]``."""
    n_ranks = distribution.shape[1]
    rows = kernel[game_type(hd1, black)]
    out = np.zeros((len(distribution), n_ranks))
    for r in range(n_ranks):
        out[:, r] = (distribution * rows[:, r - np.arange(n_ranks) + n_ranks - 1]).sum(axis=1)
    return out


def rank_posteriors(
    likelihood: np.ndarray, groups: np.ndarray, n_groups: int, alpha: float
) -> np.ndarray:
    """``(n_groups, n_ranks)``: each group's games' likelihoods to the power ``alpha``, multiplied."""
    log_p = np.zeros((n_groups, likelihood.shape[1]))
    np.add.at(log_p, np.asarray(groups), alpha * np.log(likelihood + 1e-12))
    log_p -= log_p.max(axis=1, keepdims=True)
    p = np.exp(log_p)
    return p / p.sum(axis=1, keepdims=True)


def rank_prior_term(question_posterior: np.ndarray, candidate_posterior: np.ndarray) -> np.ndarray:
    """``(questions, candidates)``: how much more likely the two ranks agree than by chance."""
    mean = candidate_posterior.mean(axis=0)
    agree = np.log(question_posterior @ candidate_posterior.T + 1e-12)
    return agree - np.log(question_posterior @ mean + 1e-12)[:, None]


@dataclass
class RankPriorModel:
    """What ``rank-prior`` writes and ``ensemble.rank_prior`` reads.

    ``head`` is the encoder's ArcFace weights for the classes whose rank is
    known (L2-normalised), ``class_rank`` their rank index, ``scale`` the
    ArcFace scale, ``kernel``/``counts`` as in :func:`build_kernel`.
    """

    head: np.ndarray
    class_rank: np.ndarray
    scale: float
    kernel: np.ndarray
    counts: np.ndarray
    min_confidence: float

    @property
    def n_ranks(self) -> int:
        return (self.kernel.shape[1] + 1) // 2

    def save(self, path: str | Path, **extra) -> None:
        np.savez(
            path,
            head=self.head,
            class_rank=self.class_rank,
            scale=self.scale,
            kernel=self.kernel,
            counts=self.counts,
            min_confidence=self.min_confidence,
            **extra,
        )

    @classmethod
    def load(cls, path: str | Path) -> RankPriorModel:
        f = np.load(path)
        return cls(
            head=f["head"],
            class_rank=f["class_rank"],
            scale=float(f["scale"]),
            kernel=f["kernel"],
            counts=f["counts"],
            min_confidence=float(f["min_confidence"]),
        )


def opponent_heads(
    model,
    store,
    rows: np.ndarray,
    n_classes: int,
    *,
    chunk: int = 16384,
    batch_size: int = 512,
    amp: bool = True,
    progress=None,
) -> np.ndarray:
    """``(4, len(rows))`` float32 for the opponent side of store games ``rows``.

    Rows of the result: the ArcFace head's top softmax and its class over the
    first ``n_classes`` classes, then the same over all classes (external
    players included). The colour is flipped, everything else as for the owner.
    """
    import torch

    from .moveseq.features import store_features
    from .moveseq.inference import embed_games
    from .moveseq.model import pad_games

    device = next(model.parameters()).device
    weight = torch.nn.functional.normalize(model.identity_head.weight.detach().float(), dim=1)
    scale = float(model.identity_head.scale)
    owner_black = (store.meta["color"] == "B").to_numpy()
    hd1 = (store.meta["hd"] == 1).to_numpy()
    out = np.zeros((4, len(rows)), np.float32)
    for start in range(0, len(rows), chunk):
        part = rows[start : start + chunk]
        moves = pad_games([store.moves(i) for i in part], model.max_moves)
        features = None
        if model.exact_features:
            features = store_features(store, part, model.exact_features, model.max_moves, None)
        embeddings = embed_games(
            model, moves, ~owner_black[part], hd1[part], features, batch_size=batch_size, amp=amp
        )
        with torch.no_grad():
            for i in range(0, len(embeddings), 2048):
                x = torch.as_tensor(embeddings[i : i + 2048], device=device).float()
                logits = scale * torch.nn.functional.normalize(x, dim=1) @ weight.T
                known = torch.softmax(logits[:, :n_classes], 1).max(1)
                every = torch.softmax(logits, 1).max(1)
                at = slice(start + i, start + i + len(x))
                out[0, at] = known.values.cpu().numpy()
                out[1, at] = known.indices.cpu().numpy()
                out[2, at] = every.values.cpu().numpy()
                out[3, at] = every.indices.cpu().numpy()
        if progress is not None:
            progress(min(start + chunk, len(rows)))
    return out


def pool_term(emb: dict, model: RankPriorModel, alpha: float) -> np.ndarray:
    """:func:`rank_prior_term` for one pool, in the file's question and candidate order.

    ``emb`` is a ``moveseq-eval`` embeddings file saved with
    ``eval.opponent_embeddings`` (:data:`EMBEDDING_KEYS`). Only the pool's own
    gallery and questions are used.
    """
    missing = [k for k in EMBEDDING_KEYS if k not in emb]
    if missing:
        raise ValueError(f"embeddings file lacks {missing}; save it with eval.opponent_embeddings")
    n_q, n_c = len(emb["qids"]), len(emb["cids"])

    def posterior(side: str, black: str, hd1: str, groups: str, n: int) -> np.ndarray:
        dist, _ = opponent_rank_distribution(
            emb[side], model.head, model.class_rank, scale=model.scale, n_ranks=model.n_ranks
        )
        likelihood = game_likelihood(dist, emb[hd1], emb[black], model.kernel)
        return rank_posteriors(likelihood, emb[groups], n, alpha)

    candidates = posterior("opp_gal", "gal_black", "gal_hd1", "gal_owner", n_c)
    questions = posterior("opp_q", "q_black", "q_hd1", "q_question", n_q)
    return rank_prior_term(questions, candidates)


# --- several heads and the opponent community (B134, issue #161) ------------------


def opponent_class_probs(
    opponents: np.ndarray, head: np.ndarray, *, scale: float = 32.0, batch: int = 2048
) -> np.ndarray:
    """``(n_games, n_classes)`` float32: the head's softmax over its classes, per game."""
    x = opponents / np.linalg.norm(opponents, axis=1, keepdims=True)
    out = np.zeros((len(x), head.shape[0]), np.float32)
    for start in range(0, len(x), batch):
        logits = float(scale) * (x[start : start + batch] @ head.T)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        out[start : start + batch] = p
    return out


def load_head(path: str | Path, n_classes: int) -> np.ndarray:
    """L2-normalised ArcFace weights of the first ``n_classes`` classes.

    ``path`` is a ``rank-prior`` output (``.npz`` with ``head``) or a
    ``moveseq-train`` checkpoint (``identity_head.weight`` in its state).
    """
    if str(path).endswith(".npz"):
        weight = np.load(path)["head"]
    else:
        import torch

        state = torch.load(path, map_location="cpu", weights_only=False)["state"]
        weight = state["identity_head.weight"].float().numpy()
    if len(weight) < n_classes:
        raise ValueError(f"{path}: head has {len(weight)} classes, fewer than {n_classes}")
    weight = weight[:n_classes]
    return weight / np.linalg.norm(weight, axis=1, keepdims=True)


def opponent_graph(
    owner_class: np.ndarray,
    opponent_class: np.ndarray,
    confidence: np.ndarray,
    n_classes: int,
    *,
    min_confidence: float = 0.9,
):
    """Row-normalised who-played-whom graph of the training players (scipy CSR).

    One edge per training game whose opponent the head recognises with at least
    ``min_confidence``, made symmetric; each row is divided by its degree.
    """
    import scipy.sparse as sp

    keep = (np.asarray(confidence) >= min_confidence) & (np.asarray(owner_class) >= 0)
    rows = np.asarray(owner_class)[keep].astype(np.int64)
    cols = np.asarray(opponent_class)[keep].astype(np.int64)
    a = sp.coo_matrix((np.ones(keep.sum()), (rows, cols)), shape=(n_classes, n_classes)).tocsr()
    a = a + a.T
    degree = np.asarray(a.sum(axis=1)).ravel()
    return sp.diags(1 / np.maximum(degree, 1)) @ a


def community_term(
    gallery_probs: np.ndarray,
    question_probs: np.ndarray,
    gal_owner: np.ndarray,
    q_question: np.ndarray,
    graph,
    n_candidates: int,
    n_questions: int,
    *,
    threshold: float = 0.5,
) -> tuple[np.ndarray, float]:
    """``(term, coverage)``: do a question's and a candidate's opponents move in the same circle.

    Each game whose opponent the head recognises with at least ``threshold``
    votes for that opponent with its confidence; a side's vote vector is spread
    once over ``graph`` and L2-normalised, the term is the cosine of the two.
    Rows are centred, questions without a recognised opponent get 0, and the
    matrix is divided by its standard deviation. ``coverage`` is the share of
    questions with a recognised opponent.
    """
    import scipy.sparse as sp

    n_classes = graph.shape[0]

    def spread(probs, groups, n):
        top, cls = probs.max(axis=1), probs.argmax(axis=1)
        keep = top >= threshold
        votes = sp.coo_matrix(
            (top[keep], (np.asarray(groups)[keep], cls[keep])), shape=(n, n_classes)
        ).tocsr()
        out = (votes @ graph).toarray()
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return out, np.asarray(votes.sum(axis=1)).ravel() > 0

    candidates, _ = spread(gallery_probs, gal_owner, n_candidates)
    questions, has = spread(question_probs, q_question, n_questions)
    term = questions @ candidates.T
    term = term - term.mean(axis=1, keepdims=True)
    term[~has] = 0
    return term / term.std(), float(has.mean())


def heads_pool_terms(
    embs: list[dict],
    heads: list[np.ndarray],
    model: RankPriorModel,
    alpha: float,
    graph=None,
    *,
    threshold: float = 0.5,
    wide: tuple[dict, np.ndarray, np.ndarray, float] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """``(rank term, community term or None)`` with the opponent read by several heads.

    ``embs[i]`` is the ``moveseq-eval`` embeddings file of the encoder whose
    head is ``heads[i]`` (same games in the same order); the heads' softmaxes
    over the training classes are averaged. The kernel and the class ranks are
    ``model``'s. With one head the rank term equals :func:`pool_term`'s up to
    float32 rounding.

    ``wide = (emb, head, class_rank, weight)`` adds a head over a wider class
    set (e.g. every player of the store, B137): the opponent's rank
    distribution becomes ``(1 - weight)·heads + weight·wide`` before the
    kernel. Only the rank term changes; the community term keeps ``heads``.
    """
    first = embs[0]
    for emb in embs:
        missing = [k for k in EMBEDDING_KEYS if k not in emb]
        if missing:
            raise ValueError(
                f"embeddings file lacks {missing}; save it with eval.opponent_embeddings"
            )
    for emb in embs[1:]:
        for key in ("gal_owner", "gal_black", "gal_hd1", "q_question", "q_black", "q_hd1"):
            if not np.array_equal(emb[key], first[key]):
                raise ValueError(f"embedding files differ in {key}")
    n_q, n_c = len(first["qids"]), len(first["cids"])

    def probs(side: str) -> np.ndarray:
        total = sum(
            opponent_class_probs(emb[side], head, scale=model.scale)
            for emb, head in zip(embs, heads)
        )
        return total / len(heads)

    p_gal, p_q = probs("opp_gal"), probs("opp_q")
    onehot = np.eye(model.n_ranks)[np.asarray(model.class_rank)]
    if wide is not None:
        w_emb, w_head, w_rank, w_weight = wide
        for key in ("gal_owner", "gal_black", "gal_hd1", "q_question", "q_black", "q_hd1"):
            if not np.array_equal(w_emb[key], first[key]):
                raise ValueError(f"wide head embedding file differs in {key}")
        if len(w_rank) != len(w_head):
            raise ValueError("wide head: class_rank and head sizes differ")
        w_onehot = np.eye(model.n_ranks)[np.asarray(w_rank)]

    def rank_dist(p, side):
        dist = p @ onehot
        if wide is not None and w_weight:
            wide_p = opponent_class_probs(w_emb[side], w_head, scale=model.scale)
            dist = (1 - w_weight) * dist + w_weight * (wide_p @ w_onehot)
        return dist

    def posterior(dist, black, hd1, groups, n):
        likelihood = game_likelihood(dist, first[hd1], first[black], model.kernel)
        return rank_posteriors(likelihood, first[groups], n, alpha)

    rank = rank_prior_term(
        posterior(rank_dist(p_q, "opp_q"), "q_black", "q_hd1", "q_question", n_q),
        posterior(rank_dist(p_gal, "opp_gal"), "gal_black", "gal_hd1", "gal_owner", n_c),
    )
    if graph is None:
        return rank, None
    community, _ = community_term(
        p_gal, p_q, first["gal_owner"], first["q_question"], graph, n_c, n_q, threshold=threshold
    )
    return rank, community
