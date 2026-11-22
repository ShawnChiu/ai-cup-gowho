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
