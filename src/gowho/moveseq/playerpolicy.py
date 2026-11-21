"""Personal move models: one learned vector per player, added to every token.

``train.objective=playerpolicy`` (see :mod:`gowho.moveseq.training`) trains the
encoder and the next-move head to predict the *identified* player's next move,
with that player's row of a :class:`PlayerVectors` table added to every token
of the game. The table's last row is ``z_null``, the "anyone" vector: each game
uses it instead of its player's row with probability ``train.null_rate``, so
the same network also models the population.

A candidate never seen in training gets a vector by :func:`fit_vectors`: the
network stays frozen and only the vector moves, by gradient descent on the
likelihood of the candidate's own gallery moves. A question is then scored by
:func:`log_likelihood_ratio`: per move of the identified player,
``log p(m | z_c) - log p(m | z_null)``, averaged over all moves of the question.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .model import PAD, MoveSequenceModel


class PlayerVectors(nn.Module):
    """``(n_players + 1, dim)`` vectors, all zero at the start; the last row is ``z_null``."""

    def __init__(self, n_players: int, dim: int) -> None:
        super().__init__()
        self.table = nn.Embedding(n_players + 1, dim)
        nn.init.zeros_(self.table.weight)

    @property
    def null(self) -> int:
        return self.table.num_embeddings - 1

    def forward(self, index: torch.Tensor) -> torch.Tensor:
        return self.table(index)


def own_move_logits(
    model: MoveSequenceModel,
    head: nn.Module,
    moves: torch.Tensor,
    black: torch.Tensor,
    handicap: torch.Tensor,
    features: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Logits for every move the identified player made after the first ply.

    Returns ``(logits, played, game)``: ``(n, 361)`` float, the moves played and
    the row of ``moves`` each belongs to. The encoder is causal, so the output
    at ply ``t`` has seen plies ``0..t`` and predicts ply ``t + 1``.
    """
    hidden, _ = model.encode_tokens(moves, black, handicap, features, causal=True, bias=bias)
    length = moves.shape[1]
    t = torch.arange(1, length, device=moves.device)
    # Black plays the even plies.
    mine = (t[None] % 2) == (~black).long()[:, None]
    target = moves[:, 1:]
    ok = mine & (target != PAD)
    game = torch.arange(len(moves), device=moves.device)[:, None].expand_as(ok)
    return head(hidden[:, :-1][ok]).float(), target[ok].long(), game[ok]


@dataclass
class MoveStats:
    """Per game: summed log-probability, top-1 hits and number of own moves."""

    log_p: np.ndarray
    hits: np.ndarray
    moves: np.ndarray

    def mean_log_p(self) -> float:
        return float(self.log_p.sum() / max(self.moves.sum(), 1))

    def top1(self) -> float:
        return float(self.hits.sum() / max(self.moves.sum(), 1))


@torch.no_grad()
def own_move_stats(
    model: MoveSequenceModel,
    head: nn.Module,
    moves: np.ndarray,
    black: np.ndarray,
    handicap: np.ndarray,
    features: np.ndarray | None,
    vectors: torch.Tensor,
    *,
    batch_size: int = 256,
    amp: bool = True,
) -> MoveStats:
    """Score the identified player's moves of every game under its own vector.

    ``vectors`` is ``(n_games, dim)`` or ``(dim,)`` (the same vector for all).
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    use_amp = amp and device.type == "cuda"
    n = len(moves)
    log_p, hits, count = np.zeros(n), np.zeros(n), np.zeros(n)
    vectors = vectors.to(device)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        m = torch.as_tensor(np.asarray(moves[start:stop])).long().to(device)
        length = max(int((m != PAD).sum(1).max()), 2)
        m = m[:, :length]
        f = None
        if features is not None:
            f = torch.as_tensor(np.asarray(features[start:stop, :length])).to(device)
        z = vectors[start:stop] if vectors.dim() == 2 else vectors.expand(stop - start, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits, played, game = own_move_logits(
                model,
                head,
                m,
                torch.as_tensor(np.asarray(black[start:stop])).to(device),
                torch.as_tensor(np.asarray(handicap[start:stop])).to(device),
                f,
                z,
            )
        lp = logits.log_softmax(1).gather(1, played[:, None])[:, 0]
        hit = (logits.argmax(1) == played).double()
        rows = stop - start
        log_p[start:stop] = torch.zeros(rows, device=device).index_add_(0, game, lp).cpu().numpy()
        hits[start:stop] = (
            torch.zeros(rows, device=device, dtype=hit.dtype).index_add_(0, game, hit).cpu().numpy()
        )
        count[start:stop] = torch.bincount(game, minlength=rows).cpu().numpy()
    model.train(was_training)
    return MoveStats(log_p, hits, count)


def fit_vectors(
    model: MoveSequenceModel,
    head: nn.Module,
    moves: np.ndarray,
    black: np.ndarray,
    handicap: np.ndarray,
    features: np.ndarray | None,
    owner: np.ndarray,
    init: torch.Tensor,
    *,
    steps: int,
    learning_rate: float = 1e-2,
    l2: float = 1e-3,
    games_per_step: int | None = None,
    keep: tuple[int, ...] = (),
    batch_size: int = 256,
    amp: bool = True,
    seed: int = 0,
) -> dict[int, torch.Tensor]:
    """Fit one vector per owner on its games' own moves, the network frozen.

    Each owner's loss is the mean cross-entropy of its own moves (in the games
    of this step) plus ``l2 * ||z - init||^2``; owners are summed, so every
    vector follows its own objective. ``games_per_step`` draws that many games
    per owner every step (all of them when None). ``init`` is ``(n_owners, dim)``.

    Returns the vectors after every step in ``keep`` and after ``steps``, on the CPU.
    """
    device = next(model.parameters()).device
    use_amp = amp and device.type == "cuda"
    was_training = model.training
    model.eval()
    model.requires_grad_(False)
    head.requires_grad_(False)
    init = init.float().to(device)
    z = nn.Parameter(init.clone())
    optimizer = torch.optim.Adam([z], lr=learning_rate)
    owner = np.asarray(owner)
    n_owners = len(init)
    by_owner = [np.flatnonzero(owner == i) for i in range(n_owners)]
    if any(len(games) == 0 for games in by_owner):
        raise ValueError("every owner needs at least one game")
    rng = np.random.default_rng(seed)
    out: dict[int, torch.Tensor] = {}
    for step in range(1, steps + 1):
        if games_per_step is None:
            picked = np.arange(len(owner))
        else:
            picked = np.concatenate(
                [
                    rng.choice(games, min(games_per_step, len(games)), replace=False)
                    for games in by_owner
                ]
            )
        optimizer.zero_grad(set_to_none=True)
        # Own-move counts per owner first, so each chunk can add its share of the mean.
        per_owner = torch.zeros(n_owners, device=device)
        chunks = []
        for start in range(0, len(picked), batch_size):
            rows = picked[start : start + batch_size]
            m = torch.as_tensor(np.asarray(moves[rows])).long().to(device)
            length = max(int((m != PAD).sum(1).max()), 2)
            m = m[:, :length]
            b = torch.as_tensor(np.asarray(black[rows])).to(device)
            t = torch.arange(1, length, device=device)
            mine = ((t[None] % 2) == (~b).long()[:, None]) & (m[:, 1:] != PAD)
            o = torch.as_tensor(owner[rows]).to(device)
            per_owner.index_add_(0, o, mine.sum(1).float())
            chunks.append((rows, m, b, o, length))
        weight = 1.0 / per_owner.clamp_min(1)
        for rows, m, b, o, length in chunks:
            f = None
            if features is not None:
                f = torch.as_tensor(np.asarray(features[rows][:, :length])).to(device)
            h = torch.as_tensor(np.asarray(handicap[rows])).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, played, game = own_move_logits(model, head, m, b, h, f, z[o])
            ce = F.cross_entropy(logits, played, reduction="none")
            (ce * weight[o[game]]).sum().backward()
        (l2 * (z - init).pow(2).sum()).backward()
        optimizer.step()
        if step in keep or step == steps:
            out[step] = z.detach().cpu().clone()
    model.train(was_training)
    return out


def log_likelihood_ratio(
    model: MoveSequenceModel,
    head: nn.Module,
    moves: np.ndarray,
    black: np.ndarray,
    handicap: np.ndarray,
    features: np.ndarray | None,
    query_question: np.ndarray,
    shortlist: np.ndarray,
    vectors: torch.Tensor,
    null: torch.Tensor,
    *,
    batch_size: int = 256,
    amp: bool = True,
) -> np.ndarray:
    """``(n_questions, k)`` mean per-move log-likelihood ratio of each shortlisted candidate.

    ``shortlist[q]`` holds ``k`` candidate rows of ``vectors`` for question ``q``;
    the games of ``q`` are the rows of ``moves`` where ``query_question == q``.
    """
    query_question = np.asarray(query_question)
    n_questions, k = shortlist.shape
    kwargs = {"batch_size": batch_size, "amp": amp}
    base = own_move_stats(model, head, moves, black, handicap, features, null, **kwargs)
    count = np.bincount(query_question, weights=base.moves, minlength=n_questions)
    base_q = np.bincount(query_question, weights=base.log_p, minlength=n_questions)
    out = np.zeros((n_questions, k))
    for r in range(k):
        z = vectors[torch.as_tensor(shortlist[query_question, r]).long()]
        stats = own_move_stats(model, head, moves, black, handicap, features, z, **kwargs)
        per_q = np.bincount(query_question, weights=stats.log_p, minlength=n_questions)
        out[:, r] = (per_q - base_q) / np.maximum(count, 1)
    return out
