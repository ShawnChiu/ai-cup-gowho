"""Rerank the top of an existing score matrix on a mock or official set."""

from __future__ import annotations

import numpy as np
import torch

from ..moveseq.evaluation import EvalGames
from ..moveseq.model import MoveSequenceModel
from .model import RerankModel, pad_tokens
from .tokens import own_move_tokens


def _sets(tokens: list[torch.Tensor], owner: np.ndarray, n: int) -> list[torch.Tensor]:
    """Concatenate game tokens per owner (candidate or question)."""
    order = np.argsort(owner, kind="stable")
    bounds = np.searchsorted(owner[order], np.arange(n + 1))
    return [torch.cat([tokens[i] for i in order[bounds[j] : bounds[j + 1]]]) for j in range(n)]


def top_k_candidates(base: np.ndarray, top_k: int) -> np.ndarray:
    """``(n_questions, top_k)`` column indices of each row's highest scores, best first."""
    top_k = min(top_k, base.shape[1])
    part = np.argpartition(-base, top_k - 1, axis=1)[:, :top_k]
    order = np.argsort(-np.take_along_axis(base, part, 1), axis=1, kind="stable")
    return np.take_along_axis(part, order, 1)


@torch.no_grad()
def rerank_scores(
    encoder: MoveSequenceModel,
    reranker: RerankModel,
    games: EvalGames,
    base: np.ndarray,
    *,
    top_k: int = 20,
    batch_size: int = 128,
    amp: bool = True,
    query_tokens: int | None = None,
    gallery_tokens: int | None = None,
    token_draws: int = 1,
    token_seed: int = 0,
) -> np.ndarray:
    """Reranker scores for each question's ``top_k`` columns of ``base``; NaN elsewhere.

    ``base`` must be laid out like ``games`` (questions x sorted candidate ids).
    With ``query_tokens`` / ``gallery_tokens`` each set keeps a random subset of
    that many tokens, as in training, and the score is the mean of
    ``token_draws`` such draws (seeded by ``token_seed``). Both ``None`` (the
    default) uses every token, and the draw settings are ignored.
    """
    n_q, n_c = len(games.question_ids), len(games.candidate_ids)
    if base.shape != (n_q, n_c):
        raise ValueError(f"base scores {base.shape} do not match the set ({n_q}, {n_c})")
    device = next(reranker.parameters()).device
    reranker.eval()

    def tokens(batch):
        return own_move_tokens(
            encoder,
            batch.moves,
            batch.black,
            batch.handicap,
            batch.features,
            batch_size=batch_size,
            amp=amp,
            to_cpu=True,
        )

    gallery = _sets(tokens(games.gallery), games.gallery_owner, n_c)
    queries = _sets(tokens(games.queries), games.query_question, n_q)
    columns = top_k_candidates(base, top_k)
    out = np.full((n_q, n_c), np.nan, dtype=np.float32)
    use_amp = amp and device.type == "cuda"
    subsample = query_tokens is not None or gallery_tokens is not None
    if subsample and token_draws < 1:
        raise ValueError(f"token_draws must be >= 1, got {token_draws}")
    generator = torch.Generator().manual_seed(token_seed) if subsample else None
    draws = token_draws if subsample else 1
    for i in range(n_q):
        q_set = [queries[i].to(device)]
        g_sets = [gallery[c].to(device) for c in columns[i]]
        total = None
        for _ in range(draws):
            q, q_mask = pad_tokens(q_set, query_tokens, generator)
            g, g_mask = pad_tokens(g_sets, gallery_tokens, generator)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                grid = reranker.grid(q.float(), q_mask, g.float(), g_mask)[0].float().cpu().numpy()
            total = grid if total is None else total + grid
        out[i, columns[i]] = total / draws if draws > 1 else total
    return out


def combine_rerank(base: np.ndarray, rerank: np.ndarray, weight: float, scale: float) -> np.ndarray:
    """``base + weight * rerank / scale`` on reranked cells.

    Cells outside a question's top-k get that question's lowest reranked
    score, so reranking moves candidates within the top-k but never lifts an
    unreranked one past them. ``scale`` standardises the reranker (e.g. its
    standard deviation over all reranked cells on the selection set).
    """
    filled = np.where(np.isnan(rerank), np.nanmin(rerank, axis=1, keepdims=True), rerank)
    return base + weight * filled / scale
