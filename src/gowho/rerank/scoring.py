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
) -> np.ndarray:
    """Reranker scores for each question's ``top_k`` columns of ``base``; NaN elsewhere.

    ``base`` must be laid out like ``games`` (questions x sorted candidate ids).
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
            opponent=bool(reranker.kwargs["typed"]),
        )

    gallery = _sets(tokens(games.gallery), games.gallery_owner, n_c)
    queries = _sets(tokens(games.queries), games.query_question, n_q)
    columns = top_k_candidates(base, top_k)
    out = np.full((n_q, n_c), np.nan, dtype=np.float32)
    use_amp = amp and device.type == "cuda"
    for i in range(n_q):
        q, q_mask = pad_tokens([queries[i].to(device)])
        g, g_mask = pad_tokens([gallery[c].to(device) for c in columns[i]])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out[i, columns[i]] = (
                reranker.grid(q.float(), q_mask, g.float(), g_mask)[0].cpu().numpy()
            )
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
