"""Score the top of an existing score matrix by style-conditioned move likelihood."""

from __future__ import annotations

import numpy as np
import torch

from ..moveseq.evaluation import EvalGames
from ..moveseq.inference import embed_games
from ..moveseq.model import PAD, MoveSequenceModel
from ..rerank.scoring import top_k_candidates
from .model import StyleLikModel


def candidate_styles(encoder: MoveSequenceModel, games: EvalGames, **embed) -> np.ndarray:
    """``(n_candidates, dim)``: mean normalised encoder embedding of each gallery."""
    g = games.gallery
    emb = embed_games(encoder, g.moves, g.black, g.handicap, g.features, **embed)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    n = len(games.candidate_ids)
    out = np.zeros((n, emb.shape[1]), np.float32)
    np.add.at(out, games.gallery_owner, emb)
    return out / np.bincount(games.gallery_owner, minlength=n)[:, None]


@torch.no_grad()
def stylelik_scores(
    encoder: MoveSequenceModel,
    model: StyleLikModel,
    games: EvalGames,
    base: np.ndarray,
    *,
    top_k: int = 20,
    batch_size: int = 64,
    amp: bool = True,
) -> np.ndarray:
    """Mean per-move ``log p(move | z_c) - log p(move | null)`` over each question's own moves.

    Only each question's ``top_k`` columns of ``base`` are scored; NaN elsewhere.
    ``base`` must be laid out like ``games`` (questions x sorted candidate ids).
    """
    n_q, n_c = len(games.question_ids), len(games.candidate_ids)
    if base.shape != (n_q, n_c):
        raise ValueError(f"base scores {base.shape} do not match the set ({n_q}, {n_c})")
    device = next(model.parameters()).device
    use_amp = amp and device.type == "cuda"
    model.eval()
    styles = torch.as_tensor(candidate_styles(encoder, games, amp=amp)).to(device)
    columns = top_k_candidates(base, top_k)
    k = columns.shape[1]
    cols = torch.as_tensor(columns).to(device)
    sums = torch.zeros(n_q, k, dtype=torch.float64, device=device)
    counts = torch.zeros(n_q, dtype=torch.float64, device=device)
    q = games.queries
    owner = torch.as_tensor(games.query_question).to(device)
    for start in range(0, len(q.moves), batch_size):
        stop = start + batch_size
        m = torch.as_tensor(np.asarray(q.moves[start:stop])).long().to(device)
        length = max(int((m != PAD).sum(1).max()), 2)
        m = m[:, :length]
        f = None
        if q.features is not None:
            f = torch.as_tensor(np.asarray(q.features[start:stop, :length])).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h, target, game = model.positions(
                m,
                torch.as_tensor(q.black[start:stop]).to(device),
                torch.as_tensor(q.handicap[start:stop]).to(device),
                f,
            )
            question = owner[start + game]
            z = styles[cols[question]]  # (n, k, dim)
            null = model.null_z.to(z.dtype)[None, None].expand(len(z), 1, z.shape[2])
            lp = model.log_probs(h, target, torch.cat([z, null], 1))
        diff = (lp[:, :k] - lp[:, k:]).double()
        sums.index_add_(0, question, diff)
        counts.index_add_(0, question, torch.ones_like(question, dtype=torch.float64))
    out = np.full((n_q, n_c), np.nan, dtype=np.float32)
    means = (sums / counts.clamp_min(1)[:, None]).cpu().numpy()
    np.put_along_axis(out, columns, means.astype(np.float32), axis=1)
    return out
