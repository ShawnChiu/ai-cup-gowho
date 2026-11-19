"""Cross-attention verifier: does a question come from this candidate?

Both sides are sets of per-move vectors from a frozen move-sequence encoder
(:meth:`gowho.moveseq.model.MoveSequenceModel.encode_tokens`, own moves only):
the question's 1--5 games on one side, the candidate's 10 gallery games on the
other. Every question move attends over all of the candidate's moves, so a
habit that shows up in two of the ten games is not averaged away as it is in a
prototype. The score is a scalar per (question, candidate) pair.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

MODEL_KEYS = ("in_dim", "dim", "layers", "heads", "ffn", "dropout", "typed")


class CrossBlock(nn.Module):
    """Question tokens attend over candidate tokens; the update sees ``a`` and ``q * a``."""

    def __init__(self, dim: int, heads: int, ffn: int, dropout: float) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} is not divisible by {heads} heads")
        self.heads = heads
        self.norm_q = nn.LayerNorm(dim)
        self.norm_g = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim)
        self.to_kv = nn.Linear(dim, 2 * dim)
        self.merge = nn.Linear(2 * dim, dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, dim)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, g: torch.Tensor, g_mask: torch.Tensor) -> torch.Tensor:
        n, lq, dim = q.shape
        lg = g.shape[1]
        h = self.heads
        x = self.norm_q(q)
        query = self.to_q(x).view(n, lq, h, -1).transpose(1, 2)
        key, value = self.to_kv(self.norm_g(g)).view(n, lg, 2, h, -1).unbind(2)
        attended = F.scaled_dot_product_attention(
            query, key.transpose(1, 2), value.transpose(1, 2), attn_mask=g_mask[:, None, None, :]
        )
        a = attended.transpose(1, 2).reshape(n, lq, dim)
        q = q + self.drop(self.merge(torch.cat([a, x * a], -1)))
        return q + self.drop(self.ff(self.norm_ff(q)))


class RerankModel(nn.Module):
    """Score (question, candidate) pairs from two sets of encoder tokens."""

    def __init__(
        self,
        in_dim: int = 256,
        *,
        dim: int = 128,
        layers: int = 2,
        heads: int = 4,
        ffn: int = 256,
        dropout: float = 0.1,
        typed: bool = False,
    ) -> None:
        super().__init__()
        self.kwargs = {
            "in_dim": in_dim,
            "dim": dim,
            "layers": layers,
            "heads": heads,
            "ffn": ffn,
            "dropout": dropout,
            "typed": typed,
        }
        self.in_q = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))
        self.in_g = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))
        self.blocks = nn.ModuleList(CrossBlock(dim, heads, ffn, dropout) for _ in range(layers))
        self.out = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1)
        )
        # Typed tokens carry a last 0/1 column (own / opponent move), see own_move_tokens.
        self.side = nn.Embedding(2, dim) if typed else None

    def project(self, q: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encoder tokens -> model width; done once per side before pairing."""
        if self.side is None:
            return self.in_q(q), self.in_g(g)
        q_side, g_side = q[..., -1].round().long(), g[..., -1].round().long()
        return (
            self.in_q(q[..., :-1]) + self.side(q_side),
            self.in_g(g[..., :-1]) + self.side(g_side),
        )

    def score(
        self,
        q: torch.Tensor,
        q_mask: torch.Tensor,
        g: torch.Tensor,
        g_mask: torch.Tensor,
    ) -> torch.Tensor:
        """``(n,)`` float32 scores of aligned pairs of projected token sets.

        ``q``: ``(n, Lq, dim)``, ``g``: ``(n, Lg, dim)``; masks are True for real tokens.
        Every row of ``g_mask`` must have at least one True.
        """
        for block in self.blocks:
            q = block(q, g, g_mask)
        weight = q_mask.to(q.dtype)[..., None]
        pooled = (q * weight).sum(1) / weight.sum(1).clamp_min(1)
        return self.out(pooled).squeeze(-1).float()

    def forward(self, q, q_mask, g, g_mask) -> torch.Tensor:
        """Aligned pairs of raw encoder tokens."""
        q, g = self.project(q, g)
        return self.score(q, q_mask, g, g_mask)

    def grid(self, q, q_mask, g, g_mask) -> torch.Tensor:
        """``(n_questions, n_candidates)`` scores of every question against every candidate."""
        q, g = self.project(q, g)
        nq, ng = len(q), len(g)
        rows = torch.arange(nq, device=q.device).repeat_interleave(ng)
        cols = torch.arange(ng, device=q.device).repeat(nq)
        return self.score(q[rows], q_mask[rows], g[cols], g_mask[cols]).view(nq, ng)


def _draw(s: torch.Tensor, limit: int, generator: torch.Generator | None) -> torch.Tensor:
    if len(s) <= limit:
        return s
    return s[torch.randperm(len(s), generator=generator)[:limit].to(s.device)]


def pad_tokens(
    sets: list[torch.Tensor],
    limit: int | None = None,
    generator: torch.Generator | None = None,
    *,
    typed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack variable-length ``(L_i, d)`` token sets into ``(n, L, d)`` plus a mask.

    With ``limit`` a longer set keeps a random ``limit`` of its tokens (training
    only: ``generator`` makes the draw reproducible). With ``typed`` the last
    column marks own (0) and opponent (1) tokens and each side gets its own
    ``limit``, so adding opponent moves never crowds out own ones. An empty set
    gets one zero token that is masked out.
    """
    if limit is not None and typed:
        sets = [
            torch.cat([_draw(s[s[:, -1] == side], limit, generator) for side in (0, 1)])
            for s in sets
        ]
    elif limit is not None:
        sets = [
            s[torch.randperm(len(s), generator=generator)[:limit].to(s.device)]
            if len(s) > limit
            else s
            for s in sets
        ]
    length = max(max(len(s) for s in sets), 1)
    ref = sets[0]
    out = ref.new_zeros(len(sets), length, ref.shape[-1])
    mask = torch.zeros(len(sets), length, dtype=torch.bool, device=ref.device)
    for i, s in enumerate(sets):
        out[i, : len(s)] = s
        mask[i, : len(s)] = True
    return out, mask
