"""A causal move predictor whose output is nudged by a candidate's style vector.

The backbone is a :class:`~gowho.moveseq.model.MoveSequenceModel` run with a
causal mask, so the output at move ``t`` sees moves ``0..t`` only and predicts
move ``t + 1``. The style vector ``z`` (a candidate's mean gallery embedding
from a frozen encoder) enters only the output head::

    logit_z[a] = base(h)[a] + style((A h) * (B z))[a]

so the backbone runs once per game and every candidate costs one small head.
A learned ``null`` vector stands in for "no candidate" and gives the baseline
that a candidate's likelihood is compared against.
"""

from __future__ import annotations

import torch
from torch import nn

from ..moveseq.features import MAX_MOVES
from ..moveseq.model import MoveSequenceModel

MODEL_KEYS = (
    "dim",
    "layers",
    "heads",
    "ffn",
    "dropout",
    "approx_patch",
    "patch_radius",
    "rank",
)
N_POINTS = 361


class StyleLikModel(nn.Module):
    def __init__(
        self,
        z_dim: int,
        *,
        dim: int = 256,
        layers: int = 6,
        heads: int = 8,
        ffn: int = 1024,
        dropout: float = 0.1,
        approx_patch: bool = True,
        patch_radius: int = 3,
        exact_features: int = 1,
        rank: int = 64,
        max_moves: int = MAX_MOVES,
    ) -> None:
        super().__init__()
        self.kwargs = {
            "z_dim": z_dim,
            "dim": dim,
            "layers": layers,
            "heads": heads,
            "ffn": ffn,
            "dropout": dropout,
            "approx_patch": approx_patch,
            "patch_radius": patch_radius,
            "exact_features": exact_features,
            "rank": rank,
            "max_moves": max_moves,
        }
        self.max_moves = max_moves
        self.exact_features = exact_features
        self.backbone = MoveSequenceModel(
            1,
            dim=dim,
            layers=layers,
            heads=heads,
            ffn=ffn,
            dropout=dropout,
            approx_patch=approx_patch,
            patch_radius=patch_radius,
            exact_features=exact_features,
            max_moves=max_moves,
        )
        self.backbone.identity_head = None
        self.norm = nn.LayerNorm(dim)
        self.base = nn.Linear(dim, N_POINTS)
        self.h_proj = nn.Linear(dim, rank, bias=False)
        self.z_proj = nn.Linear(z_dim, rank)
        self.style = nn.Linear(rank, N_POINTS, bias=False)
        self.null_z = nn.Parameter(torch.zeros(z_dim))

    def positions(
        self,
        moves: torch.Tensor,
        black: torch.Tensor,
        handicap: torch.Tensor,
        features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """States before each of the identified player's moves (except the first ply).

        Returns ``(h, target, game)``: ``(n, dim)`` hidden states, the ``(n,)``
        move played next and the ``(n,)`` row of ``moves`` it belongs to.
        """
        hidden, own = self.backbone.encode_tokens(moves, black, handicap, features, causal=True)
        pick = own[:, 1:]
        game = torch.arange(len(moves), device=moves.device)[:, None].expand_as(pick)
        return self.norm(hidden[:, :-1][pick]), moves[:, 1:][pick].long(), game[pick]

    def logits(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """``(n, k, 361)`` move logits under each of ``k`` style vectors.

        ``z`` is ``(k, z_dim)`` shared by all positions or ``(n, k, z_dim)``.
        """
        hz = self.h_proj(h)
        zz = self.z_proj(z.to(hz.dtype))
        mixed = hz[:, None, :] * (zz[None] if zz.dim() == 2 else zz)
        return self.base(h).float()[:, None, :] + self.style(mixed).float()

    def log_probs(self, h: torch.Tensor, target: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """``(n, k)`` log-probability of ``target`` under each of ``k`` style vectors."""
        logits = self.logits(h, z)
        picked = logits.gather(2, target[:, None, None].expand(-1, logits.shape[1], 1))[..., 0]
        return picked - torch.logsumexp(logits, dim=2)
