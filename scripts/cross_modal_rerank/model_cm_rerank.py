"""Cross-Modal Disentangled Dual-Stream Bidirectional Reranker (Plan B-CM, Flash-SDPA).

Upgrades Plan B (`scripts/dual_rerank/model_dual_rerank.py`) on two orthogonal axes:
1. Cross-Modal Multi-Backbone Style Stream (1280d -> 320d with per-modality LayerNorm):
   - B63c (256d Transformer) + B80 (256d Surprise-Pooled Transformer)
   - Plan C v1 (512d 8L-320d Full-Board Exact-Feature MFA-Conformer per-move tokens)
   - Causal post-move situational token h_sit[t] (256d)
   - Non-linear 4D causal trajectory dynamics MLP: [surp, pre_ent, sente_drop, opp_surp]
2. Causal Policy Entropy & Sente-Forcing Structural Routing (zero 4D float bias -> 100% Flash/Efficient SDPA):
   - STRUCT_DIMS = 12 fused directly into Q/K dot products (dim=320, heads=8, head_dim=40):
       * 1 same-color + 1 same-handicap + 6 multi-scale cos/sin ply proximity
       * 2 cos/sin of pre_ent * pi ("wide-open strategic choice vs wide-open strategic choice")
       * 2 cos/sin of sente_drop * pi ("sente forcing move vs sente forcing move")
   - Route content input combines causal pre_sit (256d) + ply/pt/color/hd metadata +
     non-linear causal entropy context [pre_ent, post_ent, sente_drop].
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class ModalityStyleProj(nn.Module):
    """Per-modality LayerNorm across (256, 256, 512, 256) slices followed by Linear(1280, dim)."""

    def __init__(self, slice_dims: tuple[int, ...] = (256, 256, 512, 256), out_dim: int = 320) -> None:
        super().__init__()
        self.slice_dims = slice_dims
        self.norms = nn.ModuleList(nn.LayerNorm(d) for d in slice_dims)
        self.proj = nn.Linear(sum(slice_dims), out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = x.split(self.slice_dims, dim=-1)
        normed = [ln(p) for ln, p in zip(self.norms, parts)]
        return self.proj(torch.cat(normed, dim=-1))


class CrossModalDisentangledBlock(nn.Module):
    """Cross-attention with 12D structural+entropy+sente routing channels fused into Q/K (Flash/Efficient SDPA)."""

    STRUCT_DIMS = 12  # 1 color + 1 hd + 6 ply cos/sin + 2 pre_ent cos/sin + 2 sente_drop cos/sin

    def __init__(self, dim: int = 320, heads: int = 8, ffn: int = 640, dropout: float = 0.1) -> None:
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        assert self.head_dim > self.STRUCT_DIMS
        self.content_dim = self.head_dim - self.STRUCT_DIMS
        self.scale = math.sqrt(self.head_dim)

        self.norm_qr = nn.LayerNorm(dim)
        self.norm_kr = nn.LayerNorm(dim)
        self.norm_qs = nn.LayerNorm(dim)
        self.norm_vs = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, heads * self.content_dim)
        self.to_k = nn.Linear(dim, heads * self.content_dim)
        self.to_v = nn.Linear(dim, dim)

        # Per-head learned weights for 12D structural + causal entropy/sente routing
        self.w_color = nn.Parameter(torch.full((heads, 1), 0.35))
        self.w_hd = nn.Parameter(torch.full((heads, 1), 0.10))
        self.w_ply = nn.Parameter(torch.full((heads, 3), 0.30))
        self.w_ent = nn.Parameter(torch.full((heads, 1), 0.25))
        self.w_sente = nn.Parameter(torch.full((heads, 1), 0.25))

        self.merge = nn.Linear(3 * dim, dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn, dim),
        )
        self.drop = nn.Dropout(dropout)

    def _struct_qk(
        self,
        col: torch.Tensor,
        hd: torch.Tensor,
        ply: torch.Tensor,
        pre_ent: torch.Tensor,
        sente_drop: torch.Tensor,
        dtype: torch.dtype,
        is_q: bool,
    ) -> torch.Tensor:
        # col, hd, ply, pre_ent, sente_drop: (N, L) -> returns (N, H, L, 12)
        n, l = col.shape
        c = (2.0 * col.float() - 1.0).unsqueeze(1).unsqueeze(-1)
        h = (2.0 * hd.float() - 1.0).unsqueeze(1).unsqueeze(-1)

        u = (ply.float() / 320.0).unsqueeze(1).unsqueeze(-1)
        freqs = torch.tensor(
            [0.5 * math.pi, math.pi, 2.0 * math.pi], device=col.device, dtype=torch.float32
        ).view(1, 1, 1, 3)
        ang_p = u * freqs
        cs_p, sn_p = torch.cos(ang_p), torch.sin(ang_p)

        # pre_ent in [0, 1] -> angle in [0, pi] (monotone cos similarity over [0, 1])
        ang_e = (pre_ent.float().clamp(0.0, 1.0) * math.pi).unsqueeze(1).unsqueeze(-1)
        cs_e, sn_e = torch.cos(ang_e), torch.sin(ang_e)

        # sente_drop clamped to [-0.5, 0.5] * pi -> angle in [-pi/2, pi/2] (exact sente_drop*pi with zero wrap-around)
        ang_s = (sente_drop.float().clamp(-0.5, 0.5) * math.pi).unsqueeze(1).unsqueeze(-1)
        cs_s, sn_s = torch.cos(ang_s), torch.sin(ang_s)

        if is_q:
            wc = (self.w_color * self.scale).view(1, self.heads, 1, 1)
            wh = (self.w_hd * self.scale).view(1, self.heads, 1, 1)
            wp = (self.w_ply * self.scale).view(1, self.heads, 1, 3)
            we = (self.w_ent * self.scale).view(1, self.heads, 1, 1)
            ws = (self.w_sente * self.scale).view(1, self.heads, 1, 1)
            out = torch.cat(
                [c * wc, h * wh, cs_p * wp, sn_p * wp, cs_e * we, sn_e * we, cs_s * ws, sn_s * ws],
                dim=-1,
            )
        else:
            out = torch.cat([c, h, cs_p, sn_p, cs_e, sn_e, cs_s, sn_s], dim=-1).expand(n, self.heads, l, 12)
        return out.to(dtype)

    def forward(
        self,
        q_style: torch.Tensor,
        q_route: torch.Tensor,
        q_col: torch.Tensor,
        q_hd: torch.Tensor,
        q_ply: torch.Tensor,
        q_ent: torch.Tensor,
        q_sente: torch.Tensor,
        g_style: torch.Tensor,
        g_route: torch.Tensor,
        g_col: torch.Tensor,
        g_hd: torch.Tensor,
        g_ply: torch.Tensor,
        g_ent: torch.Tensor,
        g_sente: torch.Tensor,
        g_mask: torch.Tensor,
    ) -> torch.Tensor:
        n, lq, d = q_style.shape
        lg = g_style.shape[1]
        h = self.heads

        qc = self.to_q(self.norm_qr(q_route)).view(n, lq, h, self.content_dim).transpose(1, 2)
        kc = self.to_k(self.norm_kr(g_route)).view(n, lg, h, self.content_dim).transpose(1, 2)
        vs = self.to_v(self.norm_vs(g_style)).view(n, lg, h, self.head_dim).transpose(1, 2)

        q_st_ch = self._struct_qk(q_col, q_hd, q_ply, q_ent, q_sente, qc.dtype, is_q=True)
        k_st_ch = self._struct_qk(g_col, g_hd, g_ply, g_ent, g_sente, kc.dtype, is_q=False)
        qr = torch.cat([qc, q_st_ch], dim=-1)
        kr = torch.cat([kc, k_st_ch], dim=-1)

        att = F.scaled_dot_product_attention(qr, kr, vs, attn_mask=g_mask[:, None, None, :])
        a = att.transpose(1, 2).reshape(n, lq, d)
        qs = self.norm_qs(q_style)
        upd = self.merge(torch.cat([a, qs * a, (qs - a).abs()], dim=-1))
        q_style = q_style + self.drop(upd)
        q_style = q_style + self.drop(self.ff(self.norm_ff(q_style)))
        return q_style


class TokenStatsPool(nn.Module):
    """Attentive Mean + Attentive Std + Masked Max pooling over variable-length tokens."""

    def __init__(self, dim: int, bottleneck: int = 80) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.Tanh(),
            nn.Linear(bottleneck, dim),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        s = self.attn(x).float().masked_fill(~mask.unsqueeze(-1), -1e9)
        w = torch.softmax(s, dim=1)
        has = mask.any(dim=1, keepdim=True).unsqueeze(-1)
        w = torch.where(has, w, torch.zeros_like(w))
        mean = (w * xf).sum(dim=1)
        var = (w * (xf - mean.unsqueeze(1)).pow(2)).sum(dim=1)
        std = torch.sqrt(var.clamp_min(1e-5))
        mx = xf.masked_fill(~mask.unsqueeze(-1), -1e4).amax(dim=1)
        mx = torch.where(has.squeeze(1), mx, torch.zeros_like(mx))
        return torch.cat([mean, std, mx], dim=-1).to(x.dtype)


class CrossModalDualReranker(nn.Module):
    """Cross-Modal Dual-Stream Bidirectional Reranker (Plan B-CM)."""

    def __init__(
        self,
        sit_dim: int = 256,
        style_slices: tuple[int, ...] = (256, 256, 512, 256),
        *,
        dim: int = 320,
        layers: int = 2,
        heads: int = 8,
        ffn: int = 640,
        dropout: float = 0.1,
        max_moves: int = 320,
    ) -> None:
        super().__init__()
        self.kwargs = {
            "sit_dim": sit_dim,
            "style_slices": list(style_slices),
            "dim": dim,
            "layers": layers,
            "heads": heads,
            "ffn": ffn,
            "dropout": dropout,
            "max_moves": max_moves,
        }
        self.ply_emb = nn.Embedding(max_moves, dim)
        self.pt_emb = nn.Embedding(362, dim)
        self.meta_emb = nn.Embedding(4, dim)

        # Route entropy MLP: [pre_ent, post_ent, sente_drop] -> dim
        self.route_ent_mlp = nn.Sequential(
            nn.Linear(3, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim),
        )
        # Style dynamics MLP: [surp, pre_ent, sente_drop, opp_surp] -> dim
        self.style_ent_mlp = nn.Sequential(
            nn.Linear(4, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim),
        )

        self.in_route = nn.Sequential(nn.LayerNorm(sit_dim), nn.Linear(sit_dim, dim))
        self.in_style_q = ModalityStyleProj(tuple(style_slices), dim)
        self.in_style_g = ModalityStyleProj(tuple(style_slices), dim)

        self.qg_blocks = nn.ModuleList(
            CrossModalDisentangledBlock(dim, heads, ffn, dropout) for _ in range(layers)
        )
        self.gq_blocks = nn.ModuleList(
            CrossModalDisentangledBlock(dim, heads, ffn, dropout) for _ in range(layers)
        )
        self.pool_qg = TokenStatsPool(dim)
        self.pool_gq = TokenStatsPool(dim)

        pdim = 3 * dim
        self.head = nn.Sequential(
            nn.LayerNorm(4 * pdim),
            nn.Linear(4 * pdim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def encode_side(
        self,
        sit: torch.Tensor,
        style: torch.Tensor,
        ply: torch.Tensor,
        pt: torch.Tensor,
        color: torch.Tensor,
        hd: torch.Tensor,
        ent4: torch.Tensor,
        is_query: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # ent4: (N, L, 4) = [surp, pre_ent, sente_drop, opp_surp]
        dt = style.dtype
        meta = self.ply_emb(ply.clamp(max=self.kwargs["max_moves"] - 1)) + self.pt_emb(pt)
        meta = meta + self.meta_emb(color.long() * 2 + hd.long())

        e4 = ent4.to(dt)
        pre_ent = e4[..., 1]
        sente_drop = e4[..., 2]
        post_ent = (pre_ent - sente_drop).clamp(0.0, 1.0)
        e_route = torch.stack([pre_ent, post_ent, sente_drop], dim=-1)

        route = self.in_route(sit) + meta + self.route_ent_mlp(e_route)
        proj = self.in_style_q if is_query else self.in_style_g
        st = proj(style) + self.style_ent_mlp(e4) + 0.25 * meta
        return st, route

    def score_pairs(
        self,
        q_st: torch.Tensor,
        q_rt: torch.Tensor,
        q_mask: torch.Tensor,
        q_col: torch.Tensor,
        q_hd: torch.Tensor,
        q_ply: torch.Tensor,
        q_ent: torch.Tensor,
        q_sente: torch.Tensor,
        g_st: torch.Tensor,
        g_rt: torch.Tensor,
        g_mask: torch.Tensor,
        g_col: torch.Tensor,
        g_hd: torch.Tensor,
        g_ply: torch.Tensor,
        g_ent: torch.Tensor,
        g_sente: torch.Tensor,
    ) -> torch.Tensor:
        hq = q_st
        for blk in self.qg_blocks:
            hq = blk(
                hq, q_rt, q_col, q_hd, q_ply, q_ent, q_sente,
                g_st, g_rt, g_col, g_hd, g_ply, g_ent, g_sente, g_mask,
            )
        z_qg = self.pool_qg(hq, q_mask)

        hg = g_st
        for blk in self.gq_blocks:
            hg = blk(
                hg, g_rt, g_col, g_hd, g_ply, g_ent, g_sente,
                q_st, q_rt, q_col, q_hd, q_ply, q_ent, q_sente, q_mask,
            )
        z_gq = self.pool_gq(hg, g_mask)

        feat = torch.cat([z_qg, z_gq, z_qg * z_gq, (z_qg - z_gq).abs()], dim=-1)
        return self.head(feat).squeeze(-1).float()
