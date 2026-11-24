"""Exact PyTorch port of frozen Plan C v1 (8L-320d Full-Board MFA-Conformer + ASP).

Loads `runs/c1_mfaconformer/out_v1/arcface/arcface_final.pkl` (plain NumPy dict)
with exact Flax numerical conventions:
  - LayerNorm in float32 with epsilon=1e-6, cast back to compute dtype (bfloat16)
  - jax.nn.gelu default approximate='tanh'
  - Exact static board tables (5x5 coarse grid + 36 corner points + stone count) in bfloat16
  - Exact v1 int64 move-feature bit unpacking (50 window bits + cap, lib, size, atari)
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MAX_MOVES = 320
PAD = 361


def _build_pt_global_map_bf16() -> torch.Tensor:
    grid = 5
    mat = np.zeros((361, grid * grid), dtype=np.float32)
    edges = [0, 4, 8, 11, 15, 19]
    bin_of = np.zeros(19, dtype=np.int64)
    for b in range(grid):
        bin_of[edges[b] : edges[b + 1]] = b
    counts = np.zeros(grid * grid, dtype=np.float32)
    for r in range(19):
        for c in range(19):
            g = bin_of[r] * grid + bin_of[c]
            mat[r * 19 + c, g] = 1.0
            counts[g] += 1.0
    mat /= np.maximum(counts[None, :], 1.0)
    # Match jax_mfa.py: COARSE_MAT quantized to bf16 first, then placed into _pt_map_np -> bf16
    coarse_bf16 = torch.tensor(mat, dtype=torch.bfloat16).float().numpy()

    pts = []
    for r0 in (2, 14):
        for c0 in (2, 14):
            for dr in range(3):
                for dc in range(3):
                    pts.append((r0 + dr) * 19 + (c0 + dc))
    corner_idx = np.array(pts, dtype=np.int32)

    pt_map_np = np.zeros((362, 62), dtype=np.float32)
    pt_map_np[:361, :25] = coarse_bf16
    pt_map_np[corner_idx, 25 + np.arange(36)] = 1.0
    pt_map_np[:361, 61] = 1.0 / 180.0
    return torch.tensor(pt_map_np, dtype=torch.bfloat16)


def flax_ln(x: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return F.layer_norm(x.float(), (scale.shape[0],), scale, bias, 1e-6).to(out_dtype)


class CausalConvModulePT(nn.Module):
    def __init__(self, dim: int = 320, kernel_size: int = 9) -> None:
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.ln0_scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.ln0_bias = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
        self.fc0 = nn.Linear(dim, 2 * dim)
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim)
        self.ln1_scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.ln1_bias = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
        self.fc1 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        h = flax_ln(x, self.ln0_scale, self.ln0_bias, dt)
        h = F.linear(h, self.fc0.weight.to(dt), self.fc0.bias.to(dt))
        h1, h2 = h.chunk(2, dim=-1)
        h = h1 * torch.sigmoid(h2)
        h = h * valid.to(dt).unsqueeze(-1)
        # Causal left pad: (kernel_size - 1, 0) along sequence axis
        ht = F.pad(h.transpose(1, 2), (self.kernel_size - 1, 0))
        ht = F.conv1d(ht, self.conv.weight.to(dt), self.conv.bias.to(dt), groups=self.dim)
        h = ht.transpose(1, 2)
        h = flax_ln(h, self.ln1_scale, self.ln1_bias, dt)
        h = F.silu(h)
        h = F.linear(h, self.fc1.weight.to(dt), self.fc1.bias.to(dt))
        return h


class ConformerBlockPT(nn.Module):
    def __init__(self, dim: int = 320, heads: int = 8, ffn: int = 1280, kernel_size: int = 9) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads

        self.ln0_scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.ln0_bias = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)

        self.conv_mod = CausalConvModulePT(dim, kernel_size)

        self.ln1_scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.ln1_bias = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
        self.ff1 = nn.Linear(dim, ffn)
        self.ff2 = nn.Linear(ffn, dim)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, attn_mask: torch.Tensor | None, causal: bool, dt: torch.dtype) -> torch.Tensor:
        b, l, d = x.shape
        h = flax_ln(x, self.ln0_scale, self.ln0_bias, dt)
        qkv = F.linear(h, self.qkv.weight.to(dt), self.qkv.bias.to(dt)).view(b, l, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, L, hd)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        if causal:
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        att = att.transpose(1, 2).reshape(b, l, d)
        att = F.linear(att, self.out_proj.weight.to(dt), self.out_proj.bias.to(dt))
        x = x + att

        x = x + self.conv_mod(x, valid, dt)

        h2 = flax_ln(x, self.ln1_scale, self.ln1_bias, dt)
        ff = F.linear(h2, self.ff1.weight.to(dt), self.ff1.bias.to(dt))
        ff = F.gelu(ff, approximate="tanh")
        ff = F.linear(ff, self.ff2.weight.to(dt), self.ff2.bias.to(dt))
        return x + ff


class MFAConformerPyTorch(nn.Module):
    """Frozen Plan C v1 MFA-Conformer in PyTorch (extracts 512d per-move mfa tokens + 320d ASP game emb)."""

    def __init__(
        self,
        dim: int = 320,
        layers: int = 8,
        heads: int = 8,
        ffn: int = 1280,
        conv_kernel: int = 9,
        mfa_dim: int = 512,
        emb_dim: int = 320,
        max_moves: int = MAX_MOVES,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.layers = layers
        self.heads = heads
        self.mfa_dim = mfa_dim
        self.emb_dim = emb_dim
        self.max_moves = max_moves

        self.register_buffer("pt_global_map", _build_pt_global_map_bf16(), persistent=False)
        self.register_buffer("tril_mask", torch.tril(torch.ones((max_moves, max_moves), dtype=torch.bfloat16), diagonal=-1), persistent=False)
        self.register_buffer("exact_bits_50", torch.arange(50, dtype=torch.int64), persistent=False)

        self.embed_pt = nn.Embedding(2 * 362, dim)
        self.embed_ply = nn.Embedding(max_moves, dim)
        self.rel1 = nn.Embedding(37 * 37 + 1, dim)
        self.rel2 = nn.Embedding(37 * 37 + 1, dim)
        self.rel3 = nn.Embedding(37 * 37 + 1, dim)
        self.rel4 = nn.Embedding(37 * 37 + 1, dim)
        self.tenuki_dist = nn.Embedding(20, dim)
        self.fight_dist = nn.Embedding(20, dim)
        self.game_emb = nn.Embedding(4, dim)
        self.line_emb = nn.Embedding(11, dim)

        self.global_fc1 = nn.Linear(124, dim)
        self.global_fc2 = nn.Linear(dim, dim)
        self.exact_fc1 = nn.Linear(50, dim)
        self.exact_fc2 = nn.Linear(dim, dim)
        self.e_cap = nn.Embedding(8, dim)
        self.e_lib = nn.Embedding(16, dim)
        self.e_size = nn.Embedding(8, dim)
        self.e_atari = nn.Embedding(4, dim)

        self.in_ln_scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.in_ln_bias = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

        self.blocks = nn.ModuleList(
            ConformerBlockPT(dim, heads, ffn, conv_kernel) for _ in range(layers)
        )

        cat_dim = layers * dim
        self.mfa_norm_scale = nn.Parameter(torch.ones(cat_dim, dtype=torch.float32))
        self.mfa_norm_bias = nn.Parameter(torch.zeros(cat_dim, dtype=torch.float32))
        self.mfa_proj = nn.Linear(cat_dim, mfa_dim)
        self.mfa_out_scale = nn.Parameter(torch.ones(mfa_dim, dtype=torch.float32))
        self.mfa_out_bias = nn.Parameter(torch.zeros(mfa_dim, dtype=torch.float32))

        # AttentiveStatsPool (for mandatory parity verification & optional game pooling)
        self.asp_fc0 = nn.Linear(mfa_dim, 128)
        self.asp_fc1 = nn.Linear(128, mfa_dim)
        self.asp_ln0_scale = nn.Parameter(torch.ones(2 * mfa_dim, dtype=torch.float32))
        self.asp_ln0_bias = nn.Parameter(torch.zeros(2 * mfa_dim, dtype=torch.float32))
        self.asp_fc2 = nn.Linear(2 * mfa_dim, emb_dim)
        self.asp_ln1_scale = nn.Parameter(torch.ones(emb_dim, dtype=torch.float32))
        self.asp_ln1_bias = nn.Parameter(torch.zeros(emb_dim, dtype=torch.float32))

    @classmethod
    def from_flax_pkl(
        cls,
        pkl_path: str | Path,
        device: torch.device,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple["MFAConformerPyTorch", np.ndarray]:
        """Load frozen Plan C v1 weights from `arcface_final.pkl` and return (model, arcface_weight_np)."""
        with open(pkl_path, "rb") as f:
            ck = pickle.load(f)
        c = ck["cfg"]
        p = ck["params"]
        bb = p["backbone"]
        m = cls(
            dim=c["dim"],
            layers=c["layers"],
            heads=c["heads"],
            ffn=c["ffn"],
            mfa_dim=c["mfa_dim"],
            emb_dim=c["emb_dim"],
        )

        def cp_emb(mod: nn.Embedding, arr):
            mod.weight.data.copy_(torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(compute_dtype))

        def cp_lin(mod: nn.Linear, d: dict, dt: torch.dtype = compute_dtype):
            mod.weight.data.copy_(torch.from_numpy(np.asarray(d["kernel"], dtype=np.float32).T).to(dt))
            mod.bias.data.copy_(torch.from_numpy(np.asarray(d["bias"], dtype=np.float32)).to(dt))

        def cp_ln(s_param: nn.Parameter, b_param: nn.Parameter, d: dict):
            s_param.data.copy_(torch.from_numpy(np.asarray(d["scale"], dtype=np.float32)))
            b_param.data.copy_(torch.from_numpy(np.asarray(d["bias"], dtype=np.float32)))

        cp_emb(m.embed_pt, bb["Embed_0"]["embedding"])
        cp_emb(m.embed_ply, bb["Embed_1"]["embedding"])
        for lag, mod in ((1, m.rel1), (2, m.rel2), (3, m.rel3), (4, m.rel4)):
            cp_emb(mod, bb[f"rel{lag}"]["embedding"])
        cp_emb(m.tenuki_dist, bb["tenuki_dist"]["embedding"])
        cp_emb(m.fight_dist, bb["fight_dist"]["embedding"])
        cp_emb(m.game_emb, bb["game_emb"]["embedding"])
        cp_emb(m.line_emb, bb["line_emb"]["embedding"])

        cp_lin(m.global_fc1, bb["global_fc1"])
        cp_lin(m.global_fc2, bb["global_fc2"])
        cp_lin(m.exact_fc1, bb["exact_fc1"])
        cp_lin(m.exact_fc2, bb["exact_fc2"])
        cp_emb(m.e_cap, bb["e_cap"]["embedding"])
        cp_emb(m.e_lib, bb["e_lib"]["embedding"])
        cp_emb(m.e_size, bb["e_size"]["embedding"])
        cp_emb(m.e_atari, bb["e_atari"]["embedding"])
        cp_ln(m.in_ln_scale, m.in_ln_bias, bb["LayerNorm_0"])

        for i, blk in enumerate(m.blocks):
            bd = bb[f"blk_{i}"]
            cp_ln(blk.ln0_scale, blk.ln0_bias, bd["LayerNorm_0"])
            cp_lin(blk.qkv, bd["Dense_0"])
            cp_lin(blk.out_proj, bd["Dense_1"])

            cd = bd["CausalConvModule_0"]
            cp_ln(blk.conv_mod.ln0_scale, blk.conv_mod.ln0_bias, cd["LayerNorm_0"])
            cp_lin(blk.conv_mod.fc0, cd["Dense_0"])
            # Flax Conv kernel: (K=9, 1, D=320) -> PyTorch Conv1d weight: (D=320, 1, K=9)
            kw = np.asarray(cd["Conv_0"]["kernel"], dtype=np.float32).transpose(2, 1, 0)
            kb = np.asarray(cd["Conv_0"]["bias"], dtype=np.float32)
            blk.conv_mod.conv.weight.data.copy_(torch.from_numpy(kw).to(compute_dtype))
            blk.conv_mod.conv.bias.data.copy_(torch.from_numpy(kb).to(compute_dtype))
            cp_ln(blk.conv_mod.ln1_scale, blk.conv_mod.ln1_bias, cd["LayerNorm_1"])
            cp_lin(blk.conv_mod.fc1, cd["Dense_1"])

            cp_ln(blk.ln1_scale, blk.ln1_bias, bd["LayerNorm_1"])
            cp_lin(blk.ff1, bd["Dense_2"])
            cp_lin(blk.ff2, bd["Dense_3"])

        cp_ln(m.mfa_norm_scale, m.mfa_norm_bias, p["mfa_norm"])
        cp_lin(m.mfa_proj, p["mfa_proj"])
        cp_ln(m.mfa_out_scale, m.mfa_out_bias, p["mfa_out_norm"])

        asp = p["asp"]
        cp_lin(m.asp_fc0, asp["Dense_0"], dt=compute_dtype)
        cp_lin(m.asp_fc1, asp["Dense_1"], dt=torch.float32)
        cp_ln(m.asp_ln0_scale, m.asp_ln0_bias, asp["LayerNorm_0"])
        cp_lin(m.asp_fc2, asp["Dense_2"], dt=torch.float32)
        cp_ln(m.asp_ln1_scale, m.asp_ln1_bias, asp["LayerNorm_1"])

        m.compute_dtype = compute_dtype
        m.to(device).eval().requires_grad_(False)
        arcface_w = np.asarray(p["arcface_weight"], dtype=np.float32)
        return m, arcface_w

    @torch.no_grad()
    def encode_mfa_tokens(
        self,
        moves: torch.Tensor,
        black: torch.Tensor,
        handicap: torch.Tensor,
        features: torch.Tensor,
        causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(mfa_tokens, own)` of shapes `(B, L, 512)` in compute_dtype and `(B, L)` bool."""
        dt = getattr(self, "compute_dtype", torch.bfloat16)
        b, l = moves.shape
        valid = moves != PAD
        t = torch.arange(l, device=moves.device, dtype=torch.long)
        mine = (t[None, :] % 2) == (~black).long()[:, None]

        x = F.embedding(moves + 362 * mine.long(), self.embed_pt.weight.to(dt))
        x = x + F.embedding(t, self.embed_ply.weight.to(dt))[None, :, :]

        row = torch.div(moves, 19, rounding_mode="floor")
        col = moves % 19
        for lag, mod in ((1, self.rel1), (2, self.rel2), (3, self.rel3), (4, self.rel4)):
            dr = row[:, lag:] - row[:, :-lag] + 18
            dc = col[:, lag:] - col[:, :-lag] + 18
            both = valid[:, lag:] & valid[:, :-lag]
            lag_idx = torch.where(both, dr * 37 + dc, 37 * 37)
            idx = F.pad(lag_idx, (lag, 0), value=37 * 37)
            x = x + F.embedding(idx, mod.weight.to(dt))

        d1 = torch.maximum((row[:, 1:] - row[:, :-1]).abs(), (col[:, 1:] - col[:, :-1]).abs())
        b1 = valid[:, 1:] & valid[:, :-1]
        td = F.pad(torch.where(b1, d1.clamp_max(18), 19), (1, 0), value=19)
        x = x + F.embedding(td, self.tenuki_dist.weight.to(dt))

        fdist = torch.full((b, l), 19, dtype=torch.long, device=moves.device)
        for lag in range(1, 9):
            dl = torch.maximum((row[:, lag:] - row[:, :-lag]).abs(), (col[:, lag:] - col[:, :-lag]).abs())
            bl = valid[:, lag:] & valid[:, :-lag]
            cur = F.pad(torch.where(bl, dl.clamp_max(18), 19), (lag, 0), value=19)
            fdist = torch.minimum(fdist, cur)
        x = x + F.embedding(fdist, self.fight_dist.weight.to(dt))

        g_idx = black.long() * 2 + handicap.long()
        x = x + F.embedding(g_idx, self.game_emb.weight.to(dt))[:, None, :]
        edge_r = torch.minimum(row, 18 - row)
        edge_c = torch.minimum(col, 18 - col)
        line_id = torch.where(valid, torch.minimum(edge_r, edge_c), 10)
        x = x + F.embedding(line_id, self.line_emb.weight.to(dt))

        # Whole-board 19x19 coarse + corner context (124d)
        feat_pt = self.pt_global_map[moves].to(dt)
        pm = feat_pt * (mine & valid).to(dt).unsqueeze(-1)
        po = feat_pt * ((~mine) & valid).to(dt).unsqueeze(-1)
        tril = self.tril_mask[:l, :l].to(dt)
        bm = torch.matmul(tril, pm)
        bo = torch.matmul(tril, po)
        own_g = torch.where(mine.unsqueeze(-1), bm, bo)
        opp_g = torch.where(mine.unsqueeze(-1), bo, bm)
        gfeat = torch.cat([own_g, opp_g], dim=-1)
        gf = F.linear(gfeat, self.global_fc1.weight.to(dt), self.global_fc1.bias.to(dt))
        gf = F.gelu(gf, approximate="tanh")
        x = x + F.linear(gf, self.global_fc2.weight.to(dt), self.global_fc2.bias.to(dt))

        # Exact v1 features: features is (B, L, 1) or (B, L) int64
        word = features[..., 0] if features.ndim == 3 else features
        stones = ((word.unsqueeze(-1) >> self.exact_bits_50) & 1).to(dt)
        ef = F.linear(stones, self.exact_fc1.weight.to(dt), self.exact_fc1.bias.to(dt))
        ef = F.gelu(ef, approximate="tanh")
        x = x + F.linear(ef, self.exact_fc2.weight.to(dt), self.exact_fc2.bias.to(dt))
        x = x + F.embedding(((word >> 50) & 7).long(), self.e_cap.weight.to(dt))
        x = x + F.embedding(((word >> 53) & 15).long(), self.e_lib.weight.to(dt))
        x = x + F.embedding(((word >> 57) & 7).long(), self.e_size.weight.to(dt))
        x = x + F.embedding(((word >> 60) & 3).long(), self.e_atari.weight.to(dt))

        x = flax_ln(x, self.in_ln_scale, self.in_ln_bias, dt)

        # Safe boolean key-padding mask (if an entire row were PAD, unmask col 0 to avoid softmax NaN)
        has_any = valid.any(dim=1, keepdim=True)
        safe_valid = torch.where(has_any, valid, torch.ones_like(valid))
        attn_mask = None if causal else safe_valid[:, None, None, :]

        outs = []
        for blk in self.blocks:
            x = blk(x, valid, attn_mask, causal=causal, dt=dt)
            outs.append(x)

        cat = torch.cat(outs, dim=-1)
        cat = flax_ln(cat, self.mfa_norm_scale, self.mfa_norm_bias, dt)
        mfa = F.linear(cat, self.mfa_proj.weight.to(dt), self.mfa_proj.bias.to(dt))
        mfa = F.gelu(mfa, approximate="tanh")
        mfa = flax_ln(mfa, self.mfa_out_scale, self.mfa_out_bias, dt)
        return mfa, valid & mine

    @torch.no_grad()
    def pool_asp(self, mfa: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        """Pool `(B, L, 512)` mfa tokens over `own` mask into `(B, 320)` float32 game embeddings."""
        dt = getattr(self, "compute_dtype", torch.bfloat16)
        s = F.linear(mfa.to(dt), self.asp_fc0.weight.to(dt), self.asp_fc0.bias.to(dt))
        s = torch.tanh(s)
        s = F.linear(s.float(), self.asp_fc1.weight.float(), self.asp_fc1.bias.float())
        s = s.masked_fill(~own.unsqueeze(-1), -1e9)
        w = torch.softmax(s, dim=1)
        has = own.any(dim=1, keepdim=True).unsqueeze(-1)
        w = torch.where(has, w, torch.zeros_like(w))

        hf = mfa.float()
        mean = (w * hf).sum(dim=1)
        var = (w * (hf - mean.unsqueeze(1)).pow(2)).sum(dim=1)
        std = torch.sqrt(var.clamp_min(1e-5))
        stats = torch.cat([mean, std], dim=-1)
        stats = flax_ln(stats, self.asp_ln0_scale, self.asp_ln0_bias, dt)
        emb = F.linear(stats.float(), self.asp_fc2.weight.float(), self.asp_fc2.bias.float())
        emb = flax_ln(emb, self.asp_ln1_scale, self.asp_ln1_bias, torch.float32)
        return emb

    @torch.no_grad()
    def forward(
        self,
        moves: torch.Tensor,
        black: torch.Tensor,
        handicap: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        mfa, own = self.encode_mfa_tokens(moves, black, handicap, features, causal=False)
        return self.pool_asp(mfa, own)
