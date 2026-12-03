"""Ultra-fast JAX/Flax/Optax Full-Board-Context MFA-Conformer + ASP + 2-Ply Lookahead for TPU v5e/v6e.

Supports four stages:
  --stage pretrain : Causal 1-ply + 2-ply next-move pretraining (train split + OGS 30k, HD<=1)
  --stage arcface  : Bidirectional MFA + ASP (Mean+Std) + ArcFace training from pretrained backbone
  --stage enroll   : 300-step per-pool gallery fine-tuning (val / test / pub2 / priv2)
  --stage eval     : Embed & score val / test / pub2 / priv2 (saves scores_*.npz & eval_mfa_*.npz)
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

# Compatibility shim for flax 0.11.x with jax 0.11.x
if not hasattr(jax.core, "get_opaque_trace_state") and hasattr(jax.extend.core, "get_opaque_trace_state"):
    jax.core.get_opaque_trace_state = jax.extend.core.get_opaque_trace_state

from flax import linen as nn

# Ensure gowho is importable
for _cand in [Path("/content/gowho/src"), Path.cwd() / "src"]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from gowho.board import _NCNT, _NEI, _collect_group, _play, njit
from gowho.data import GameStore
from gowho.ensemble import official_points
from gowho.localeval import load_questions
from gowho.matching import colour_prototypes, gallery_hubness, l2_normalize, score_colour_prototypes
from gowho.sgf import parse_handicap, parse_moves
from gowho.splits import load_splits

MAX_MOVES = 320
PAD = 361


@njit(cache=True)
def _game_features_v1(moves, out, nei, ncnt):
    board = np.zeros(361, np.int8)
    stack = np.empty(361, np.int32)
    group = np.empty(361, np.int32)
    seen = np.zeros(361, np.int64)
    mark = np.zeros(1, np.int64)
    n = min(moves.shape[0], out.shape[0])
    for t in range(n):
        pos = int(moves[t])
        colour = 1 if t % 2 == 0 else 2
        opp = 3 - colour
        row = pos // 19
        col = pos % 19
        own_bits = np.int64(0)
        opp_bits = np.int64(0)
        k = 0
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                r = row + dr
                c = col + dc
                if 0 <= r < 19 and 0 <= c < 19:
                    v = board[r * 19 + c]
                    if v == colour:
                        own_bits |= np.int64(1) << k
                    elif v == opp:
                        opp_bits |= np.int64(1) << k
                k += 1
        _, n_cap, _ = _play(board, pos, colour, nei, ncnt, stack, group, seen, mark)
        mark[0] += 1
        size, libs = _collect_group(board, pos, nei, ncnt, stack, group, seen, mark[0])
        atari = 0
        for i in range(ncnt[pos]):
            q = nei[pos, i]
            if board[q] == opp:
                mark[0] += 1
                _, opp_libs = _collect_group(board, q, nei, ncnt, stack, group, seen, mark[0])
                if opp_libs == 1:
                    atari += 1
        scalars = np.int64(min(n_cap, 7)) << 50
        scalars |= np.int64(min(libs, 15)) << 53
        scalars |= np.int64(min(size, 7)) << 57
        scalars |= np.int64(min(atari, 3)) << 60
        out[t, 0] = own_bits | (opp_bits << 25) | scalars


@njit(cache=True)
def _store_features_v1(all_moves, offsets, rows, out, nei, ncnt):
    for i in range(rows.shape[0]):
        g = rows[i]
        _game_features_v1(all_moves[offsets[g] : offsets[g + 1]], out[i], nei, ncnt)


def move_features(games, version: int = 1, max_moves: int = MAX_MOVES) -> np.ndarray:
    out = np.zeros((len(games), max_moves, 1), dtype=np.int64)
    for i, moves in enumerate(games):
        _game_features_v1(np.ascontiguousarray(moves, dtype=np.uint16), out[i], _NEI, _NCNT)
    return out


def store_features(store, rows: np.ndarray, version: int = 1, max_moves: int = MAX_MOVES, cache: Path | None = None) -> np.ndarray:
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    shape = (len(rows), max_moves, 1)
    rows_file = None if cache is None else cache.with_suffix(".rows.npy")
    if cache is not None and cache.exists() and rows_file.exists() and np.array_equal(np.load(rows_file), rows):
        cached = np.load(cache, mmap_mode="r")
        if cached.shape == shape:
            return cached
    if cache is None:
        out = np.zeros(shape, dtype=np.int64)
    else:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out = np.lib.format.open_memmap(cache, mode="w+", dtype=np.int64, shape=shape)
    _store_features_v1(np.ascontiguousarray(np.asarray(store._moves)), np.ascontiguousarray(store.offsets), rows, out, _NEI, _NCNT)
    if cache is not None:
        out.flush()
        np.save(rows_file, rows)
    return out


def pad_games(games, max_moves: int = MAX_MOVES) -> np.ndarray:
    out = np.full((len(games), max_moves), PAD, dtype=np.int16)
    for i, moves in enumerate(games):
        n = min(len(moves), max_moves)
        out[i, :n] = moves[:n]
    return out


def split_holdout(rows: np.ndarray, n_val: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(rows))
    val_idx = np.sort(perm[: min(n_val, len(rows) // 10)])
    tr_idx = np.sort(perm[len(val_idx) :])
    return rows[tr_idx], rows[val_idx]


def prototype_scores(
    gallery, gallery_owner, gallery_black, queries, query_question, query_black, n_candidates,
    shrinkage=10.0, hubness_weight=0.5, hubness_k=30,
):
    gallery, queries = l2_normalize(gallery), l2_normalize(queries)
    protos = colour_prototypes(gallery, gallery_owner, gallery_black, n_candidates, shrinkage)
    scores = score_colour_prototypes(queries, query_black, protos, query_question)
    if hubness_weight > 0:
        hub = gallery_hubness(gallery, gallery_owner, gallery_black, protos, k=hubness_k)
        scores = scores - hubness_weight * hub
    return scores


class GameBatch:
    def __init__(self, moves, black, handicap, features):
        self.moves = moves
        self.black = black
        self.handicap = handicap
        self.features = features

    @classmethod
    def from_sgfs(cls, sgfs, colors, exact_features: int, max_moves: int):
        games = [parse_moves(sgf) for sgf in sgfs]
        return cls(
            moves=pad_games(games, max_moves),
            black=np.array([str(c).strip().upper().startswith("B") for c in colors], dtype=bool),
            handicap=np.array([parse_handicap(sgf) == 1 for sgf in sgfs], dtype=bool),
            features=move_features(games, exact_features, max_moves),
        )

# ---- Static board lookup tables (numpy -> jnp) -----------------------------

def _build_patch_tables(radius: int = 3):
    width = 19 + 2 * radius
    row, col = np.divmod(np.arange(361), 19)
    centre = (row + radius) * width + (col + radius)
    offsets = np.array(
        [dr * width + dc for dr in range(-radius, radius + 1) for dc in range(-radius, radius + 1)]
    )
    dummy = width * width
    window = np.concatenate([centre[:, None] + offsets[None], np.full((1, len(offsets)), dummy)])
    centre = np.concatenate([centre, [dummy]])
    off_board = np.ones((width, width), dtype=np.float32)
    off_board[radius : radius + 19, radius : radius + 19] = 0.0
    off_board = np.concatenate([off_board.ravel(), [0.0]])
    return (
        jnp.array(centre, dtype=jnp.int32),
        jnp.array(window, dtype=jnp.int32),
        jnp.array(off_board, dtype=jnp.bfloat16),
        int(dummy + 1),
    )


def _build_coarse_grid(grid: int = 5):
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
    return jnp.array(mat, dtype=jnp.bfloat16)


def _build_corner_indices():
    pts = []
    for r0 in (2, 14):
        for c0 in (2, 14):
            for dr in range(3):
                for dc in range(3):
                    pts.append((r0 + dr) * 19 + (c0 + dc))
    return jnp.array(pts, dtype=jnp.int32)


COARSE_MAT = _build_coarse_grid(5)
CORNER_IDX = _build_corner_indices()
TRIL_MASK = jnp.tril(jnp.ones((MAX_MOVES, MAX_MOVES), dtype=jnp.bfloat16), k=-1)
# (362, 62) point -> [25 coarse 5x5 grid, 36 corner 3x3 key points, 1 stone count]
_pt_map_np = np.zeros((362, 62), dtype=np.float32)
_pt_map_np[:361, :25] = np.asarray(COARSE_MAT, dtype=np.float32)
_pt_map_np[np.asarray(CORNER_IDX), 25 + np.arange(36)] = 1.0
_pt_map_np[:361, 61] = 1.0 / 180.0
PT_GLOBAL_MAP = jnp.array(_pt_map_np, dtype=jnp.bfloat16)
EXACT_BITS_LO = jnp.arange(32, dtype=jnp.uint32)
EXACT_BITS_HI = jnp.arange(18, dtype=jnp.uint32)


def i64_to_u32_pair(arr_i64: np.ndarray) -> np.ndarray:
    """View ``(...,)`` int64 exact v1 words as ``(..., 2)`` little-endian uint32 (lo, hi)."""
    return np.ascontiguousarray(arr_i64).view(np.uint32).reshape(*arr_i64.shape, 2)


# ---- Flax Modules ----------------------------------------------------------

class CausalConvModule(nn.Module):
    dim: int
    kernel_size: int = 9
    dropout: float = 0.1
    dtype: jnp.dtype = jnp.bfloat16

    @nn.compact
    def __call__(self, x, valid, train: bool):
        h = nn.LayerNorm(dtype=jnp.float32)(x).astype(self.dtype)
        h = nn.Dense(2 * self.dim, dtype=self.dtype)(h)
        h1, h2 = jnp.split(h, 2, axis=-1)
        h = h1 * jax.nn.sigmoid(h2)
        h = h * valid.astype(self.dtype)[..., None]
        # Causal left pad: (kernel_size - 1, 0) along sequence axis
        h = jnp.pad(h, ((0, 0), (self.kernel_size - 1, 0), (0, 0)))
        h = nn.Conv(
            features=self.dim,
            kernel_size=(self.kernel_size,),
            feature_group_count=self.dim,
            padding="VALID",
            dtype=self.dtype,
        )(h)
        h = nn.LayerNorm(dtype=jnp.float32)(h).astype(self.dtype)
        h = jax.nn.silu(h)
        h = nn.Dense(self.dim, dtype=self.dtype)(h)
        h = nn.Dropout(rate=self.dropout)(h, deterministic=not train)
        return h


class ConformerBlock(nn.Module):
    dim: int
    heads: int
    ffn: int
    kernel_size: int = 9
    dropout: float = 0.1
    dtype: jnp.dtype = jnp.bfloat16

    @nn.compact
    def __call__(self, x, valid, causal: bool, train: bool):
        b, l, d = x.shape
        head_dim = d // self.heads

        # 1. Pre-norm Multi-Head Self-Attention
        h = nn.LayerNorm(dtype=jnp.float32)(x).astype(self.dtype)
        qkv = nn.Dense(3 * d, dtype=self.dtype)(h).reshape(b, l, 3, self.heads, head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        if causal:
            att = jax.nn.dot_product_attention(q, k, v, is_causal=True)
        else:
            # key padding mask: (B, 1, 1, L)
            mask = valid[:, None, None, :]
            att = jax.nn.dot_product_attention(q, k, v, mask=mask)
        att = att.reshape(b, l, d)
        att = nn.Dense(d, dtype=self.dtype)(att)
        att = nn.Dropout(rate=self.dropout)(att, deterministic=not train)
        x = x + att

        # 2. Causal Depthwise Conv Module (3-9 ply local Go tactical sequences)
        x = x + CausalConvModule(self.dim, self.kernel_size, self.dropout, self.dtype)(x, valid, train)

        # 3. Pre-norm FFN
        h2 = nn.LayerNorm(dtype=jnp.float32)(x).astype(self.dtype)
        ff = nn.Dense(self.ffn, dtype=self.dtype)(h2)
        ff = jax.nn.gelu(ff)
        ff = nn.Dropout(rate=self.dropout)(ff, deterministic=not train)
        ff = nn.Dense(d, dtype=self.dtype)(ff)
        ff = nn.Dropout(rate=self.dropout)(ff, deterministic=not train)
        return x + ff


class AttentiveStatsPool(nn.Module):
    in_dim: int
    emb_dim: int
    bottleneck: int = 128
    dtype: jnp.dtype = jnp.bfloat16

    @nn.compact
    def __call__(self, h, mask):
        # h: (B, L, D), mask: (B, L) bool
        s = nn.Dense(self.bottleneck, dtype=self.dtype)(h)
        s = jnp.tanh(s)
        s = nn.Dense(self.in_dim, dtype=jnp.float32)(s)
        s = jnp.where(mask[..., None], s, -1e9)
        w = jax.nn.softmax(s, axis=1)
        has = jnp.any(mask, axis=1, keepdims=True)[..., None]
        w = jnp.where(has, w, 0.0)

        hf = h.astype(jnp.float32)
        mean = jnp.sum(w * hf, axis=1)
        var = jnp.sum(w * (hf - mean[:, None, :]) ** 2, axis=1)
        std = jnp.sqrt(jnp.maximum(var, 1e-5))
        stats = jnp.concatenate([mean, std], axis=-1)
        stats = nn.LayerNorm(dtype=jnp.float32)(stats).astype(self.dtype)
        emb = nn.Dense(self.emb_dim, dtype=jnp.float32)(stats)
        emb = nn.LayerNorm(dtype=jnp.float32)(emb)
        return emb


class MFAConformerBackbone(nn.Module):
    dim: int = 320
    layers: int = 8
    heads: int = 8
    ffn: int = 1280
    conv_kernel: int = 9
    dropout: float = 0.1
    max_moves: int = MAX_MOVES
    dtype: jnp.dtype = jnp.bfloat16

    @nn.compact
    def __call__(self, moves, black, handicap, exact_word, causal: bool, train: bool):
        # moves: (B, L) int32, black/handicap: (B,) bool, exact_word: (B, L) uint64
        b, l = moves.shape
        valid = moves != PAD
        t = jnp.arange(l, dtype=jnp.int32)
        mine = (t[None, :] % 2) == (~black).astype(jnp.int32)[:, None]

        x = nn.Embed(2 * 362, self.dim, dtype=self.dtype)(moves + 362 * mine.astype(jnp.int32))
        x = x + nn.Embed(self.max_moves, self.dim, dtype=self.dtype)(t)[None, :, :]

        row, col = moves // 19, moves % 19
        for lag in (1, 2, 3, 4):
            dr = row[:, lag:] - row[:, :-lag] + 18
            dc = col[:, lag:] - col[:, :-lag] + 18
            both = valid[:, lag:] & valid[:, :-lag]
            lag_idx = jnp.where(both, dr * 37 + dc, 37 * 37)
            idx = jnp.pad(lag_idx, ((0, 0), (lag, 0)), constant_values=37 * 37)
            x = x + nn.Embed(37 * 37 + 1, self.dim, dtype=self.dtype, name=f"rel{lag}")(idx)

        # Tenuki Chebyshev distance to t-1
        d1 = jnp.maximum(jnp.abs(row[:, 1:] - row[:, :-1]), jnp.abs(col[:, 1:] - col[:, :-1]))
        b1 = valid[:, 1:] & valid[:, :-1]
        td = jnp.pad(jnp.where(b1, jnp.minimum(d1, 18), 19), ((0, 0), (1, 0)), constant_values=19)
        x = x + nn.Embed(20, self.dim, dtype=self.dtype, name="tenuki_dist")(td)

        # Min Chebyshev distance to last 8 moves (returns to an active fight vs new area)
        fdist = jnp.full((b, l), 19, dtype=jnp.int32)
        for lag in range(1, 9):
            dl = jnp.maximum(jnp.abs(row[:, lag:] - row[:, :-lag]), jnp.abs(col[:, lag:] - col[:, :-lag]))
            bl = valid[:, lag:] & valid[:, :-lag]
            cur = jnp.pad(jnp.where(bl, jnp.minimum(dl, 18), 19), ((0, 0), (lag, 0)), constant_values=19)
            fdist = jnp.minimum(fdist, cur)
        x = x + nn.Embed(20, self.dim, dtype=self.dtype, name="fight_dist")(fdist)

        # Game type (color x handicap) + edge distance (line number 1..10)
        g_idx = black.astype(jnp.int32) * 2 + handicap.astype(jnp.int32)
        x = x + nn.Embed(4, self.dim, dtype=self.dtype, name="game_emb")(g_idx)[:, None, :]
        edge_r = jnp.minimum(row, 18 - row)
        edge_c = jnp.minimum(col, 18 - col)
        line_id = jnp.where(valid, jnp.minimum(edge_r, edge_c), 10)
        x = x + nn.Embed(11, self.dim, dtype=self.dtype, name="line_emb")(line_id)

        # Ultra-fast 0.14ms Pure-MXU Whole-Board 19x19 Context (5x5 coarse grid + 4 corners + stone totals = 124d)
        feat_pt = PT_GLOBAL_MAP[moves]  # (B, L, 62)
        pm = feat_pt * (mine & valid).astype(self.dtype)[..., None]
        po = feat_pt * ((~mine) & valid).astype(self.dtype)[..., None]
        tril = TRIL_MASK[:l, :l]
        bm = jnp.einsum("ij,bjk->bik", tril, pm)
        bo = jnp.einsum("ij,bjk->bik", tril, po)
        own_g = jnp.where(mine[..., None], bm, bo)
        opp_g = jnp.where(mine[..., None], bo, bm)
        gfeat = jnp.concatenate([own_g, opp_g], axis=-1)  # (B, L, 124)
        gf = nn.Dense(self.dim, dtype=self.dtype, name="global_fc1")(gfeat)
        gf = jax.nn.gelu(gf)
        x = x + nn.Dense(self.dim, dtype=self.dtype, name="global_fc2")(gf)

        # Exact v1 features (5x5 exact stones + cap, lib, size, atari) via native uint32 (lo, hi)
        lo = exact_word[..., 0].astype(jnp.uint32)
        hi = exact_word[..., 1].astype(jnp.uint32)
        s_lo = ((lo[..., None] >> EXACT_BITS_LO) & jnp.uint32(1)).astype(self.dtype)
        s_hi = ((hi[..., None] >> EXACT_BITS_HI) & jnp.uint32(1)).astype(self.dtype)
        stones = jnp.concatenate([s_lo, s_hi], axis=-1)
        ef = nn.Dense(self.dim, dtype=self.dtype, name="exact_fc1")(stones)
        ef = jax.nn.gelu(ef)
        x = x + nn.Dense(self.dim, dtype=self.dtype, name="exact_fc2")(ef)
        x = x + nn.Embed(8, self.dim, dtype=self.dtype, name="e_cap")(((hi >> 18) & 7).astype(jnp.int32))
        x = x + nn.Embed(16, self.dim, dtype=self.dtype, name="e_lib")(((hi >> 21) & 15).astype(jnp.int32))
        x = x + nn.Embed(8, self.dim, dtype=self.dtype, name="e_size")(((hi >> 25) & 7).astype(jnp.int32))
        x = x + nn.Embed(4, self.dim, dtype=self.dtype, name="e_atari")(((hi >> 28) & 3).astype(jnp.int32))

        x = nn.LayerNorm(dtype=jnp.float32)(x).astype(self.dtype)

        outs = []
        for i in range(self.layers):
            x = ConformerBlock(
                self.dim, self.heads, self.ffn, self.conv_kernel, self.dropout, self.dtype, name=f"blk_{i}"
            )(x, valid, causal=causal, train=train)
            outs.append(x)
        return outs, valid & mine


class PretrainModel(nn.Module):
    dim: int = 320
    layers: int = 8
    heads: int = 8
    ffn: int = 1280
    conv_kernel: int = 9
    dropout: float = 0.1

    @nn.compact
    def __call__(self, moves, black, handicap, exact_word, train: bool):
        outs, _ = MFAConformerBackbone(
            self.dim, self.layers, self.heads, self.ffn, self.conv_kernel, self.dropout, name="backbone"
        )(moves, black, handicap, exact_word, causal=True, train=train)
        top = nn.LayerNorm(dtype=jnp.float32)(outs[-1]).astype(jnp.bfloat16)
        logits1 = nn.Dense(361, dtype=jnp.float32, name="head1")(top)
        logits2 = nn.Dense(361, dtype=jnp.float32, name="head2")(top)
        return logits1, logits2


class ArcFaceModel(nn.Module):
    n_classes: int
    dim: int = 320
    layers: int = 8
    heads: int = 8
    ffn: int = 1280
    conv_kernel: int = 9
    dropout: float = 0.1
    mfa_dim: int = 512
    emb_dim: int = 320
    arcface_scale: float = 32.0
    arcface_margin: float = 0.2

    @nn.compact
    def __call__(self, moves, black, handicap, exact_word, targets=None, train: bool = False):
        outs, own = MFAConformerBackbone(
            self.dim, self.layers, self.heads, self.ffn, self.conv_kernel, self.dropout, name="backbone"
        )(moves, black, handicap, exact_word, causal=False, train=train)
        cat = jnp.concatenate(outs, axis=-1)
        cat = nn.LayerNorm(dtype=jnp.float32, name="mfa_norm")(cat).astype(jnp.bfloat16)
        mfa = nn.Dense(self.mfa_dim, dtype=jnp.bfloat16, name="mfa_proj")(cat)
        mfa = jax.nn.gelu(mfa)
        mfa = nn.LayerNorm(dtype=jnp.float32, name="mfa_out_norm")(mfa).astype(jnp.bfloat16)
        emb = AttentiveStatsPool(self.mfa_dim, self.emb_dim, name="asp")(mfa, own)

        # ArcFace weight (float32)
        w = self.param(
            "arcface_weight",
            nn.initializers.normal(stddev=0.02),
            (self.n_classes, self.emb_dim),
            jnp.float32,
        )
        if targets is None:
            return emb
        e_norm = emb / jnp.maximum(jnp.linalg.norm(emb, axis=-1, keepdims=True), 1e-8)
        w_norm = w / jnp.maximum(jnp.linalg.norm(w, axis=-1, keepdims=True), 1e-8)
        cos = e_norm @ w_norm.T  # (B, C) float32
        # Add angular margin to target class
        cos_m = jnp.cos(self.arcface_margin)
        sin_m = jnp.sin(self.arcface_margin)
        th = jnp.cos(jnp.pi - self.arcface_margin)
        mm = jnp.sin(jnp.pi - self.arcface_margin) * self.arcface_margin
        b_idx = jnp.arange(cos.shape[0])
        tgt_cos = cos[b_idx, targets]
        sine = jnp.sqrt(jnp.maximum(1.0 - tgt_cos * tgt_cos, 1e-7))
        phi = tgt_cos * cos_m - sine * sin_m
        phi = jnp.where(tgt_cos > th, phi, tgt_cos - mm)
        logits = cos.at[b_idx, targets].set(phi) * self.arcface_scale
        return emb, logits


# ---- Helpers for data & evaluation -----------------------------------------

def pack_moves(store: GameStore, rows: np.ndarray) -> np.ndarray:
    all_moves, offsets = np.asarray(store._moves), store.offsets
    return pad_games([all_moves[offsets[i] : offsets[i + 1]] for i in rows], MAX_MOVES).astype(np.int16)


def load_pool(cand_csv: Path, q_csv: Path) -> dict:
    cands = pd.read_csv(cand_csv)
    galleries = list(cands.groupby("player_id", sort=True))
    cids = np.array([pid for pid, _ in galleries])
    sizes = [len(g) for _, g in galleries]
    gal = GameBatch.from_sgfs(
        [sgf for _, g in galleries for sgf in g["sgf_content"]],
        [c for _, g in galleries for c in g["color"]],
        1,
        MAX_MOVES,
    )
    gal_owner = np.repeat(np.arange(len(galleries)), sizes)
    meta, q_sgfs, q_colors = load_questions(q_csv)
    counts = [len(gs) for gs in q_sgfs]
    q = GameBatch.from_sgfs(
        [sgf for gs in q_sgfs for sgf in gs],
        [c for cs in q_colors for c in cs],
        1,
        MAX_MOVES,
    )
    return {
        "cids": cids,
        "qids": meta["question_id"].to_numpy(),
        "gal": gal,
        "gal_owner": gal_owner,
        "q": q,
        "q_question": np.repeat(np.arange(len(counts)), counts),
    }


def make_embed_fn(model: ArcFaceModel):
    @jax.jit
    def _fwd(params, moves, black, hd, feat):
        return model.apply({"params": params}, moves, black, hd, feat, targets=None, train=False)

    def embed_all(params, batch: GameBatch, flip_color: bool = False, bs: int = 256) -> np.ndarray:
        n = len(batch.moves)
        bl = ~batch.black if flip_color else batch.black
        out = []
        for s0 in range(0, n, bs):
            s1 = min(s0 + bs, n)
            pad_n = bs - (s1 - s0)
            m = batch.moves[s0:s1].astype(np.int32)
            b = bl[s0:s1]
            h = batch.handicap[s0:s1]
            f = i64_to_u32_pair(batch.features[s0:s1, :, 0])
            if pad_n > 0:
                m = np.pad(m, ((0, pad_n), (0, 0)), constant_values=PAD)
                b = np.pad(b, (0, pad_n))
                h = np.pad(h, (0, pad_n))
                f = np.pad(f, ((0, pad_n), (0, 0), (0, 0)))
            e = np.asarray(_fwd(params, m, b, h, f))[: (s1 - s0)]
            out.append(e)
        return np.concatenate(out, axis=0)

    return embed_all


def eval_save_pool(embed_all, params, pool: dict, out_dir: Path, tag: str, truth_csv: Path | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    fwd_gal = embed_all(params, pool["gal"], flip_color=False)
    fwd_q = embed_all(params, pool["q"], flip_color=False)
    opp_gal = embed_all(params, pool["gal"], flip_color=True)
    opp_q = embed_all(params, pool["q"], flip_color=True)
    scores = prototype_scores(
        fwd_gal,
        pool["gal_owner"],
        pool["gal"].black,
        fwd_q,
        pool["q_question"],
        pool["q"].black,
        len(pool["cids"]),
    )
    np.savez(
        out_dir / f"scores_{tag}.npz",
        scores=scores.astype(np.float32),
        question_ids=pool["qids"].astype(str),
        candidate_ids=pool["cids"].astype(str),
    )
    np.savez(
        out_dir / f"eval_mfa_{tag}.npz",
        fwd_gal=fwd_gal.astype(np.float16),
        fwd_q=fwd_q.astype(np.float16),
        opp_gal=opp_gal.astype(np.float16),
        opp_q=opp_q.astype(np.float16),
        gal_owner=pool["gal_owner"],
        gal_black=pool["gal"].black,
        gal_hd1=pool["gal"].handicap,
        q_question=pool["q_question"],
        q_black=pool["q"].black,
        q_hd1=pool["q"].handicap,
        qids=pool["qids"].astype(str),
        cids=pool["cids"].astype(str),
    )
    if truth_csv is not None:
        ans = pd.read_csv(truth_csv).set_index("question_id").loc[pool["qids"].astype(str), "player_id"].to_numpy()
        c_pos = {c: i for i, c in enumerate(pool["cids"].astype(str))}
        truth = np.array([c_pos[a] for a in ans])
        pts = float(official_points(scores, truth).mean())
        top1 = float((scores.argmax(1) == truth).mean())
        print(f"  [eval {tag}] greedy pts={pts:.4f} top1={top1:.4f}", flush=True)
        return pts
    print(f"  [eval {tag}] saved scores & embeddings.", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "arcface", "enroll", "eval"], required=True)
    ap.add_argument("--data-root", type=Path, default=Path("/content/gowho/data"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/mfa_cache"))
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--dim", type=int, default=320)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=1280)
    ap.add_argument("--mfa-dim", type=int, default=512)
    ap.add_argument("--emb-dim", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--extra-per-epoch", type=int, default=874297)
    ap.add_argument("--all-players", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--enroll-pools", nargs="*", default=["val", "test", "pub2", "priv2"])
    ap.add_argument("--enroll-steps", type=int, default=300)
    ap.add_argument("--eval-pools", nargs="*", default=["val", "test", "pub2", "priv2"])
    args = ap.parse_args()

    print(f"JAX devices: {jax.devices()} | stage={args.stage}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    train_store = GameStore.open(args.data_root / "processed/train")
    splits = load_splits(args.data_root / "interim/splits_v2.csv")
    keep_splits = ("train", "val", "test") if args.all_players else ("train",)
    train_players = np.sort(splits.loc[splits["split"].isin(keep_splits), "player_idx"].to_numpy())
    classes = np.full(train_store.n_players, -1, dtype=np.int64)
    classes[train_players] = np.arange(len(train_players))
    p_idx = train_store.meta["player_idx"].to_numpy()
    own_rows = np.flatnonzero((classes[p_idx] >= 0) & (train_store.meta["hd"].to_numpy() <= 1))
    own_rows, hold_rows = split_holdout(own_rows, 2048, args.seed)

    ogs_dir = args.data_root / "processed/ogs"
    extra_store = GameStore.open(ogs_dir) if (ogs_dir / "meta.parquet").exists() else None
    extra_rows = extra_targets = None
    n_extra = 0
    if extra_store is not None:
        ep = extra_store.meta["player_idx"].to_numpy()
        avail = np.unique(ep)
        ec = np.full(int(ep.max()) + 1, -1, dtype=np.int64)
        ec[avail] = len(train_players) + np.arange(len(avail))
        extra_rows = np.flatnonzero((ec[ep] >= 0) & (extra_store.meta["hd"].to_numpy() <= 1))
        extra_targets = ec[ep[extra_rows]]
        n_extra = len(avail)
        print(f"OGS extra: {n_extra} players, {len(extra_rows)} games (HD<=1)", flush=True)

    n_classes = len(train_players) + n_extra
    cfg = dict(
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        ffn=args.ffn,
        mfa_dim=args.mfa_dim,
        emb_dim=args.emb_dim,
    )

    if args.stage == "eval":
        with open(args.init_ckpt, "rb") as f:
            ck = pickle.load(f)
        c = ck["cfg"]
        model = ArcFaceModel(
            ck["n_classes"], dim=c["dim"], layers=c["layers"], heads=c["heads"],
            ffn=c["ffn"], mfa_dim=c["mfa_dim"], emb_dim=c["emb_dim"],
        )
        embed_all = make_embed_fn(model)
        for ptag in args.eval_pools:
            if ptag in ("val", "test"):
                base = args.data_root / f"interim/v2/eval_v2_big/{ptag}"
                pool = load_pool(base / "candidates.csv", base / "questions.csv")
                eval_save_pool(embed_all, ck["params"], pool, args.out_dir, ptag, base / "answers.csv")
            elif ptag == "pub2":
                base = args.data_root / "interim/official2/pub2"
                pool = load_pool(base / "candidates.csv", base / "questions.csv")
                eval_save_pool(embed_all, ck["params"], pool, args.out_dir, ptag)
            elif ptag == "priv2":
                base = args.data_root / "interim/official2/priv2"
                pool = load_pool(base / "candidates.csv", base / "questions.csv")
                eval_save_pool(embed_all, ck["params"], pool, args.out_dir, ptag)
        return

    # Exact v1 features cache (24 EPYC cores -> super fast!)
    t0 = time.time()
    all_own_rows = np.sort(np.concatenate([own_rows, hold_rows]))
    own_feats_all = store_features(train_store, all_own_rows, 1, MAX_MOVES, args.cache_dir / "train_v1.npy")
    own_fpos = np.searchsorted(all_own_rows, own_rows)
    hold_fpos = np.searchsorted(all_own_rows, hold_rows)
    print(f"Train exact v1 features ready in {time.time()-t0:.1f}s ({len(own_rows)} games)", flush=True)

    ogs_feats = None
    if extra_store is not None:
        t1 = time.time()
        ogs_feats = store_features(extra_store, extra_rows, 1, MAX_MOVES, args.cache_dir / "ogs_v1.npy")
        print(f"OGS exact v1 features ready in {time.time()-t1:.1f}s ({len(extra_rows)} games)", flush=True)

    own_b = (train_store.meta["color"] == "B").to_numpy()
    own_h = (train_store.meta["hd"] == 1).to_numpy()
    own_moves_np = pack_moves(train_store, own_rows)
    own_b_np, own_h_np = own_b[own_rows], own_h[own_rows]
    own_tgt_np = classes[p_idx[own_rows]]

    hold_moves_np = pack_moves(train_store, hold_rows).astype(np.int32)
    hold_b_np, hold_h_np = own_b[hold_rows], own_h[hold_rows]
    hold_feats_np = i64_to_u32_pair(np.asarray(own_feats_all[hold_fpos, :, 0]))
    hold_tgt_np = classes[p_idx[hold_rows]]

    # Load exact features into RAM (47GB VM easily holds ~12GB) for zero SSD latency
    own_f_u32 = i64_to_u32_pair(np.asarray(own_feats_all[own_fpos, :, 0]))
    ogs_f_u32 = i64_to_u32_pair(np.asarray(ogs_feats[:, :, 0])) if ogs_feats is not None else None
    print("Exact features loaded into RAM as native uint32 pairs.", flush=True)

    if extra_store is not None:
        eb_all = (extra_store.meta["color"] == "B").to_numpy()
        eh_all = (extra_store.meta["hd"] == 1).to_numpy()

    # Load all pools we need
    pools_cache = {}
    if args.stage in ("arcface", "enroll"):
        if not args.all_players:
            for pt in ("val", "test"):
                base = args.data_root / f"interim/v2/eval_v2_big/{pt}"
                pools_cache[pt] = (load_pool(base / "candidates.csv", base / "questions.csv"), base / "answers.csv")
        for pt, cf, qf in [
            ("pub2", "pub2/candidates.csv", "pub2/questions.csv"),
            ("priv2", "priv2/candidates.csv", "priv2/questions.csv"),
        ]:
            base = args.data_root / "interim/official2"
            if (base / cf).exists():
                pools_cache[pt] = (load_pool(base / cf, base / qf), None)

    rng = jax.random.PRNGKey(args.seed)
    sub_rng = np.random.default_rng(args.seed + 77)
    bs = args.batch_size
    dummy_m = jnp.zeros((bs, MAX_MOVES), dtype=jnp.int32)
    dummy_b = jnp.zeros((bs,), dtype=jnp.bool_)
    dummy_f = jnp.zeros((bs, MAX_MOVES, 2), dtype=jnp.uint32)

    # ---- ENROLL STAGE (300 steps per pool) ---------------------------------
    if args.stage == "enroll":
        with open(args.init_ckpt, "rb") as f:
            ck = pickle.load(f)
        c = ck["cfg"]
        base_n = ck["n_classes"]
        base_params = ck["params"]
        base_model = ArcFaceModel(
            base_n, dim=c["dim"], layers=c["layers"], heads=c["heads"],
            ffn=c["ffn"], mfa_dim=c["mfa_dim"], emb_dim=c["emb_dim"],
        )
        base_embed = make_embed_fn(base_model)

        for ptag in args.enroll_pools:
            if ptag not in pools_cache:
                continue
            pool, ans_csv = pools_cache[ptag]
            n_cand = len(pool["cids"])
            print(f"\n=== Enrolling pool {ptag} ({n_cand} candidates, {args.enroll_steps} steps) ===", flush=True)
            gal_emb = np.array(base_embed(base_params, pool["gal"], flip_color=False), dtype=np.float32, copy=True)
            gal_emb /= np.linalg.norm(gal_emb, axis=1, keepdims=True).clip(1e-12)
            means = np.zeros((n_cand, gal_emb.shape[1]), dtype=np.float32)
            np.add.at(means, pool["gal_owner"], gal_emb)
            means /= np.linalg.norm(means, axis=1, keepdims=True).clip(1e-12)
            old_w = np.array(base_params["arcface_weight"], dtype=np.float32, copy=True)
            med_norm = float(np.median(np.linalg.norm(old_w, axis=1)))
            new_w = np.concatenate([old_w, means * med_norm], axis=0)

            enr_params = {k: v for k, v in base_params.items()}
            enr_params["arcface_weight"] = jnp.array(new_w, dtype=jnp.float32)
            enr_model = ArcFaceModel(
                base_n + n_cand, dim=c["dim"], layers=c["layers"], heads=c["heads"],
                ffn=c["ffn"], mfa_dim=c["mfa_dim"], emb_dim=c["emb_dim"],
            )
            sched = optax.warmup_constant_schedule(0.0, 1e-4, min(200, args.enroll_steps // 2))
            opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.01))
            opt_state = opt.init(enr_params)

            @jax.jit
            def enr_step(params, opt_state, moves, black, hd, feat, tgt, key):
                def loss_fn(p):
                    _, logits = enr_model.apply(
                        {"params": p}, moves, black, hd, feat, targets=tgt, train=True, rngs={"dropout": key}
                    )
                    return optax.softmax_cross_entropy_with_integer_labels(logits, tgt).mean()
                loss, grads = jax.value_and_grad(loss_fn)(params)
                updates, opt_state = opt.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)
                return params, opt_state, loss

            # Group gallery indices by owner
            by_owner = [np.flatnonzero(pool["gal_owner"] == i) for i in range(n_cand)]
            gal_moves = pool["gal"].moves.astype(np.int32)
            gal_b = pool["gal"].black
            gal_h = pool["gal"].handicap
            gal_f = i64_to_u32_pair(pool["gal"].features[:, :, 0])
            half = bs // 2
            erng = np.random.default_rng(args.seed + 999)
            t_e = time.time()
            for step in range(1, args.enroll_steps + 1):
                c_pick = erng.integers(0, n_cand, size=half)
                g_rows = np.array([erng.choice(by_owner[ci]) for ci in c_pick])
                t_rows = erng.integers(0, len(own_rows), size=bs - half)
                m = np.concatenate([gal_moves[g_rows], own_moves_np[t_rows].astype(np.int32)], axis=0)
                b = np.concatenate([gal_b[g_rows], own_b_np[t_rows]], axis=0)
                h = np.concatenate([gal_h[g_rows], own_h_np[t_rows]], axis=0)
                f = np.concatenate([gal_f[g_rows], own_f_u32[t_rows]], axis=0)
                y = np.concatenate([base_n + c_pick, own_tgt_np[t_rows]], axis=0).astype(np.int32)
                rng, sk = jax.random.split(rng)
                enr_params, opt_state, lv = enr_step(enr_params, opt_state, m, b, h, f, y, sk)
                if step % 100 == 0 or step == args.enroll_steps:
                    print(f"  enroll {ptag} step {step}/{args.enroll_steps} loss={float(lv):.4f} ({time.time()-t_e:.1f}s)", flush=True)

            enr_embed = make_embed_fn(enr_model)
            eval_save_pool(enr_embed, enr_params, pool, args.out_dir / "enrolled", f"{ptag}_enr", ans_csv)
            with open(args.out_dir / "enrolled" / f"mfa_{ptag}_enr.pkl", "wb") as f:
                pickle.dump({"cfg": c, "n_classes": base_n + n_cand, "params": jax.device_get(enr_params)}, f)
        return

    # ---- PRETRAIN OR ARCFACE STAGE -----------------------------------------
    n_epoch_games = len(own_rows) + (min(args.extra_per_epoch, len(extra_rows)) if extra_store is not None else 0)
    steps_per_epoch = n_epoch_games // bs
    total_steps = steps_per_epoch * args.epochs

    sched = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.lr,
        warmup_steps=args.warmup,
        decay_steps=max(total_steps, args.warmup + 1),
        end_value=args.lr * 0.02,
    )
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.01))

    if args.stage == "pretrain":
        model = PretrainModel(dim=args.dim, layers=args.layers, heads=args.heads, ffn=args.ffn)
        rng, init_k, drop_k = jax.random.split(rng, 3)
        params = model.init({"params": init_k, "dropout": drop_k}, dummy_m, dummy_b, dummy_b, dummy_f, train=False)["params"]
        if args.init_ckpt is not None:
            with open(args.init_ckpt, "rb") as f:
                ck = pickle.load(f)
            params = ck["params"]
            print(f"Resumed pretrain params from {args.init_ckpt}", flush=True)
        opt_state = opt.init(params)

        @jax.jit
        def train_step(params, opt_state, moves, black, hd, feat, key):
            def loss_fn(p):
                l1, l2 = model.apply({"params": p}, moves, black, hd, feat, train=True, rngs={"dropout": key})
                t1 = moves[:, 1:]
                ok1 = (t1 != PAD) & (moves[:, :-1] != PAD)
                ce1 = optax.softmax_cross_entropy_with_integer_labels(l1[:, :-1], jnp.minimum(t1, 360))
                loss1 = jnp.sum(ce1 * ok1) / jnp.maximum(jnp.sum(ok1), 1.0)

                t2 = moves[:, 2:]
                ok2 = (t2 != PAD) & (moves[:, :-2] != PAD)
                ce2 = optax.softmax_cross_entropy_with_integer_labels(l2[:, :-2], jnp.minimum(t2, 360))
                loss2 = jnp.sum(ce2 * ok2) / jnp.maximum(jnp.sum(ok2), 1.0)
                return loss1 + 0.5 * loss2, (loss1, loss2)

            (loss, (loss1, loss2)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
            updates, opt_state = opt.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return params, opt_state, loss, loss1, loss2

        @jax.jit
        def eval_hold(params, moves, black, hd, feat):
            l1, l2 = model.apply({"params": params}, moves, black, hd, feat, train=False)
            t1 = moves[:, 1:]
            ok1 = (t1 != PAD) & (moves[:, :-1] != PAD)
            c1 = jnp.sum((jnp.argmax(l1[:, :-1], axis=-1) == t1) & ok1)
            t2 = moves[:, 2:]
            ok2 = (t2 != PAD) & (moves[:, :-2] != PAD)
            c2 = jnp.sum((jnp.argmax(l2[:, :-2], axis=-1) == t2) & ok2)
            return c1, jnp.sum(ok1), c2, jnp.sum(ok2)

    else:  # arcface
        model = ArcFaceModel(
            n_classes, dim=args.dim, layers=args.layers, heads=args.heads,
            ffn=args.ffn, mfa_dim=args.mfa_dim, emb_dim=args.emb_dim,
        )
        rng, init_k, drop_k = jax.random.split(rng, 3)
        dummy_y = jnp.zeros((bs,), dtype=jnp.int32)
        params = model.init(
            {"params": init_k, "dropout": drop_k}, dummy_m, dummy_b, dummy_b, dummy_f, targets=dummy_y, train=False
        )["params"]
        if args.init_ckpt is not None:
            with open(args.init_ckpt, "rb") as f:
                ck = pickle.load(f)
            if "backbone" in ck["params"]:
                params = dict(params)
                params["backbone"] = ck["params"]["backbone"]
                print(f"Loaded pretrained backbone from {args.init_ckpt}", flush=True)
            else:
                raise ValueError("init_ckpt missing 'backbone'")
        opt_state = opt.init(params)
        embed_all = make_embed_fn(model)

        @jax.jit
        def train_step(params, opt_state, moves, black, hd, feat, tgt, key):
            def loss_fn(p):
                _, logits = model.apply(
                    {"params": p}, moves, black, hd, feat, targets=tgt, train=True, rngs={"dropout": key}
                )
                return optax.softmax_cross_entropy_with_integer_labels(logits, tgt).mean()

            loss, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_state = opt.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return params, opt_state, loss

    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"Params: {n_params/1e6:.2f}M | epoch games: {n_epoch_games} | steps/ep: {steps_per_epoch}", flush=True)

    t_start = time.time()
    n_own = len(own_rows)

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        if extra_store is not None:
            n_pick = min(args.extra_per_epoch, len(extra_rows))
            pick = np.sort(sub_rng.choice(len(extra_rows), n_pick, replace=False))
            chosen = extra_rows[pick]
            ep_moves = np.concatenate([own_moves_np, pack_moves(extra_store, chosen)], axis=0)
            ep_black = np.concatenate([own_b_np, eb_all[chosen]], axis=0)
            ep_hd = np.concatenate([own_h_np, eh_all[chosen]], axis=0)
            ep_tgt = np.concatenate([own_tgt_np, extra_targets[pick]], axis=0)
        else:
            pick = None
            ep_moves, ep_black, ep_hd, ep_tgt = own_moves_np, own_b_np, own_h_np, own_tgt_np

        perm = sub_rng.permutation(len(ep_moves))
        n_batches = len(perm) // bs
        running = 0.0
        for bi in range(n_batches):
            idx = perm[bi * bs : (bi + 1) * bs]
            m = ep_moves[idx].astype(np.int32)
            b = ep_black[idx]
            h = ep_hd[idx]
            f = np.empty((bs, MAX_MOVES, 2), dtype=np.uint32)
            is_own = idx < n_own
            if is_own.any():
                f[is_own] = own_f_u32[idx[is_own]]
            if (~is_own).any():
                f[~is_own] = ogs_f_u32[pick[idx[~is_own] - n_own]]
            rng, sk = jax.random.split(rng)
            if args.stage == "pretrain":
                params, opt_state, lv, l1v, l2v = train_step(params, opt_state, m, b, h, f, sk)
            else:
                y = ep_tgt[idx].astype(np.int32)
                params, opt_state, lv = train_step(params, opt_state, m, b, h, f, y, sk)

            if (bi + 1) % 500 == 0 or (bi + 1) == n_batches or bi == 2:
                lv_f = float(lv)
                running = lv_f if bi <= 2 else 0.9 * running + 0.1 * lv_f
                ips = (bi + 1) / max(time.time() - ep_t0, 1e-3)
                extra_s = f" l1={float(l1v):.3f} l2={float(l2v):.3f}" if args.stage == "pretrain" else ""
                print(f"ep {ep}/{args.epochs} step {bi+1}/{n_batches} loss={lv_f:.4f}{extra_s} {ips:.2f} it/s", flush=True)

            if args.max_hours is not None and (time.time() - t_start) / 3600.0 >= args.max_hours:
                print(f"Reached max_hours={args.max_hours}", flush=True)
                break

        if args.stage == "pretrain":
            c1 = t1 = c2 = t2 = 0
            for s0 in range(0, len(hold_moves_np), 256):
                s1 = min(s0 + 256, len(hold_moves_np))
                if s1 - s0 < 256:
                    continue
                r1, n1, r2, n2 = eval_hold(
                    params, hold_moves_np[s0:s1], hold_b_np[s0:s1], hold_h_np[s0:s1], hold_feats_np[s0:s1]
                )
                c1 += int(r1); t1 += int(n1); c2 += int(r2); t2 += int(n2)
            print(
                f"[ep {ep}] held-out 1-ply top1={c1/max(t1,1):.4f}  2-ply top1={c2/max(t2,1):.4f} ({(time.time()-ep_t0)/60:.1f}m)",
                flush=True,
            )
            with open(args.out_dir / "pretrain_latest.pkl", "wb") as f:
                pickle.dump({"cfg": cfg, "epoch": ep, "top1_1ply": c1 / max(t1, 1), "params": jax.device_get(params)}, f)
        else:
            # Holdout + val greedy
            hb = GameBatch(
                hold_moves_np.astype(np.int16),
                hold_b_np,
                hold_h_np,
                np.ascontiguousarray(hold_feats_np).view(np.int64).reshape(len(hold_moves_np), MAX_MOVES, 1),
            )
            he = np.array(embed_all(params, hb, flip_color=False), dtype=np.float32, copy=True)
            he /= np.linalg.norm(he, axis=1, keepdims=True).clip(1e-12)
            w_own = np.array(params["arcface_weight"][: len(train_players)], dtype=np.float32, copy=True)
            w_own /= np.linalg.norm(w_own, axis=1, keepdims=True).clip(1e-12)
            hacc = float(((he @ w_own.T).argmax(1) == hold_tgt_np).mean())
            print(f"[ep {ep}] holdout_top1={hacc:.4f} ({(time.time()-ep_t0)/60:.1f}m)", flush=True)
            if "val" in pools_cache:
                eval_save_pool(embed_all, params, pools_cache["val"][0], args.out_dir / "val_ep", f"ep{ep}", pools_cache["val"][1])
            with open(args.out_dir / "arcface_latest.pkl", "wb") as f:
                pickle.dump({"cfg": cfg, "n_classes": n_classes, "epoch": ep, "params": jax.device_get(params)}, f)

        if args.max_hours is not None and (time.time() - t_start) / 3600.0 >= args.max_hours:
            break

    # Final save & eval all pools
    final_path = args.out_dir / ("pretrain_final.pkl" if args.stage == "pretrain" else "arcface_final.pkl")
    with open(final_path, "wb") as f:
        pickle.dump({"cfg": cfg, "n_classes": n_classes, "params": jax.device_get(params)}, f)
    print(f"Saved {final_path}", flush=True)
    if args.stage == "arcface":
        for ptag, (pool, ans_csv) in pools_cache.items():
            eval_save_pool(embed_all, params, pool, args.out_dir, ptag, ans_csv)


if __name__ == "__main__":
    main()
