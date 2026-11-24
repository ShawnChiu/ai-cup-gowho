"""Reproducible Grand Final Ensemble Submission Builder & Auditor (Issue #190).

Implements the exact v2 big val -> blind test verified Grand Ensemble pipeline:
  1. Family 1 (S_seq): #170 4-way equal (B138 + B80_enr + B80all_enr + B90) or 3-slot,
     at exact calibrated cnn.std() scale.
  2. Family 2 (Plan C): 8L-320d Full-Board MFA-Conformer + ASP (v1, all12, or 0.8/0.2 blend),
     mixed with scale-preserving w_c = 0.65.
  3. Family 4 (Pairwise Rerankers):
       - rr78 + rr80 (fused z-mean, a = 0.25)
       - rr131 (a = 0.125)
       - Plan B Flash-SDPA Dual-Stream Reranker (25k, all8007, or 50/50 blend, a_b = 0.04)
  4. Family 5 (Opponent-Anchored Priors):
       - Multi-head RankPrior (w_rank = 0.5, alpha = 0.5)
       - Opponent Community Graph (w_comm = 0.2, min_conf = 0.9, tau = 0.5)
  5. Family 3 (Plan A1 KataGo HumanSL): Global SNR-WCCN/LDA (6,807 or 8,007) + Gallery-4V,
     w_A = 0.14.
  6. Backend Upgrades (#176 / B160):
       - 3-member PSDA (col_shrunk, EM, hub=0.5, 1:1:2 on B138 + B80_enr + Plan C, b_psda = 0.04)
       - #176 B1 Cross-Bucket Two-Slot Sinkhorn (t = 0.03, lam = 5.0, use_slack = True, bucket_cap = True)
       - Upgraded Top-5 Local LR (C = 0.03, weight = 0.5, features: [B138, B80_enr, colour, Plan C, Plan A1])
  7. Merge with untouched round-1 (pub_/priv_) rows & run full 1,600-row integrity audit.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pandas as pd
import torch
from scipy.special import gammaln, ive

ROOT = Path(os.environ.get("GOWHO_ROOT", r"D:\Project\ai-cup-gowho"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runs/b160_dualrerank_all8007/src"))

from gowho.ensemble import fuse_rerank, mix_rerank, top5_local_rerank
from gowho.matching import l2_normalize
from gowho.rankprior import (
    RankPriorModel,
    community_term,
    game_likelihood,
    load_head,
    opponent_class_probs,
    opponent_graph,
    rank_posteriors,
    rank_prior_term,
)

POOLS = ("pub2", "priv2")


def zmat(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / max(float(x.std()), 1e-12)


def match_scale(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return zmat(x) * float(ref.std()) + float(ref.mean())


def mix_ens_preserve_scale(ens_ref: np.ndarray, mfa: np.ndarray, w_c: float) -> np.ndarray:
    raw = (1.0 - w_c) * zmat(ens_ref) + w_c * zmat(mfa)
    return match_scale(raw, ens_ref)


def load_aligned_scores(path: Path, qids: np.ndarray, cids: np.ndarray, key: str = "scores") -> np.ndarray:
    f = np.load(path, allow_pickle=True)
    qk = "question_ids" if "question_ids" in f.files else "qids"
    ck = "candidate_ids" if "candidate_ids" in f.files else "cids"
    r = {q: i for i, q in enumerate(f[qk].astype(str))}
    k = {c: i for i, c in enumerate(f[ck].astype(str))}
    return np.asarray(f[key], dtype=np.float64)[np.ix_([r[q] for q in qids], [k[c] for c in cids])]


def fuse_rerank_union(mats: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    """Blend sparse reranker matrices even if their finite candidate masks differ slightly."""
    if len(mats) == 1:
        return mats[0]
    if weights is None:
        weights = [1.0 / len(mats)] * len(mats)
    if all(np.array_equal(np.isfinite(m), np.isfinite(mats[0])) for m in mats[1:]):
        if all(abs(w - weights[0]) < 1e-9 for w in weights):
            return fuse_rerank(mats)
    union = np.zeros_like(mats[0], dtype=bool)
    for m in mats:
        union |= np.isfinite(m)
    acc = np.zeros_like(mats[0], dtype=np.float64)
    for m, w in zip(mats, weights):
        fin = np.isfinite(m)
        z = (m - m[fin].mean()) / max(float(m[fin].std()), 1e-12)
        rmin = np.min(np.where(fin, z, np.inf), axis=1, keepdims=True)
        acc += w * np.where(fin, z, rmin)
    return np.where(union, acc, np.nan)


# ---------------------------------------------------------------------------
# Self-contained Exact PSDA (col_shrunk, EM, hub=0.5, identical to partA_psda.py)
# ---------------------------------------------------------------------------

def log_vmf_norm_const_inv(kappa, d: int = 256):
    nu = 0.5 * d - 1.0
    k = np.asarray(kappa, dtype=np.float64)
    out = np.empty_like(k, dtype=np.float64)
    small = k <= 20.0
    if np.any(small):
        ks = k[small]
        z = 0.25 * ks * ks
        term = np.ones_like(z)
        s = np.ones_like(z)
        for m in range(1, 40):
            term = term * z / (m * (nu + m))
            s = s + term
            if np.max(term) < 1e-16:
                break
        out[small] = -nu * math.log(2.0) - gammaln(nu + 1.0) + np.log(s)
    if np.any(~small):
        kl = k[~small]
        iv = ive(nu, kl)
        out[~small] = np.log(iv) + kl - nu * np.log(kl)
    return out


def vmf_kappa_mle(r_bar: float, d: int) -> float:
    r = float(np.clip(r_bar, 1e-6, 1.0 - 1e-6))
    k = r * (d - r * r) / (1.0 - r * r)
    for _ in range(3):
        eps = max(1e-4, 1e-5 * k)
        fp = (log_vmf_norm_const_inv(k + eps, d) - log_vmf_norm_const_inv(k - eps, d)) / (2 * eps)
        fpp = (
            log_vmf_norm_const_inv(k + eps, d)
            - 2.0 * log_vmf_norm_const_inv(k, d)
            + log_vmf_norm_const_inv(k - eps, d)
        ) / (eps * eps)
        if abs(fpp) < 1e-12:
            break
        k = max(1e-4, k - (fp - r) / fpp)
    return float(k)


def psda_llr_from_sums(s_q: np.ndarray, s_c: np.ndarray, b: float, w: float, mu0: np.ndarray) -> np.ndarray:
    d = s_q.shape[1]
    bmu = b * mu0
    vc = bmu[None, :] + w * s_c
    vq = bmu[None, :] + w * s_q
    n0 = float(np.linalg.norm(bmu))
    nc = np.linalg.norm(vc, axis=1)
    nq = np.linalg.norm(vq, axis=1)
    wsc = w * s_c
    wsc_sq = np.sum(wsc * wsc, axis=1)
    vq_sq = np.sum(vq * vq, axis=1)
    ncq = np.sqrt(np.maximum(0.0, vq_sq[:, None] + wsc_sq[None, :] + 2.0 * (vq @ wsc.T)))
    return (
        log_vmf_norm_const_inv(ncq, d)
        + float(log_vmf_norm_const_inv(n0, d))
        - log_vmf_norm_const_inv(nc, d)[None, :]
        - log_vmf_norm_const_inv(nq, d)[:, None]
    )


def psda_col_shrunk_em(emb: dict, shrink: float = 10.0, hub_weight: float = 0.5, hub_k: int = 30) -> np.ndarray:
    G = l2_normalize(emb["fwd_gal"].astype(np.float64))
    Q = l2_normalize(emb["fwd_q"].astype(np.float64))
    owner = emb["gal_owner"]
    gb = np.asarray(emb["gal_black"], bool)
    qq = emb["q_question"]
    qb = np.asarray(emb["q_black"], bool)
    n_cand = len(emb["cids"])
    n_q = len(emb["qids"])
    d = G.shape[1]

    sums = np.zeros((n_cand, d), dtype=np.float64)
    np.add.at(sums, owner, G)
    protos = l2_normalize(sums)
    mean_proto = protos.mean(axis=0)
    r_b = float(np.linalg.norm(mean_proto))
    mu0 = mean_proto / max(r_b, 1e-12)
    b_em = max(vmf_kappa_mle(r_b, d) if r_b > 1e-4 else 0.0, 1.0)
    loo_dir = l2_normalize(sums[owner] - G)
    w_em = vmf_kappa_mle(float(np.mean(np.sum(G * loo_dir, axis=1))), d)
    for _ in range(10):
        eta = b_em * mu0[None, :] + w_em * sums
        eta_norm = np.linalg.norm(eta, axis=1, keepdims=True)
        eps = np.maximum(1e-4, 1e-5 * eta_norm)
        Ad = (log_vmf_norm_const_inv(eta_norm + eps, d) - log_vmf_norm_const_inv(eta_norm - eps, d)) / (2 * eps)
        Ez = Ad * (eta / np.maximum(eta_norm, 1e-12))
        Ez_mean = Ez.mean(axis=0)
        rb_em = float(np.linalg.norm(Ez_mean))
        mu0 = Ez_mean / max(rb_em, 1e-12)
        b_em = vmf_kappa_mle(rb_em, d) if rb_em > 1e-4 else 0.0
        w_em = vmf_kappa_mle(float(np.sum(sums * Ez) / len(G)), d)

    cnt_all = np.bincount(owner, minlength=n_cand).astype(np.float64)
    mean_all = sums / cnt_all[:, None]
    s_c_col = np.zeros((2, n_cand, d), dtype=np.float64)
    for side, mask in enumerate((gb, ~gb)):
        sc_raw = np.zeros((n_cand, d), dtype=np.float64)
        np.add.at(sc_raw, owner[mask], G[mask])
        nc_side = np.bincount(owner[mask], minlength=n_cand).astype(np.float64)
        s_c_col[side] = (cnt_all / (nc_side + shrink))[:, None] * (sc_raw + shrink * mean_all)

    s_qb = np.zeros((n_q, d), dtype=np.float64)
    s_qw = np.zeros((n_q, d), dtype=np.float64)
    np.add.at(s_qb, qq[qb], Q[qb])
    np.add.at(s_qw, qq[~qb], Q[~qb])
    S = psda_llr_from_sums(s_qb, s_c_col[0], b_em, w_em, mu0) + psda_llr_from_sums(s_qw, s_c_col[1], b_em, w_em, mu0)

    nq_counts = np.bincount(qq, minlength=n_q).astype(np.float64)
    H = np.empty((len(G), n_cand), dtype=np.float64)
    H[gb] = psda_llr_from_sums(G[gb], s_c_col[0], b_em, w_em, mu0)
    H[~gb] = psda_llr_from_sums(G[~gb], s_c_col[1], b_em, w_em, mu0)
    H[np.arange(len(G)), owner] = -np.inf
    hub = np.partition(H, -hub_k, axis=0)[-hub_k:].mean(axis=0)
    return S - hub_weight * nq_counts[:, None] * hub[None, :]


# ---------------------------------------------------------------------------
# Self-contained #176 B1 Cross-Bucket Two-Slot Sinkhorn (exact partB_xtrans.py)
# ---------------------------------------------------------------------------

def _lse(x: np.ndarray, axis: int, keepdims: bool = False) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def sinkhorn_bucket_two_slot(
    S: np.ndarray,
    nq_sub: np.ndarray,
    t: float = 0.03,
    lam: float = 5.0,
    iters: int = 300,
    use_slack: bool = True,
    bucket_cap: bool = True,
) -> tuple[np.ndarray, dict]:
    n, c = S.shape
    L0 = S / t
    row_shift = _lse(L0, axis=1, keepdims=True) + np.logaddexp(0.0, -lam)
    L_mat = L0 - row_shift
    buckets = sorted(set(int(x) for x in nq_sub))
    nb = len(buckets)
    b_map = {k: idx for idx, k in enumerate(buckets)}
    b_idx = np.array([b_map[int(x)] for x in nq_sub], dtype=np.int64)
    bucket_rows = [np.flatnonzero(b_idx == b) for b in range(nb)]
    u = np.zeros(n, dtype=np.float64)
    u_slack = 0.0
    v0 = np.zeros(c, dtype=np.float64)
    v1 = np.zeros(c, dtype=np.float64)
    v_eff = np.logaddexp(v0, v1 - lam)
    w = np.zeros((nb, c), dtype=np.float64)
    log_slack_mass = math.log(2 * c - n)
    for _ in range(iters):
        u = -_lse(L_mat + w[b_idx] + v_eff[None, :], axis=1)
        if use_slack:
            u_slack = log_slack_mass - np.logaddexp(_lse(v0, axis=0), _lse(v1, axis=0))
        b_base = np.vstack([_lse(L_mat[r] + u[r, None], axis=0) for r in bucket_rows])
        q_col = _lse(b_base + w, axis=0)
        if use_slack:
            v0 = -np.logaddexp(q_col, u_slack)
            v1 = -np.logaddexp(q_col - lam, u_slack)
        else:
            v0 = np.minimum(0.0, -q_col)
            v1 = np.minimum(0.0, -(q_col - lam))
        v_eff = np.logaddexp(v0, v1 - lam)
        if bucket_cap:
            w = np.minimum(0.0, -(b_base + v_eff[None, :]))
    logP_tot = L_mat + u[:, None] + w[b_idx] + v_eff[None, :]
    P_tot = np.exp(logP_tot)
    P0 = np.exp(L_mat + u[:, None] + w[b_idx] + v0[None, :])
    P1 = np.exp(L_mat - lam + u[:, None] + w[b_idx] + v1[None, :])
    info = dict(
        buckets={int(buckets[b]): len(bucket_rows[b]) for b in range(nb)},
        row_err=float(np.max(np.abs(P_tot.sum(axis=1) - 1.0))),
        g_col_max=float(max(np.max(P0.sum(axis=0)), np.max(P1.sum(axis=0)))),
        b_col_max=float(max(np.max(P_tot[bucket_rows[b]].sum(axis=0)) for b in range(nb))),
    )
    return logP_tot, info


# ---------------------------------------------------------------------------
# Multi-head Opponent RankPrior + Community
# ---------------------------------------------------------------------------

def build_opp_resources():
    model = RankPriorModel.load(ROOT / "runs/b126_opprank/rank_prior.npz")
    meta = pd.read_parquet(ROOT / "data/processed/train/meta.parquet")
    spl = pd.read_csv(ROOT / "data/interim/splits_v2.csv").set_index("player_idx").sort_index()
    old_idx = np.flatnonzero(spl.split.to_numpy() == "train")
    rank_all = meta.groupby("player_idx")["rank_idx"].first().sort_index().to_numpy()
    assert len(rank_all) == 8007 and len(old_idx) == len(model.class_rank) == 6807
    onehot8 = np.eye(model.n_ranks)[rank_all]

    # 6807-class opponent community graph (identical to cli.py / sub137_on.py)
    classes = np.full(int(meta["player_idx"].max()) + 1, -1, dtype=np.int64)
    classes[old_idx] = np.arange(len(old_idx))
    h = np.load(ROOT / "runs/b120_opplabel/heads.npz")
    graph = opponent_graph(
        classes[meta["player_idx"].to_numpy()[h["a_opp_rows"]]],
        h["a_opp"][1].astype(np.int64),
        h["a_opp"][0],
        len(old_idx),
        min_confidence=0.9,
    )
    return dict(model=model, old_idx=old_idx, onehot8=onehot8, graph=graph)


def load_opp_head_and_emb(name: str, pool: str, res: dict) -> tuple[np.ndarray, dict, int]:
    """Returns (W_normalized, emb_dict, n_classes)."""
    if name == "b63c":
        return res["model"].head, dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b63c_{pool}.npz", allow_pickle=True)), 6807
    if name == "b80raw":
        W = load_head(ROOT / "runs/moveseq_nextmove_hd1/final.pt", 6807)
        return W, dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b80raw_{pool}.npz", allow_pickle=True)), 6807
    if name == "b80all":
        W = load_head(ROOT / "runs/moveseq_nextmove_hd1all/final.pt", 8007)
        return W, dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b80all_{pool}.npz", allow_pickle=True)), 8007
    if name == "b63call24":
        W = load_head(ROOT / "runs/moveseq_b63call24/final.pt", 8007)
        return W, dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b63call24_{pool}.npz", allow_pickle=True)), 8007
    if name == "mfav1":
        W = np.load(ROOT / "runs/c1_mfaconformer/out_v1/arcface/head_6807.npy").astype(np.float32)
        return W, dict(np.load(ROOT / f"runs/c1_mfaconformer/out_v1/arcface/eval_mfa_{pool}.npz", allow_pickle=True)), 6807
    if name == "mfa_all12":
        hp = ROOT / "runs/c1_mfaconformer/out_all12/arcface/head_8007.npy"
        if hp.exists():
            W = np.load(hp).astype(np.float32)
        else:
            import pickle
            ck = pickle.load(open(ROOT / "runs/c1_mfaconformer/out_all12/arcface/arcface_final.pkl", "rb"))
            W = np.array(ck["params"]["arcface_weight"][:8007], dtype=np.float32, copy=True)
            W /= np.linalg.norm(W, axis=1, keepdims=True)
        return W, dict(np.load(ROOT / f"runs/c1_mfaconformer/out_all12/arcface/eval_mfa_{pool}.npz", allow_pickle=True)), 8007
    raise ValueError(f"Unknown opp head: {name}")


def compute_rank_and_comm(pool: str, head_names: list[str], qids: np.ndarray, cids: np.ndarray, res: dict):
    model = res["model"]
    old_idx = res["old_idx"]
    onehot8 = res["onehot8"]
    loaded = [(nm, *load_opp_head_and_emb(nm, pool, res)) for nm in head_names]
    ref_e = loaded[0][2]
    for nm, _, e, _ in loaded[1:]:
        for k in ("qids", "cids", "gal_owner", "gal_black", "gal_hd1", "q_question", "q_black", "q_hd1"):
            assert np.array_equal(e[k], ref_e[k]), (pool, nm, k)

    n_q, n_c = len(ref_e["qids"]), len(ref_e["cids"])

    def probs_8007(side: str):
        acc = np.zeros((len(ref_e[side]), 8007), dtype=np.float64)
        for nm, W, e, ncls in loaded:
            p = opponent_class_probs(e[side].astype(np.float32), W, scale=model.scale)
            if ncls == 8007:
                acc += p
            else:
                acc[:, old_idx] += p
        return acc / len(loaded)

    p_gal8, p_q8 = probs_8007("opp_gal"), probs_8007("opp_q")
    lik_gal = game_likelihood(p_gal8 @ onehot8, ref_e["gal_hd1"], ref_e["gal_black"], model.kernel)
    lik_q = game_likelihood(p_q8 @ onehot8, ref_e["q_hd1"], ref_e["q_black"], model.kernel)
    P_c = rank_posteriors(lik_gal, ref_e["gal_owner"], n_c, alpha=0.5)
    P_q = rank_posteriors(lik_q, ref_e["q_question"], n_q, alpha=0.5)
    rank = rank_prior_term(P_q, P_c)

    # Community graph is 6,807-class: average the 6,807-class heads (matching sub137_on.py & eval_plan_c_and_grand.py!)
    heads_6807 = [(nm, W, e) for nm, W, e, ncls in loaded if ncls == 6807]
    assert heads_6807, "Need at least one 6807-class head for community graph"
    p_gal6 = sum(opponent_class_probs(e["opp_gal"].astype(np.float32), W, scale=model.scale) for _, W, e in heads_6807) / len(heads_6807)
    p_q6 = sum(opponent_class_probs(e["opp_q"].astype(np.float32), W, scale=model.scale) for _, W, e in heads_6807) / len(heads_6807)
    comm, comm_cov = community_term(p_gal6, p_q6, ref_e["gal_owner"], ref_e["q_question"], res["graph"], n_c, n_q, threshold=0.5)

    # Align to target (qids, cids)
    eq, ec = ref_e["qids"].astype(str), ref_e["cids"].astype(str)
    q_pos = {q: i for i, q in enumerate(eq)}
    c_pos = {c: i for i, c in enumerate(ec)}
    at = np.ix_([q_pos[q] for q in qids], [c_pos[c] for c in cids])
    return rank[at], comm[at], float(comm_cov)


def build_pool(pool: str, args, opp_res: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    t0 = time.time()
    # Reference order & calibrated scale from desktop B138 #170 4-way S_seq
    ref_npz = np.load(ROOT / f"runs/b138_ep24/sub/ens_final_{pool}.npz", allow_pickle=True)
    qids = ref_npz["question_ids"].astype(str)
    cids = ref_npz["candidate_ids"].astype(str)
    S_ref4 = ref_npz["scores"].astype(np.float64)

    if args.family1 == "4way":
        S_seq = S_ref4
    elif args.family1 == "3slot":
        s63 = load_aligned_scores(ROOT / f"runs/moveseq_b63call24/scores_{pool}.npz", qids, cids)
        s80 = load_aligned_scores(ROOT / f"runs/b80_hd1_{pool}_s300/scores_{pool}.npz", qids, cids)
        s80a = load_aligned_scores(ROOT / f"runs/b14b_b80all_{pool}_s300/scores_{pool}.npz", qids, cids)
        s90 = load_aligned_scores(ROOT / f"runs/moveseq_b90_wpool/scores_{pool}.npz", qids, cids)
        S_3 = (s63 + 0.5 * (s80 + s80a) + s90) / 3.0
        S_seq = match_scale(S_3, S_ref4)
    else:
        raise ValueError(args.family1)

    # Family 2: Plan C (Stage-3 enrolled)
    c_v1_dir = ROOT / "runs/c1_mfaconformer/out_v1/arcface/enrolled"
    c_all_dir = ROOT / "runs/c1_mfaconformer/out_all12/arcface/enrolled"
    if args.plan_c == "v1":
        S_c = load_aligned_scores(c_v1_dir / f"scores_{pool}_enr.npz", qids, cids)
        emb_c_list = [(1.0, dict(np.load(c_v1_dir / f"eval_mfa_{pool}_enr.npz", allow_pickle=True)))]
    elif args.plan_c == "all12":
        S_c = load_aligned_scores(c_all_dir / f"scores_{pool}_enr.npz", qids, cids)
        emb_c_list = [(1.0, dict(np.load(c_all_dir / f"eval_mfa_{pool}_enr.npz", allow_pickle=True)))]
    elif args.plan_c == "blend8020":
        sc_all = load_aligned_scores(c_all_dir / f"scores_{pool}_enr.npz", qids, cids)
        sc_v1 = load_aligned_scores(c_v1_dir / f"scores_{pool}_enr.npz", qids, cids)
        S_c = 0.8 * zmat(sc_all) + 0.2 * zmat(sc_v1)
        emb_c_list = [
            (0.8, dict(np.load(c_all_dir / f"eval_mfa_{pool}_enr.npz", allow_pickle=True))),
            (0.2, dict(np.load(c_v1_dir / f"eval_mfa_{pool}_enr.npz", allow_pickle=True))),
        ]
    else:
        raise ValueError(args.plan_c)

    ens_c = mix_ens_preserve_scale(S_seq, S_c, args.w_c)

    # Family 4: Pairwise Rerankers
    rr78 = load_aligned_scores(ROOT / f"runs/b138_ep24/sub/rr78_{pool}.npz", qids, cids)
    rr80 = load_aligned_scores(ROOT / f"runs/b138_ep24/sub/rr80_{pool}.npz", qids, cids)
    rr131 = load_aligned_scores(ROOT / f"runs/b138_ep24/sub/rr131_{pool}.npz", qids, cids)
    F = mix_rerank(ens_c, fuse_rerank([rr78, rr80]), 0.25)
    F = mix_rerank(F, rr131, 0.125)

    if args.plan_b == "25k":
        p_b25 = Path(args.plan_b_25k_dir) / f"dualrr_{pool}.npz"
        rr_b = load_aligned_scores(p_b25, qids, cids)
        F = mix_rerank(F, rr_b, args.a_b)
    elif args.plan_b == "all8007":
        p_ball = Path(args.plan_b_all_dir) / f"dualrr_{pool}.npz"
        rr_b = load_aligned_scores(p_ball, qids, cids)
        F = mix_rerank(F, rr_b, args.a_b)
    elif args.plan_b == "blend5050":
        rr_25 = load_aligned_scores(Path(args.plan_b_25k_dir) / f"dualrr_{pool}.npz", qids, cids)
        rr_all = load_aligned_scores(Path(args.plan_b_all_dir) / f"dualrr_{pool}.npz", qids, cids)
        rr_b = fuse_rerank_union([rr_25, rr_all], [0.5, 0.5])
        F = mix_rerank(F, rr_b, args.a_b)
    elif args.plan_b == "none":
        pass
    else:
        raise ValueError(args.plan_b)

    # Family 5: Opponent RankPrior + Community
    head_names = [x.strip() for x in args.opp_heads.split(",") if x.strip()]
    rank, comm, comm_cov = compute_rank_and_comm(pool, head_names, qids, cids, opp_res)
    sd_F = F.std()
    S = F + 0.5 * sd_F * rank + 0.2 * sd_F * comm

    # Family 3: Plan A1 (KataGo HumanSL)
    a_all_f = np.load(ROOT / f"runs/a1_humansl/scores_humansl_all8007_{pool}.npz", allow_pickle=True)
    if args.plan_a == "8007":
        sc_A = load_aligned_scores(ROOT / f"runs/a1_humansl/scores_humansl_all8007_{pool}.npz", qids, cids, "scores")
        a_lr_f = a_all_f
    elif args.plan_a == "6807":
        sc_glda6 = load_aligned_scores(ROOT / f"runs/a1_humansl/scores_humansl_sup_tr_{pool}.npz", qids, cids, "scores_lda")
        sc_gal4 = load_aligned_scores(ROOT / f"runs/a1_humansl/scores_humansl_all8007_{pool}.npz", qids, cids, "scores_gal4")
        sc_A = zmat(0.6 * zmat(sc_glda6) + 0.4 * zmat(sc_gal4))
        a_lr_f = np.load(ROOT / f"runs/a1_humansl/scores_humansl_sup_tr_{pool}.npz", allow_pickle=True)
    else:
        raise ValueError(args.plan_a)
    S = S + args.w_a * S.std() * zmat(sc_A)

    # Backend Upgrade 1: 3-member PSDA (1:1:2 on B138 + B80_enr + Plan C)
    emb_b63 = dict(np.load(ROOT / f"runs/b138_ep24/sub/games_b63call24_{pool}.npz", allow_pickle=True))
    emb_b80 = dict(np.load(ROOT / f"runs/b104_pipeline/games_b80enr_{pool}.npz", allow_pickle=True))
    for nm, e in [("b63call24", emb_b63), ("b80enr", emb_b80)] + [(f"c_{i}", x[1]) for i, x in enumerate(emb_c_list)]:
        for k in ("qids", "cids", "gal_owner", "gal_black", "q_question", "q_black"):
            assert np.array_equal(e[k], emb_b63[k]), (pool, nm, k)

    def align_from_emb(mat: np.ndarray, e: dict) -> np.ndarray:
        eq, ec = e["qids"].astype(str), e["cids"].astype(str)
        qp = {q: i for i, q in enumerate(eq)}
        cp = {c: i for i, c in enumerate(ec)}
        return mat[np.ix_([qp[q] for q in qids], [cp[c] for c in cids])]

    if args.b_psda > 0:
        p1 = align_from_emb(psda_col_shrunk_em(emb_b63), emb_b63)
        p2 = align_from_emb(psda_col_shrunk_em(emb_b80), emb_b80)
        p3 = sum(w * (align_from_emb(psda_col_shrunk_em(ec), ec) / align_from_emb(psda_col_shrunk_em(ec), ec).std()) for w, ec in emb_c_list)
        psda_3 = (p1 / p1.std() + p2 / p2.std() + 2.0 * (p3 / p3.std())) / 4.0
        S = mix_rerank(S, psda_3, args.b_psda)

    # Backend Upgrade 2: #176 B1 Cross-Bucket Two-Slot Sinkhorn (t=0.03, lam=5.0, use_slack=True)
    # Map nq from emb_b63 into qids order
    eq = emb_b63["qids"].astype(str)
    nq_e = np.bincount(emb_b63["q_question"], minlength=len(eq))
    q_pos_e = {q: i for i, q in enumerate(eq)}
    nq = np.array([nq_e[q_pos_e[q]] for q in qids], dtype=np.int64)
    assert sorted(set(int(x) for x in nq)) == [1, 2, 3, 5], set(nq)
    P_log, sh_info = sinkhorn_bucket_two_slot(S, nq, t=0.03, lam=5.0, iters=300, use_slack=True, bucket_cap=True)
    assert sh_info["row_err"] < 5e-3 and sh_info["b_col_max"] <= 1.0 + 1e-4 and sh_info["g_col_max"] <= 1.0 + 1e-3, sh_info

    # Backend Upgrade 3: Upgraded Top-5 Local LR (C=0.03, weight=0.5, [B138, B80_enr, colour, Plan C, Plan A1])
    # Reorder P_log into emb_b63 (e_qids, e_cids) order for exact game-index alignment
    e_qids, e_cids = emb_b63["qids"].astype(str), emb_b63["cids"].astype(str)
    q_pos = {q: i for i, q in enumerate(qids)}
    c_pos = {c: i for i, c in enumerate(cids)}
    P_e = P_log[np.ix_([q_pos[q] for q in e_qids], [c_pos[c] for c in e_cids])]

    # Verify Plan A1 game order matches emb_b63!
    emb_a_raw = np.load(ROOT / f"runs/a1_humansl/humansl_emb_{pool}.npz", allow_pickle=True)
    for k in ("qids", "cids", "gal_owner", "gal_black", "q_question", "q_black"):
        assert np.array_equal(emb_a_raw[k], emb_b63[k]), (pool, "Plan A1", k)

    # Concatenate L2-normalized features matching eval_grand_upgrades.py (LR+CA):
    # [l2(B138), l2(B80_enr), black, l2(Plan C), l2(Plan A1 gal_lda)]
    # Note: if Plan C is blend8020, use primary (all12) or concat both; we normalize each block to unit L2!
    g_parts = [
        l2_normalize(emb_b63["fwd_gal"].astype(np.float64)),
        l2_normalize(emb_b80["fwd_gal"].astype(np.float64)),
        emb_b63["gal_black"].astype(np.float64)[:, None],
    ]
    q_parts = [
        l2_normalize(emb_b63["fwd_q"].astype(np.float64)),
        l2_normalize(emb_b80["fwd_q"].astype(np.float64)),
        emb_b63["q_black"].astype(np.float64)[:, None],
    ]
    for _, ec in emb_c_list:
        g_parts.append(l2_normalize(ec["fwd_gal"].astype(np.float64)))
        q_parts.append(l2_normalize(ec["fwd_q"].astype(np.float64)))
    g_parts.append(l2_normalize(a_lr_f["gal_lda"].astype(np.float64)))
    q_parts.append(l2_normalize(a_lr_f["q_lda"].astype(np.float64)))

    G_feat = np.hstack(g_parts)
    Q_feat = np.hstack(q_parts)
    order_e = top5_local_rerank(
        P_e,
        G_feat,
        emb_b63["gal_owner"],
        Q_feat,
        emb_b63["q_question"],
        weight=0.5,
        c=0.03,
        max_iter=300,
    )
    top5_ids = e_cids[order_e]
    # Re-align top5_ids back to qids order if needed
    top5_pre_lr = e_cids[np.argsort(-P_e, axis=1, kind="stable")[:, :5]]
    lr_top1_changed = int((top5_ids[:, 0] != top5_pre_lr[:, 0]).sum())

    meta = dict(
        pool=pool,
        S_std=float(S.std()),
        S_mean=float(S.mean()),
        comm_cov=comm_cov,
        sinkhorn=sh_info,
        lr_feat_dim=int(G_feat.shape[1]),
        lr_top1_changed=lr_top1_changed,
        elapsed_sec=round(time.time() - t0, 1),
    )
    print(
        f"[{pool}] built in {meta['elapsed_sec']}s | S_std={meta['S_std']:.5f} | comm_cov={comm_cov:.3f} | "
        f"B1 row_err={sh_info['row_err']:.2e} b_col_max={sh_info['b_col_max']:.4f} | "
        f"LR dim={meta['lr_feat_dim']} top1_changed={lr_top1_changed}/400",
        flush=True,
    )
    return S, P_log, e_qids, top5_ids, meta


def audit_csv(out_csv: Path, base_csv: Path, extra_refs: list[Path]) -> dict:
    sub = pd.read_csv(out_csv, dtype=str)
    base = pd.read_csv(base_csv, dtype=str)
    assert list(sub.columns) == ["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"], sub.columns
    assert len(sub) == 1600, len(sub)
    assert (sub["question_id"].to_numpy() == base["question_id"].to_numpy()).all(), "question_id order mismatch!"
    assert not sub.isna().any().any(), "NaN found!"

    cols = ["top_1", "top_2", "top_3", "top_4", "top_5"]
    # 1. Every row has 5 unique candidates + valid prefix matching split
    for idx, row in sub.iterrows():
        qid = row["question_id"]
        vals = [row[c] for c in cols]
        assert len(set(vals)) == 5, f"Duplicate candidate in {qid}: {vals}"
        prefix = qid.split("_")[0] + "_p_"
        assert all(v.startswith(prefix) for v in vals), f"Wrong prefix in {qid}: {vals}"

    # 2. Round-1 (pub_ / priv_) 100% identical to base
    r1_mask = sub["question_id"].str.startswith(("pub_", "priv_"))
    assert int(r1_mask.sum()) == 800, int(r1_mask.sum())
    assert (sub.loc[r1_mask, cols].to_numpy() == base.loc[r1_mask, cols].to_numpy()).all(), "Round-1 rows modified!"

    # 3. Pool-level candidate frequency & diff diagnostics
    report = dict(n_rows=len(sub), r1_identical=True, pools={}, vs_refs={})
    for pool in POOLS:
        m = sub["question_id"].str.startswith(pool + "_")
        sp = sub.loc[m, cols]
        bp = base.loc[m, cols]
        vc = sp["top_1"].value_counts()
        top1_diff = int((sp["top_1"].to_numpy() != bp["top_1"].to_numpy()).sum())
        top5_set_diff = int(sum(set(a) != set(b) for a, b in zip(sp.to_numpy(), bp.to_numpy())))
        report["pools"][pool] = dict(
            n_q=int(m.sum()),
            unique_top1=int(len(vc)),
            max_top1_freq=int(vc.max()),
            n_top1_ge2=int((vc >= 2).sum()),
            n_top1_ge3=int((vc >= 3).sum()),
            top1_diff_vs_base=top1_diff,
            top1_diff_rate=round(top1_diff / int(m.sum()), 4),
            top5_set_diff_vs_base=top5_set_diff,
        )
        print(
            f"[AUDIT {pool}] n={int(m.sum())} | unique_top1={len(vc)} max_freq={int(vc.max())} "
            f"(>=2: {int((vc >= 2).sum())}, >=3: {int((vc >= 3).sum())}) | "
            f"vs base top1_diff={top1_diff}/400 ({100*top1_diff/400:.1f}%) top5_set_diff={top5_set_diff}/400",
            flush=True,
        )
        assert int(vc.max()) <= 3, f"Single candidate appeared {int(vc.max())} times in {pool}!"

    for ref_p in extra_refs:
        if not ref_p.exists():
            continue
        rf = pd.read_csv(ref_p, dtype=str).set_index("question_id").loc[sub["question_id"]]
        d = {}
        for pool in POOLS:
            m = sub["question_id"].str.startswith(pool + "_").to_numpy()
            t1 = int((sub.loc[m, "top_1"].to_numpy() != rf.loc[m, "top_1"].to_numpy()).sum())
            d[pool] = dict(top1_diff=t1, rate=round(t1 / 400.0, 4))
        report["vs_refs"][ref_p.name] = d
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="Run tag (e.g. tier1_backup or tier2_final)")
    ap.add_argument("--family1", default="4way", choices=["4way", "3slot"])
    ap.add_argument("--plan-c", default="v1", choices=["v1", "all12", "blend8020"])
    ap.add_argument("--plan-b", default="25k", choices=["25k", "all8007", "blend5050", "none"])
    ap.add_argument("--plan-b-25k-dir", default=str(ROOT / "runs/b160_dualrerank_25k"))
    ap.add_argument("--plan-b-all-dir", default=str(ROOT / "runs/b160_dualrerank_all8007"))
    ap.add_argument("--plan-a", default="6807", choices=["6807", "8007"])
    ap.add_argument("--opp-heads", default="b63c,b80raw,b80all")
    ap.add_argument("--w-c", type=float, default=0.65)
    ap.add_argument("--w-a", type=float, default=0.14)
    ap.add_argument("--a-b", type=float, default=0.04)
    ap.add_argument("--b-psda", type=float, default=0.04)
    ap.add_argument(
        "--base-csv",
        default=str(ROOT / "runs/submissions/20261124_v2_bundle5_b138ep24_b80allenr4th_opprank3h_twoslot003l5_postLR05_oldB82w10.csv"),
    )
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    print(f"=== Building Grand Submission [{args.tag}] ===", flush=True)
    print(json.dumps(vars(args), indent=2), flush=True)

    opp_res = build_opp_resources()
    base_csv = Path(args.base_csv)
    sub = pd.read_csv(base_csv, dtype=str).set_index("question_id")
    cols = list(sub.columns)
    assert cols == ["top_1", "top_2", "top_3", "top_4", "top_5"], cols

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    save_dir = ROOT / "runs/final_grand" / args.tag
    save_dir.mkdir(parents=True, exist_ok=True)

    pool_metas = {}
    for pool in POOLS:
        S, P_log, e_qids, top5_ids, meta = build_pool(pool, args, opp_res)
        pool_metas[pool] = meta
        sub.loc[e_qids, cols] = top5_ids
        ref_npz = np.load(ROOT / f"runs/b138_ep24/sub/ens_final_{pool}.npz", allow_pickle=True)
        np.savez(
            save_dir / f"S_grand_{pool}.npz",
            scores=S.astype(np.float32),
            post_log=P_log.astype(np.float32),
            question_ids=ref_npz["question_ids"].astype(str),
            candidate_ids=ref_npz["candidate_ids"].astype(str),
        )

    sub.reset_index().to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv}", flush=True)

    extra_refs = [
        ROOT / "runs/b138_ep24/sub137/ensemble_b137.csv",
        ROOT / "runs/b137_opp8007/20261123_v2_seqonly_bundle5_opprank3h_oldB82w10.csv",
    ]
    audit = audit_csv(out_csv, base_csv, extra_refs)
    summary = dict(config=vars(args), pools=pool_metas, audit=audit)
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved audit summary to {save_dir / 'summary.json'} — ALL CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
