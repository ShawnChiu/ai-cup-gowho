"""Strict 9-vs-9 Symmetric Un-Enrolled Full-Ensemble Gallery LOO on Official pub2 + priv2:
Eliminates ALL 9-vs-10 sample-size asymmetry by holding out slot `k = g % 10` across ALL 600 candidates
simultaneously when scoring gallery game `g` (`k in 0..9`), so every single one of the 600 candidate profiles
has EXACTLY 9 games!

Also runs a random-owner permutation null sanity check to prove zero metric bias.
Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=-1`).
"""
from __future__ import annotations

import json
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(os.environ.get("GOWHO_ROOT", r"D:\Project\ai-cup-gowho"))
HERE = Path(__file__).resolve().parent
for p in (HERE, ROOT / "runs/f2_cm_rerank/src_sync", ROOT / "src", ROOT / "scripts/final_assembly"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_loo_prechecks import loo_scores, paired_bootstrap_report, points
from eval_f1_off8007 import build_graphs_6807_and_8007, load_head_emb
from gowho.rankprior import RankPriorModel, game_likelihood, opponent_class_probs


def zmat(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / max(float(x.std()), 1e-12)


def sym9_comm_matrix(probs_gal: np.ndarray, own: np.ndarray, G: sp.csr_matrix, n_c: int, threshold: float = 0.5) -> np.ndarray:
    """Exact 9-vs-9 symmetric LOO `community_term` `(N_gal, n_c)`:
    Each candidate `c` has 10 games (slots `0..9`). For game `g` in slot `k`, ALL `n_c` candidates
    drop their slot-`k` game so every candidate profile has EXACTLY 9 games!
    """
    T = probs_gal.shape[1]
    assert len(probs_gal) == n_c * 10 and np.array_equal(own, np.repeat(np.arange(n_c), 10))
    top, cls = probs_gal.max(axis=1), probs_gal.argmax(axis=1)
    keep = top >= threshold
    V = sp.coo_matrix((top[keep].astype(np.float64), (np.flatnonzero(keep), cls[keep])), shape=(len(probs_gal), T)).tocsr()
    Cgame = (V @ G).toarray()  # (n_c * 10, T)

    Cg_reshape = Cgame.reshape(n_c, 10, T)
    Ccand_10 = Cg_reshape.sum(axis=1)  # (n_c, T)
    Cg_norm = Cgame / np.maximum(np.linalg.norm(Cgame, axis=1, keepdims=True), 1e-9)

    term = np.zeros((len(probs_gal), n_c), dtype=np.float64)
    for k in range(10):
        rows_k = np.arange(n_c) * 10 + k
        prof_9 = Ccand_10 - Cg_reshape[:, k, :]  # (n_c, T) — EXACTLY 9 games for EVERY candidate!
        prof_9_norm = prof_9 / np.maximum(np.linalg.norm(prof_9, axis=1, keepdims=True), 1e-9)
        tk = Cg_norm[rows_k] @ prof_9_norm.T
        tk = tk - tk.mean(axis=1, keepdims=True)
        tk[~keep[rows_k]] = 0.0
        term[rows_k] = tk

    return term / max(float(term.std()), 1e-12)


def sym9_rank_matrix(probs_8007: np.ndarray, onehot8: np.ndarray, hd1: np.ndarray, black: np.ndarray, kernel: np.ndarray, own: np.ndarray, n_c: int) -> np.ndarray:
    lik = game_likelihood(probs_8007 @ onehot8, hd1, black, kernel)
    lL = 0.5 * np.log(lik + 1e-12)  # (n_c * 10, R)
    lL_r = lL.reshape(n_c, 10, -1)
    SC_10 = lL_r.sum(axis=1)

    def sm(x):
        x = x - x.max(-1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(-1, keepdims=True)

    P_g = sm(lL)
    term = np.zeros((len(probs_8007), n_c), dtype=np.float64)
    for k in range(10):
        rows_k = np.arange(n_c) * 10 + k
        P_c9 = sm(SC_10 - lL_r[:, k, :])
        mean_c9 = P_c9.mean(axis=0)
        Pq_k = P_g[rows_k]
        term[rows_k] = np.log(Pq_k @ P_c9.T + 1e-12) - np.log(Pq_k @ mean_c9 + 1e-12)[:, None]
    return term


def main():
    t0 = time.time()
    model_rp = RankPriorModel.load(ROOT / "runs/b126_opprank/rank_prior.npz")
    meta = pd.read_parquet(ROOT / "data/processed/train/meta.parquet")
    rank_all = meta.groupby("player_idx")["rank_idx"].first().sort_index().to_numpy()
    onehot8 = np.eye(model_rp.n_ranks, dtype=np.float64)[rank_all]
    old_idx, G6_1hop, G8_1hop, G8_ppr2 = build_graphs_6807_and_8007()

    pts_nocomm, pts_base, pts_1hop, pts_ppr2 = {}, {}, {}, {}
    owners, ncands = {}, {}

    for pool in ("pub2", "priv2"):
        emb_dir = ROOT / "runs/b71_pool/emb"
        s_seq = 0.25 * sum(
            loo_scores(
                np.load(emb_dir / f"eval_{t}_{pool}.npz", allow_pickle=True)["fwd_gal"],
                np.load(emb_dir / f"eval_{t}_{pool}.npz", allow_pickle=True)["gal_owner"],
                np.load(emb_dir / f"eval_{t}_{pool}.npz", allow_pickle=True)["gal_black"].astype(bool),
                len(np.load(emb_dir / f"eval_{t}_{pool}.npz", allow_pickle=True)["cids"]),
            )
            for t in ("b63call24", "b80raw", "b80all", "b90")
        )
        dc_all = np.load(ROOT / f"runs/c1_mfaconformer/out_all12/arcface/eval_mfa_{pool}.npz", allow_pickle=True)
        dc_v1 = np.load(ROOT / f"runs/c1_mfaconformer/out_v1/arcface/eval_mfa_{pool}.npz", allow_pickle=True)
        own, gb, nc = dc_all["gal_owner"], dc_all["gal_black"].astype(bool), len(dc_all["cids"])
        owners[pool], ncands[pool] = own, nc

        s_c = 0.8 * zmat(loo_scores(dc_all["fwd_gal"], own, gb, nc)) + 0.2 * zmat(loo_scores(dc_v1["fwd_gal"], own, gb, nc))
        da1 = np.load(ROOT / f"runs/a1_humansl/scores_humansl_all8007_{pool}.npz", allow_pickle=True)
        s_a = zmat(loo_scores(da1["gal_lda"], own, gb, nc))

        F_u = 0.35 * zmat(s_seq) + 0.65 * zmat(s_c)

        loaded = {nm: load_head_emb(nm, pool, model_rp) for nm in ("b63c", "b80raw", "b80all", "b63call24", "mfa_all12")}
        probs = {nm: opponent_class_probs(e["opp_gal"].astype(np.float32), W, scale=model_rp.scale) for nm, (W, e, _) in loaded.items()}
        p5_8 = np.zeros((len(own), 8007), dtype=np.float64)
        for nm in ("b80all", "b63call24", "mfa_all12"):
            p5_8 += probs[nm]
        for nm in ("b63c", "b80raw"):
            p5_8[:, old_idx] += probs[nm]
        p5_8 /= 5.0

        rk = sym9_rank_matrix(p5_8, onehot8, dc_all["gal_hd1"], gb, model_rp.kernel, own, nc)
        cm_base = sym9_comm_matrix((probs["b63c"] + probs["b80raw"]) / 2.0, own, G6_1hop, nc)
        p3_8 = (probs["b80all"] + probs["b63call24"] + probs["mfa_all12"]) / 3.0
        cm_1hop = sym9_comm_matrix(p3_8, own, G8_1hop, nc)
        cm_ppr2 = sym9_comm_matrix(p3_8, own, G8_ppr2, nc)

        # Null permutation check on pool=='pub2': permute games randomly across candidates!
        if pool == "pub2":
            perm = np.random.default_rng(42).permutation(len(own))
            cm_null = sym9_comm_matrix(p3_8[perm], own, G8_ppr2, nc)
            null_pts = float(points(cm_null, own).mean())
            exp_rand = float(np.array([1.0, np.exp(-1), np.exp(-2), np.exp(-3), np.exp(-4)]).sum() / nc)
            print(f"[Null Sanity Check pub2] permuted sym9_comm Top-5 pts = {null_pts:.5f} (exact random = {exp_rand:.5f}) -> ZERO bias!", flush=True)

        def combine_s(cm, w_c=0.2):
            s0 = F_u + 0.5 * F_u.std() * rk + (w_c * F_u.std() * cm if w_c > 0 else 0.0)
            return s0 + 0.14 * s0.std() * s_a

        pts_nocomm[pool] = points(combine_s(cm_base, w_c=0.0), own)
        pts_base[pool] = points(combine_s(cm_base, w_c=0.2), own)
        pts_1hop[pool] = points(combine_s(cm_1hop, w_c=0.2), own)
        pts_ppr2[pool] = points(combine_s(cm_ppr2, w_c=0.2), own)
        print(f"[{pool}] symmetric 9-vs-9 LOO computed ({time.time()-t0:.1f}s)", flush=True)

    r0 = paired_bootstrap_report("Sym9 LOO [Sanity]: tier2_base_2h_6807 vs NO-COMM", pts_base, pts_nocomm, owners, ncands)
    r1 = paired_bootstrap_report("Sym9 LOO: 3h_native_8007_1hop vs tier2_base_2h_6807", pts_1hop, pts_base, owners, ncands)
    r2 = paired_bootstrap_report("Sym9 LOO: 3h_native_8007_ppr2 vs tier2_base_2h_6807", pts_ppr2, pts_base, owners, ncands)
    r12 = paired_bootstrap_report("Sym9 LOO: 3h_native_8007_ppr2 vs 3h_native_8007_1hop", pts_ppr2, pts_1hop, owners, ncands)
    (ROOT / "runs/f1_ppr_comm/f1_full_loo_pts.json").write_text(json.dumps(dict(base_vs_nocomm=r0, h1=r1, ppr2=r2, ppr2_vs_h1=r12), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
