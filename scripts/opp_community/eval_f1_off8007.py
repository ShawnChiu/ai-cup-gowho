"""Issue #198 Sub-Track F1 Part 2 (Official pub2 + priv2 Un-Enrolled Gallery LOO Verification):
Fixes the 2-head / 6,807-node bottleneck in `build_grand_submission.py:375` (`tier2_final`).

In `tier2_final`, `community_term` filtered `ncls == 6807`, dropping `b63call24`, `b80all`, and `mfa_all12`
(leaving ONLY 2 old Transformer heads `b63c, b80raw` and a 6,807-node `a_opp` graph).
Here we test on 100% un-enrolled official `pub2` and `priv2` galleries (exact #155/#190 LOO gate,
1,000-candidate paired bootstrap `seed=0`):
  1. `tier2_base_2h_6807`: `b63c + b80raw` on 6,807-node `a_opp` graph (current `tier2_final` baseline)
  2. `3h_6807`: `b63c + b80raw + mfav1` on 6,807-node `a_opp` graph
  3. `3h_native_8007_1hop`: `b63call24 + b80all + mfa_all12` (native 8,007-way heads!) on 8,007-node `a_opp + b_opp` graph (`D^{-1} W90`)
  4. `3h_native_8007_ppr2`: `b63call24 + b80all + mfa_all12` on 8,007-node `0.65 A_row + 0.35 A_row^2`
  5. `5h_8007_1hop`: all 5 heads (`b63c, b80raw, b80all, b63call24, mfa_all12`) on 8,007-node `D^{-1} W90`
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(os.environ.get("GOWHO_ROOT", r"D:\Project\ai-cup-gowho"))
HERE = Path(__file__).resolve().parent
for p in (HERE, ROOT / "runs/f2_cm_rerank/src_sync", ROOT / "src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from gowho.ensemble import RANK_POINTS
from gowho.rankprior import RankPriorModel, load_head, opponent_class_probs


def build_graphs_6807_and_8007() -> tuple[np.ndarray, sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
    meta = pd.read_parquet(ROOT / "data/processed/train/meta.parquet")
    spl = pd.read_csv(ROOT / "data/interim/splits_v2.csv").set_index("player_idx").sort_index()
    old_idx = np.flatnonzero(spl.split.to_numpy() == "train")
    N_ALL = len(spl)
    assert len(old_idx) == 6807 and N_ALL == 8007

    cls6 = np.full(N_ALL, -1, dtype=np.int64)
    cls6[old_idx] = np.arange(6807)

    p_idx_all = meta["player_idx"].to_numpy()
    h = np.load(ROOT / "runs/b120_opplabel/heads.npz")

    # 1. Exact 6,807-node graph (a_opp only, conf >= 0.90)
    ca, oa = h["a_opp"][0], h["a_opp"][1].astype(np.int64)
    own_a6 = cls6[p_idx_all[h["a_opp_rows"]]]
    ka = (ca >= 0.90) & (own_a6 >= 0)
    E6 = sp.coo_matrix((np.ones(ka.sum(), np.float64), (own_a6[ka], oa[ka])), shape=(6807, 6807)).tocsr()
    W6 = E6 + E6.T
    deg6 = np.asarray(W6.sum(axis=1)).ravel()
    G6_1hop = (sp.diags(1.0 / np.maximum(deg6, 1.0)) @ W6).tocsr()

    # 2. Full 8,007-node graph combining a_opp (6,807 train owners) + b_opp (1,200 val+test owners)!
    own_a8 = p_idx_all[h["a_opp_rows"]][ka]
    opp_a8 = old_idx[oa[ka]]

    cb, ob = h["b_opp"][0], h["b_opp"][1].astype(np.int64)
    own_b8_raw = p_idx_all[h["b_opp_rows"]]
    kb = (cb >= 0.90) & (own_b8_raw >= 0) & (own_b8_raw < N_ALL)
    own_b8 = own_b8_raw[kb]
    opp_b8 = old_idx[ob[kb]]

    u8 = np.concatenate([own_a8, own_b8])
    v8 = np.concatenate([opp_a8, opp_b8])
    E8 = sp.coo_matrix((np.ones(len(u8), np.float64), (u8, v8)), shape=(N_ALL, N_ALL)).tocsr()
    W8 = E8 + E8.T
    deg8 = np.asarray(W8.sum(axis=1)).ravel()
    G8_1hop = (sp.diags(1.0 / np.maximum(deg8, 1.0)) @ W8).tocsr()
    G8_ppr2 = (0.65 * G8_1hop + 0.35 * (G8_1hop @ G8_1hop)).tocsr()

    n_active_6 = int((deg6 > 0).sum())
    n_active_8 = int((deg8 > 0).sum())
    print(f"Graphs built: 6807 active={n_active_6}/6807 (edges={int(ka.sum())}) | 8007 active={n_active_8}/8007 (edges={len(u8)}, +{int(kb.sum())} b_opp edges!)", flush=True)
    return old_idx, G6_1hop, G8_1hop, G8_ppr2


def load_head_emb(name: str, pool: str, model_rp: RankPriorModel):
    if name == "b63c":
        return model_rp.head, dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b63c_{pool}.npz", allow_pickle=True)), 6807
    if name == "b80raw":
        W = load_head(ROOT / "runs/moveseq_nextmove_hd1/final.pt", 6807)
        return W, dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b80raw_{pool}.npz", allow_pickle=True)), 6807
    if name == "mfav1":
        W = np.load(ROOT / "runs/c1_mfaconformer/out_v1/arcface/head_6807.npy").astype(np.float32)
        return W, dict(np.load(ROOT / f"runs/c1_mfaconformer/out_v1/arcface/eval_mfa_{pool}.npz", allow_pickle=True)), 6807
    if name == "b80all":
        W = load_head(ROOT / "runs/moveseq_nextmove_hd1all/final.pt", 8007)
        return W, dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b80all_{pool}.npz", allow_pickle=True)), 8007
    if name == "b63call24":
        W = load_head(ROOT / "runs/moveseq_b63call24/final.pt", 8007)
        return W, dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b63call24_{pool}.npz", allow_pickle=True)), 8007
    if name == "mfa_all12":
        hp = ROOT / "runs/c1_mfaconformer/out_all12/arcface/head_8007.npy"
        if hp.exists():
            W = np.load(hp).astype(np.float32)
        else:
            ck = pickle.load(open(ROOT / "runs/c1_mfaconformer/out_all12/arcface/arcface_final.pkl", "rb"))
            W = np.array(ck["params"]["arcface_weight"][:8007], dtype=np.float32, copy=True)
            W /= np.linalg.norm(W, axis=1, keepdims=True)
        return W, dict(np.load(ROOT / f"runs/c1_mfaconformer/out_all12/arcface/eval_mfa_{pool}.npz", allow_pickle=True)), 8007
    raise ValueError(name)


def gallery_loo_per_game(probs_gal: np.ndarray, gal_owner: np.ndarray, G: sp.csr_matrix, n_cand: int, threshold: float = 0.50):
    """Return per-game `(has_vote, auc, loo_pts)` across all `len(probs_gal)` gallery games (`6000` per pool).

    Notice: for fair paired comparison across methods with different coverage (`top >= 0.5`),
    we evaluate BOTH:
      1) Unconditional LOO official Top-5 points across ALL 6,000 gallery games (0.0 if game abstains or misses top-5;
         or uniform baseline `sum(RANK_POINTS)/n_cand` when abstaining -> exact expected Top-5 contribution!)
      2) Unconditional LOO rank-AUC across ALL 6,000 gallery games (`0.5` neutral AUC when a game abstains `top < 0.5`,
         so higher coverage of accurate opponent recognitions is rewarded and false recognitions `< 0.5` are penalized!)
      3) Conditional LOO AUC on games where `has_vote` is True.
    """
    T = probs_gal.shape[1]
    top, cls = probs_gal.max(axis=1), probs_gal.argmax(axis=1)
    keep = top >= threshold
    V = sp.coo_matrix((top[keep].astype(np.float64), (np.flatnonzero(keep), cls[keep])), shape=(len(probs_gal), T)).tocsr()
    Cgame = (V @ G).toarray()  # (N_gal, T)

    Ccand = np.zeros((n_cand, T), dtype=np.float64)
    np.add.at(Ccand, gal_owner, Cgame)
    cand_norms = np.linalg.norm(Ccand, axis=1)

    n_g = len(probs_gal)
    auc_uncond = np.full(n_g, 0.5, dtype=np.float64)
    pts_uncond = np.full(n_g, float(RANK_POINTS.sum()) / n_cand, dtype=np.float64)
    cond_mask = np.zeros(n_g, dtype=bool)

    for g in np.flatnonzero(keep):
        gn = float(np.linalg.norm(Cgame[g]))
        if gn < 1e-9:
            continue
        c = int(gal_owner[g])
        prof_c = Ccand[c] - Cgame[g]
        nc_loo = float(np.linalg.norm(prof_c))
        if nc_loo < 1e-9:
            continue
        cond_mask[g] = True
        q = Cgame[g] / gn
        dots = Ccand @ q
        nrs = cand_norms.copy()
        dots[c] = float(prof_c @ q)
        nrs[c] = nc_loo
        valid = nrs > 1e-9
        s = np.where(valid, dots / np.maximum(nrs, 1e-9), -1.0)
        oth = np.arange(n_cand) != c
        auc_uncond[g] = float(np.mean(s[oth] < s[c]) + 0.5 * np.mean(s[oth] == s[c]))
        # Top-5 rank points (tie-safe stable sort)
        rk = int((s[oth] > s[c]).sum())
        pts_uncond[g] = float(RANK_POINTS[rk]) if rk < 5 else 0.0

    return keep, cond_mask, auc_uncond, pts_uncond


def paired_cand_bootstrap(arr_base: np.ndarray, arr_new: np.ndarray, owner: np.ndarray, n_cand: int, nb: int = 1000, seed: int = 0):
    """Candidate-clustered paired bootstrap (`seed=0`, `nb=1000`)."""
    cand_d = np.zeros(n_cand, dtype=np.float64)
    cnt = np.bincount(owner, minlength=n_cand).astype(np.float64)
    np.add.at(cand_d, owner, arr_new - arr_base)
    cand_d /= np.maximum(cnt, 1.0)
    mean_diff = float((arr_new - arr_base).mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cand, size=(nb, n_cand))
    boot = cand_d[idx].mean(axis=1)
    return mean_diff, float(boot.std(ddof=1))


def main():
    t0 = time.time()
    print("=== Issue #198 Sub-Track F1 Official pub2 + priv2 Gallery LOO Verification ===", flush=True)
    model_rp = RankPriorModel.load(ROOT / "runs/b126_opprank/rank_prior.npz")
    old_idx, G6_1hop, G8_1hop, G8_ppr2 = build_graphs_6807_and_8007()

    pools = ["pub2", "priv2"]
    all_head_names = ["b63c", "b80raw", "mfav1", "b80all", "b63call24", "mfa_all12"]
    pool_data = {}

    for pool in pools:
        loaded = {nm: load_head_emb(nm, pool, model_rp) for nm in all_head_names}
        ref = loaded["b63c"][1]
        n_g = len(ref["opp_gal"])
        n_c = len(ref["cids"])
        probs = {}
        for nm, (W, e, ncls) in loaded.items():
            assert np.array_equal(e["gal_owner"], ref["gal_owner"])
            probs[nm] = opponent_class_probs(e["opp_gal"].astype(np.float32), W, scale=model_rp.scale)

        p_2h_6807 = (probs["b63c"] + probs["b80raw"]) / 2.0
        p_3h_6807 = (probs["b63c"] + probs["b80raw"] + probs["mfav1"]) / 3.0
        p_3h_8007 = (probs["b80all"] + probs["b63call24"] + probs["mfa_all12"]) / 3.0

        p_5h_8007 = np.zeros((n_g, 8007), dtype=np.float32)
        for nm in ("b80all", "b63call24", "mfa_all12"):
            p_5h_8007 += probs[nm]
        for nm in ("b63c", "b80raw"):
            p_5h_8007[:, old_idx] += probs[nm]
        p_5h_8007 /= 5.0

        variants = {
            "tier2_base_2h_6807": gallery_loo_per_game(p_2h_6807, ref["gal_owner"], G6_1hop, n_c),
            "3h_6807_1hop": gallery_loo_per_game(p_3h_6807, ref["gal_owner"], G6_1hop, n_c),
            "3h_native_8007_1hop": gallery_loo_per_game(p_3h_8007, ref["gal_owner"], G8_1hop, n_c),
            "3h_native_8007_ppr2": gallery_loo_per_game(p_3h_8007, ref["gal_owner"], G8_ppr2, n_c),
            "5h_8007_1hop": gallery_loo_per_game(p_5h_8007, ref["gal_owner"], G8_1hop, n_c),
        }
        pool_data[pool] = (ref["gal_owner"], n_c, variants)

    summary = {}
    for vname in ("tier2_base_2h_6807", "3h_6807_1hop", "3h_native_8007_1hop", "3h_native_8007_ppr2", "5h_8007_1hop"):
        summary[vname] = {}
        print(f"\n--- Variant: {vname} ---", flush=True)
        merged_auc_b, merged_auc_n = [], []
        merged_pts_b, merged_pts_n = [], []
        merged_own = []
        cand_off = 0
        for pool in pools:
            own, nc, vd = pool_data[pool]
            _, _, b_auc, b_pts = vd["tier2_base_2h_6807"]
            keep, cmask, n_auc, n_pts = vd[vname]
            d_auc, sd_auc = paired_cand_bootstrap(b_auc, n_auc, own, nc)
            d_pts, sd_pts = paired_cand_bootstrap(b_pts, n_pts, own, nc)
            cond_auc = float(n_auc[cmask].mean()) if cmask.any() else 0.5
            summary[pool + "_" + vname] = dict(
                vote_cov=float(keep.mean()),
                cond_auc=cond_auc,
                uncond_auc=float(n_auc.mean()),
                d_uncond_auc=d_auc,
                sd_uncond_auc=sd_auc,
                loo_pts=float(n_pts.mean()),
                d_loo_pts=d_pts,
                sd_loo_pts=sd_pts,
            )
            print(
                f"  [{pool:5s}] cov={keep.mean():.3f} cond_AUC={cond_auc:.4f} | "
                f"uncond_AUC={n_auc.mean():.4f} ({d_auc:+.4f} ± {sd_auc:.4f}) | "
                f"LOO_pts={n_pts.mean():.4f} ({d_pts:+.4f} ± {sd_pts:.4f})",
                flush=True,
            )
            merged_auc_b.append(b_auc); merged_auc_n.append(n_auc)
            merged_pts_b.append(b_pts); merged_pts_n.append(n_pts)
            merged_own.append(own + cand_off)
            cand_off += nc

        mb_a, mn_a = np.concatenate(merged_auc_b), np.concatenate(merged_auc_n)
        mb_p, mn_p = np.concatenate(merged_pts_b), np.concatenate(merged_pts_n)
        mo = np.concatenate(merged_own)
        da_m, sda_m = paired_cand_bootstrap(mb_a, mn_a, mo, cand_off)
        dp_m, sdp_m = paired_cand_bootstrap(mb_p, mn_p, mo, cand_off)
        z_auc = da_m / max(sda_m, 1e-9)
        z_pts = dp_m / max(sdp_m, 1e-9)
        summary[vname]["merged"] = dict(
            uncond_auc=float(mn_a.mean()), d_auc=da_m, sd_auc=sda_m, z_auc=z_auc,
            loo_pts=float(mn_p.mean()), d_pts=dp_m, sd_pts=sdp_m, z_pts=z_pts,
        )
        print(
            f"  [MERGED 1200C] uncond_AUC={mn_a.mean():.4f} ({da_m:+.4f} ± {sda_m:.4f}, {z_auc:+.2f}σ) | "
            f"LOO_pts={mn_p.mean():.4f} ({dp_m:+.4f} ± {sdp_m:.4f}, {z_pts:+.2f}σ)",
            flush=True,
        )

    out_p = ROOT / "runs/f1_ppr_comm/f1_off8007_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
