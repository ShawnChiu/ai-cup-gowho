"""Part B of B152:
- B1: Cross-Bucket Capacity Two-Slot Sinkhorn (per-bucket col sum <= 1 + global 2-slot penalty lam_cross)
- B2: Cross-Bucket-Only Soft Query-Query Diffusion (multi-member L2 query embeddings + rank posterior + top-3 overlap)
- B3: B1 + B2 combined

Explores & selects ONE best config on v2 big val ONLY.
Pass --confirm-test to run the single confirmation on v2 big test.
"""
import argparse
import json
import math
import time
import numpy as np
from scipy.special import logsumexp

import common152 as C
import lib146 as L
from gowho.ensemble import sinkhorn_capped
from gowho.matching import l2_normalize


# ---------------------------------------------------------------------------
# B1: Bucket-Constrained Two-Slot Sinkhorn (Exact Dual Coordinate Ascent)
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
    iters: int = 200,
    use_slack: bool = True,
    bucket_cap: bool = True,
    check_marginals: bool = False,
) -> np.ndarray:
    """Fast exact factorized entropic OT with:
    (1) Row sum = 1 for every question i,
    (2) Global two-slot column capacity <= 1 per slot (slot 2 penalized by lam*t),
    (3) Per-size-bucket total column capacity <= 1 for every candidate c (when bucket_cap=True).

    Uses exact factorization across slots 0/1:
      log(P_{i,c,0} + P_{i,c,1}) = L_{i,c} + u_i + w_{b(i),c} + logaddexp(v_{0,c}, v_{1,c} - lam)
    When bucket_cap=False and use_slack=True, matches lib146.post(S, t, lam) to ~1e-14!
    """
    n, c = S.shape
    # Match sinkhorn_two_slot row normalization: lse([S/t, S/t - lam]) = lse(S/t) + log(1 + exp(-lam))
    L0 = S / t
    row_shift = _lse(L0, axis=1, keepdims=True) + np.logaddexp(0.0, -lam)
    L_mat = L0 - row_shift  # (n, c), slot 0 logits; slot 1 logits are L_mat - lam

    buckets = sorted(set(int(x) for x in nq_sub))
    nb = len(buckets)
    b_map = {k: idx for idx, k in enumerate(buckets)}
    b_idx = np.array([b_map[int(x)] for x in nq_sub], dtype=np.int64)
    bucket_rows = [np.flatnonzero(b_idx == b) for b in range(nb)]
    # Check if uniform bucket sizes (100 each) for ultra-fast 3D reshape
    uniform = all(len(r) == len(bucket_rows[0]) for r in bucket_rows)
    if uniform:
        perm = np.concatenate(bucket_rows)
        inv_perm = np.empty_like(perm)
        inv_perm[perm] = np.arange(n)
        m_b = len(bucket_rows[0])
        Lg = L_mat[perm].reshape(nb, m_b, c)
    else:
        Lg = None

    u = np.zeros(n, dtype=np.float64)
    u_slack = 0.0
    v0 = np.zeros(c, dtype=np.float64)
    v1 = np.zeros(c, dtype=np.float64)
    v_eff = np.logaddexp(v0, v1 - lam)
    w = np.zeros((nb, c), dtype=np.float64)
    log_slack_mass = math.log(2 * c - n)

    if uniform:
        ug = np.zeros((nb, m_b), dtype=np.float64)
        for _ in range(iters):
            # 1. Row sum = 1
            ug = -_lse(Lg + (w + v_eff[None, :])[:, None, :], axis=2)
            if use_slack:
                u_slack = log_slack_mass - np.logaddexp(_lse(v0, axis=0), _lse(v1, axis=0))

            # Precompute per-bucket lse over rows once (used by BOTH step 2 and step 3!)
            b_base = _lse(Lg + ug[:, :, None], axis=1)  # (nb, c)

            # 2. Global slot column sums <= 1 (or = 1 with slack row)
            q_col = _lse(b_base + w, axis=0)  # (c,)
            if use_slack:
                v0 = -np.logaddexp(q_col, u_slack)
                v1 = -np.logaddexp(q_col - lam, u_slack)
            else:
                v0 = np.minimum(0.0, -q_col)
                v1 = np.minimum(0.0, -(q_col - lam))
            v_eff = np.logaddexp(v0, v1 - lam)

            # 3. Per-bucket total column sum <= 1
            if bucket_cap:
                w = np.minimum(0.0, -(b_base + v_eff[None, :]))
        u = ug.ravel()[inv_perm]
    else:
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
    if check_marginals:
        P_tot = np.exp(logP_tot)
        P0 = np.exp(L_mat + u[:, None] + w[b_idx] + v0[None, :])
        P1 = np.exp(L_mat - lam + u[:, None] + w[b_idx] + v1[None, :])
        row_err = float(np.max(np.abs(P_tot.sum(axis=1) - 1.0)))
        g_col_max = float(max(np.max(P0.sum(axis=0)), np.max(P1.sum(axis=0))))
        b_col_max = 0.0
        comp_slack_err = 0.0
        for b in range(nb):
            bc = P_tot[bucket_rows[b]].sum(axis=0)
            b_col_max = max(b_col_max, float(np.max(bc)))
            active = w[b] < -1e-6
            if np.any(active):
                comp_slack_err = max(comp_slack_err, float(np.max(np.abs(bc[active] - 1.0))))
        return logP_tot, dict(
            row_err=row_err, g_col_max=g_col_max, b_col_max=b_col_max, comp_slack_err=comp_slack_err
        )
    return logP_tot


def sinkhorn_bucket_independent(S: np.ndarray, nq_sub: np.ndarray, t: float = 0.03) -> np.ndarray:
    """Independent 1-slot capped Sinkhorn per size bucket (4 separate 100x600 blocks, lam_cross=0)."""
    out = np.empty_like(S, dtype=np.float64)
    for k in sorted(set(int(x) for x in nq_sub)):
        idx = np.flatnonzero(nq_sub == k)
        out[idx] = sinkhorn_capped(S[idx], t)
    return out


# ---------------------------------------------------------------------------
# B2: Cross-Bucket-Only Soft Query-Query Diffusion (Upgraded B68)
# ---------------------------------------------------------------------------

def query_mean_embeddings(sp152: C.Split152, col_center: bool = False):
    """Per-question L2-normalized mean embeddings for b63c and b80enr."""
    n_q = len(sp152.qids)
    out = []
    for emb in (sp152.emb_b63, sp152.emb_b80):
        Q = l2_normalize(emb["fwd_q"].astype(np.float64))
        if col_center:
            G = l2_normalize(emb["fwd_gal"].astype(np.float64))
            gb = np.asarray(emb["gal_black"], bool)
            qb = np.asarray(emb["q_black"], bool)
            mu_b = G[gb].mean(axis=0, keepdims=True)
            mu_w = G[~gb].mean(axis=0, keepdims=True)
            Q = l2_normalize(np.where(qb[:, None], Q - mu_b, Q - mu_w))
        sums = np.zeros((n_q, Q.shape[1]), dtype=np.float64)
        np.add.at(sums, emb["q_question"], Q)
        out.append(l2_normalize(sums))
    return out[0], out[1]  # (n_q, 256), (n_q, 256)


def precompute_qq_matrices(sp152: C.Split152, col_center: bool = False):
    """Precompute pairwise query-query similarity & rank posterior agreement on the full split.
    Note: when applied to a 400-question subset s, slicing [np.ix_(s, s)] is 100% strictly transductive
    within subset s (no information from outside s!).
    """
    e63, e80 = query_mean_embeddings(sp152, col_center=col_center)
    sim = 0.5 * (e63 @ e63.T + e80 @ e80.T)
    # Cross-bucket ONLY mask
    cross_mask = sp152.nq[:, None] != sp152.nq[None, :]
    # Opponent rank posterior agreement
    pi_c = sp152.P_c.mean(axis=0)  # (10,)
    rank_dot = sp152.P_q @ sp152.P_q.T
    rank_chance = (sp152.P_q @ pi_c)[:, None]
    rank_llr = np.log(rank_dot + 1e-12) - np.log(rank_chance + 1e-12)
    # Top-3 candidate overlap from S_base
    t3 = np.argsort(-sp152.S_base, axis=1)[:, :3]  # (n_q, 3)
    # Vectorized boolean overlap: (n_q, 1, 3, 1) == (1, n_q, 1, 3) -> chunked or binary indicator
    n_q, n_c = sp152.S_base.shape
    ind = np.zeros((n_q, n_c), dtype=np.float32)
    ind[np.arange(n_q)[:, None], t3] = 1.0
    top3_ov = (ind @ ind.T) >= 0.5  # bool (n_q, n_q)
    return dict(sim=sim, cross_mask=cross_mask, rank_dot=rank_dot, rank_llr=rank_llr, top3_ov=top3_ov)


def diffuse_subset(
    S_sub: np.ndarray,
    s_idx: np.ndarray,
    nq_sub: np.ndarray,
    qq_mats: dict,
    *,
    tau: float = 0.70,
    gamma: float = 0.30,
    filt: str = "none",  # "none", "rank", "top3", "rank+top3"
    direction: str = "s2l",  # "s2l" (small receives from large) or "bidir_nq"
    weight_mode: str = "excess",  # "excess" ((sim-tau)/(1-tau)), "sim", "const"
    convex: bool = True,  # keep row scale matched for Sinkhorn!
    rank_thr: float = 0.0,
) -> np.ndarray:
    """Soft cross-bucket query-query score diffusion strictly within subset s_idx."""
    ix = np.ix_(s_idx, s_idx)
    sim = qq_mats["sim"][ix]
    mask = qq_mats["cross_mask"][ix].copy()
    if direction == "s2l":
        # Row i (small) receives from col j (large) where nq[i] < nq[j]
        mask &= (nq_sub[:, None] < nq_sub[None, :])
    elif direction == "bidir_nq":
        pass  # cross_mask already excludes same bucket
    else:
        raise ValueError(direction)

    mask &= (sim >= tau)
    if "rank" in filt:
        mask &= (qq_mats["rank_llr"][ix] >= rank_thr)
    if "top3" in filt:
        mask &= qq_mats["top3_ov"][ix]

    if not np.any(mask):
        return S_sub

    if weight_mode == "excess":
        W = np.where(mask, (sim - tau) / max(1.0 - tau, 1e-6), 0.0)
    elif weight_mode == "sim":
        W = np.where(mask, sim, 0.0)
    elif weight_mode == "const":
        W = mask.astype(np.float64)
    else:
        raise ValueError(weight_mode)

    if direction == "bidir_nq":
        # Weight donor j proportionally to nq[j] / (nq[i] + nq[j])
        W = W * (nq_sub[None, :] / (nq_sub[:, None] + nq_sub[None, :]))

    row_sum = W.sum(axis=1, keepdims=True)
    has = row_sum[:, 0] > 0
    # Normalize weights when a question has >1 passing donor so gamma controls max blend strength
    W_eff = np.where(row_sum > 1.0, W / np.maximum(row_sum, 1e-12), W)
    eff_sum = W_eff.sum(axis=1, keepdims=True)

    S_new = S_sub.copy()
    if convex:
        S_new[has] = (S_sub[has] + gamma * (W_eff[has] @ S_sub)) / (1.0 + gamma * eff_sum[has])
    else:
        S_new[has] = S_sub[has] + gamma * (W_eff[has] @ S_sub)
    return S_new


# ---------------------------------------------------------------------------
# Diagnostics & Main Experiment
# ---------------------------------------------------------------------------

def self_check_b1(V: C.Split152):
    print("=== [Self-check B1] Bucket-Constrained Two-Slot Sinkhorn ===", flush=True)
    s0 = V.subs_xb[0.08][0]
    S0 = V.S_base[s0]
    nq0 = V.nq[s0]
    # 1. Exact equivalence with lib146.post when bucket_cap=False
    P_ref = L.post(S0, *L.TWO)
    P_nobcap = sinkhorn_bucket_two_slot(S0, nq0, t=0.03, lam=5.0, iters=100, use_slack=True, bucket_cap=False)
    diff_ref = float(np.max(np.abs(P_ref - P_nobcap)))
    print(f"   bucket_cap=False vs lib146.post max_diff = {diff_ref:.2e}", flush=True)
    assert diff_ref < 1e-11, diff_ref

    # 2. Marginal & complementary slackness check for bucket_cap=True
    for use_slack in (True, False):
        t_s = time.time()
        _, info = sinkhorn_bucket_two_slot(
            S0, nq0, t=0.03, lam=5.0, iters=300, use_slack=use_slack, bucket_cap=True, check_marginals=True
        )
        print(
            f"   bucket_cap=True (use_slack={str(use_slack):5s}, 300 iters, {time.time()-t_s:.2f}s): row_err={info['row_err']:.2e} "
            f"g_col_max={info['g_col_max']:.6f} b_col_max={info['b_col_max']:.6f} comp_slack={info['comp_slack_err']:.2e}",
            flush=True,
        )
        assert info["row_err"] < 5e-3 and info["b_col_max"] <= 1.0 + 1e-5 and info["g_col_max"] <= 1.0 + 1e-3
    print("   [PASS] B1 Sinkhorn exact equivalence & marginal constraints verified!", flush=True)


def diag_b2_pairs(V: C.Split152, qq_mats: dict, label: str):
    print(f"\n=== [Diagnostic B2] Cross-bucket pair precision/recall on val ({label}) ===", flush=True)
    for filt in ("none", "rank", "top3", "rank+top3"):
        for tau in (0.65, 0.70, 0.75, 0.80):
            tp_xb = fp_xb = total_true_xb = 0
            fp_p0 = 0
            for s in V.subs_xb[0.08]:
                ix = np.ix_(s, s)
                nq_s = V.nq[s]
                tr_s = V.truth[s]
                same_pl = (tr_s[:, None] == tr_s[None, :]) & (nq_s[:, None] < nq_s[None, :])
                total_true_xb += int(same_pl.sum())
                m = (nq_s[:, None] < nq_s[None, :]) & (qq_mats["sim"][ix] >= tau)
                if "rank" in filt:
                    m &= (qq_mats["rank_llr"][ix] >= 0.0)
                if "top3" in filt:
                    m &= qq_mats["top3_ov"][ix]
                tp_xb += int((m & same_pl).sum())
                fp_xb += int((m & (~same_pl)).sum())
            for s in V.subs_orig[0.0]:
                ix = np.ix_(s, s)
                nq_s = V.nq[s]
                m = (nq_s[:, None] < nq_s[None, :]) & (qq_mats["sim"][ix] >= tau)
                if "rank" in filt:
                    m &= (qq_mats["rank_llr"][ix] >= 0.0)
                if "top3" in filt:
                    m &= qq_mats["top3_ov"][ix]
                fp_p0 += int(m.sum())
            prec = tp_xb / max(tp_xb + fp_xb, 1)
            rec = tp_xb / max(total_true_xb, 1)
            print(
                f"   filt={filt:9s} tau={tau:.2f}: xb_p08 TP={tp_xb/40:5.2f}/samp FP={fp_xb/40:5.2f}/samp "
                f"prec={prec:.3f} rec={rec:.3f} | p0 FP={fp_p0/40:5.2f}/samp",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-test", action="store_true", help="Run single final confirmation on test after val selection")
    args = ap.parse_args()

    t0 = time.time()
    graph = C.build_opponent_graph()
    V = C.Split152("val", graph=graph)
    self_check_b1(V)

    # Baselines on val
    base_orig, _ = V.evaluate_std(V.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
    base_xb, _ = V.evaluate_std(V.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)
    print("\n=== Part B Baseline S_base on val ===", flush=True)
    print(
        f"   orig: p=0 {L.val_of(base_orig[0.0]):.4f}  p=0.08 {L.val_of(base_orig[0.08]):.4f}  p=0.1 {L.val_of(base_orig[0.1]):.4f}",
        flush=True,
    )
    print(
        f"   xb:   p=0.08 {L.val_of(base_xb[0.08]):.4f}  p=0.1 {L.val_of(base_xb[0.1]):.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # B1: Bucket-Constrained Two-Slot Sinkhorn sweep on val
    # ------------------------------------------------------------------
    print("\n=== Part B1: Bucket-Constrained Two-Slot Sinkhorn on val ===", flush=True)
    b1_grid = [
        ("B1_indep_per_bucket", lambda S, s: sinkhorn_bucket_independent(S, V.nq[s], t=0.03)),
        ("B1_slack_lam2", lambda S, s: sinkhorn_bucket_two_slot(S, V.nq[s], t=0.03, lam=2.0, use_slack=True)),
        ("B1_slack_lam3", lambda S, s: sinkhorn_bucket_two_slot(S, V.nq[s], t=0.03, lam=3.0, use_slack=True)),
        ("B1_slack_lam4", lambda S, s: sinkhorn_bucket_two_slot(S, V.nq[s], t=0.03, lam=4.0, use_slack=True)),
        ("B1_slack_lam5", lambda S, s: sinkhorn_bucket_two_slot(S, V.nq[s], t=0.03, lam=5.0, use_slack=True)),
        ("B1_slack_lam6", lambda S, s: sinkhorn_bucket_two_slot(S, V.nq[s], t=0.03, lam=6.0, use_slack=True)),
        ("B1_slack_lam8", lambda S, s: sinkhorn_bucket_two_slot(S, V.nq[s], t=0.03, lam=8.0, use_slack=True)),
        ("B1_exact_lam3", lambda S, s: sinkhorn_bucket_two_slot(S, V.nq[s], t=0.03, lam=3.0, use_slack=False)),
        ("B1_exact_lam5", lambda S, s: sinkhorn_bucket_two_slot(S, V.nq[s], t=0.03, lam=5.0, use_slack=False)),
        ("B1_exact_lam8", lambda S, s: sinkhorn_bucket_two_slot(S, V.nq[s], t=0.03, lam=8.0, use_slack=False)),
        # Also reference: standard two-slot at lam=3, 4, 6 (without bucket cap) to separate lam effect vs bucket cap effect!
        ("Ref_std2slot_lam3", lambda S, s: L.post(S, 0.03, 3.0)),
        ("Ref_std2slot_lam6", lambda S, s: L.post(S, 0.03, 6.0)),
    ]
    b1_res = {}
    for name, fn in b1_grid:
        r_xb, _ = V.evaluate_custom(V.S_base, fn, V.subs_xb, ps=(0.08,), use_lr=True)
        r_p0, _ = V.evaluate_custom(V.S_base, fn, V.subs_orig, ps=(0.0, 0.08), use_lr=True)
        d_xb = L.val_of(r_xb[0.08]) - L.val_of(base_xb[0.08])
        sd_xb = L.paired_sd(base_xb[0.08], r_xb[0.08], V.truth)
        d_p0 = L.val_of(r_p0[0.0]) - L.val_of(base_orig[0.0])
        d_o08 = L.val_of(r_p0[0.08]) - L.val_of(base_orig[0.08])
        b1_res[name] = dict(d_xb=d_xb, sd_xb=sd_xb, d_p0=d_p0, d_o08=d_o08)
        print(
            f"   {name:22s}: xb_p08 {L.val_of(r_xb[0.08]):.4f} ({d_xb:+.4f}, sd {sd_xb:.4f}) | "
            f"orig_p08 {L.val_of(r_p0[0.08]):.4f} ({d_o08:+.4f}) | p0 {L.val_of(r_p0[0.0]):.4f} ({d_p0:+.4f})",
            flush=True,
        )

    b1_candidates = [k for k in b1_res if k.startswith("B1_") and b1_res[k]["d_p0"] >= -0.0015]
    best_b1 = max(b1_candidates, key=lambda k: b1_res[k]["d_xb"]) if b1_candidates else None
    print(f">>> Best B1 on val xb_p08 (p0 >= -0.0015): {best_b1} ({b1_res[best_b1] if best_b1 else None})", flush=True)

    # ------------------------------------------------------------------
    # B2: Cross-Bucket-Only Soft Query-Query Diffusion
    # ------------------------------------------------------------------
    qq_raw = precompute_qq_matrices(V, col_center=False)
    qq_cen = precompute_qq_matrices(V, col_center=True)
    diag_b2_pairs(V, qq_raw, "raw L2 mean")
    diag_b2_pairs(V, qq_cen, "col-centered L2 mean")

    # Pick whichever embedding has higher F1 / precision at tau=0.70 (usually raw or col-centered; test raw as primary per prompt, plus check col-centered on top settings)
    print("\n=== Part B2: Cross-Bucket-Only Soft Diffusion sweep on val (std two-slot Sinkhorn + LR) ===", flush=True)
    b2_configs = []
    # Main grid: tau x gamma x filt (s2l, sim weight, convex=True)
    for filt in ("none", "rank", "top3", "rank+top3"):
        for tau in (0.65, 0.70, 0.75, 0.80):
            for gamma in (0.15, 0.30, 0.50):
                b2_configs.append(
                    (f"B2_raw_{filt}_t{int(tau*100)}_g{int(gamma*100)}",
                     dict(col_center=False, tau=tau, gamma=gamma, filt=filt, direction="s2l", weight_mode="sim", convex=True))
                )
    # Extra clean checks: additive (convex=False), bidir_nq, col_center=True on promising middle thresholds
    for tau in (0.65, 0.70, 0.75):
        for gamma in (0.15, 0.30, 0.50):
            b2_configs.append(
                (f"B2_raw_add_ranktop3_t{int(tau*100)}_g{int(gamma*100)}",
                 dict(col_center=False, tau=tau, gamma=gamma, filt="rank+top3", direction="s2l", weight_mode="sim", convex=False))
            )
            b2_configs.append(
                (f"B2_raw_bidir_ranktop3_t{int(tau*100)}_g{int(gamma*100)}",
                 dict(col_center=False, tau=tau, gamma=gamma, filt="rank+top3", direction="bidir_nq", weight_mode="sim", convex=True))
            )
            b2_configs.append(
                (f"B2_cen_ranktop3_t{int(tau*100)}_g{int(gamma*100)}",
                 dict(col_center=True, tau=tau, gamma=gamma, filt="rank+top3", direction="s2l", weight_mode="sim", convex=True))
            )

    # Fast screen all B2 configs with Sinkhorn-only (no LR) first, then evaluate top 16 with full LR!
    base_xb_nolr, _ = V.evaluate_std(V.S_base, scheme="xb", ps=(0.08,), use_lr=False)
    base_p0_nolr, _ = V.evaluate_std(V.S_base, scheme="orig", ps=(0.0,), use_lr=False)
    print(f"   [No-LR screen ref] xb_p08={L.val_of(base_xb_nolr[0.08]):.4f}, p0={L.val_of(base_p0_nolr[0.0]):.4f}", flush=True)

    b2_screen = []
    for name, kw in b2_configs:
        qqm = qq_cen if kw["col_center"] else qq_raw
        dkw = {k: v for k, v in kw.items() if k != "col_center"}

        def post_b2(S_sub, s, qqm=qqm, dkw=dkw):
            S_diff = diffuse_subset(S_sub, s, V.nq[s], qqm, **dkw)
            return L.post(S_diff, *L.TWO)

        r_xb, _ = V.evaluate_custom(V.S_base, post_b2, V.subs_xb, ps=(0.08,), use_lr=False)
        r_p0, _ = V.evaluate_custom(V.S_base, post_b2, V.subs_orig, ps=(0.0,), use_lr=False)
        d_xb = L.val_of(r_xb[0.08]) - L.val_of(base_xb_nolr[0.08])
        d_p0 = L.val_of(r_p0[0.0]) - L.val_of(base_p0_nolr[0.0])
        b2_screen.append((name, kw, d_xb, d_p0))

    # Print summary of all screened configs that improve xb_p08 or are in top 20
    b2_screen_sorted = sorted(b2_screen, key=lambda x: (x[3] >= -0.0015, x[2]), reverse=True)
    print("   [Top 20 B2 configs in No-LR screen]:", flush=True)
    for name, kw, d_xb, d_p0 in b2_screen_sorted[:20]:
        print(f"      {name:34s}: noLR d_xb={d_xb:+.4f}  d_p0={d_p0:+.4f}", flush=True)

    # Full LR evaluation on top 14 screened configs (plus best from each filter group)
    eval_names = [x[0] for x in b2_screen_sorted[:12]]
    for filt in ("none", "rank", "top3", "rank+top3"):
        grp = [x for x in b2_screen_sorted if x[1]["filt"] == filt and not x[1]["col_center"] and x[1]["convex"] and x[1]["direction"] == "s2l"]
        if grp and grp[0][0] not in eval_names:
            eval_names.append(grp[0][0])
    cfg_map = dict(b2_configs)

    print(f"\n   [Full Sinkhorn+LR evaluation on {len(eval_names)} B2 configs]:", flush=True)
    b2_res = {}
    for name in eval_names:
        kw = cfg_map[name]
        qqm = qq_cen if kw["col_center"] else qq_raw
        dkw = {k: v for k, v in kw.items() if k != "col_center"}

        def post_b2(S_sub, s, qqm=qqm, dkw=dkw):
            S_diff = diffuse_subset(S_sub, s, V.nq[s], qqm, **dkw)
            return L.post(S_diff, *L.TWO)

        r_xb, _ = V.evaluate_custom(V.S_base, post_b2, V.subs_xb, ps=(0.08,), use_lr=True)
        r_p0, _ = V.evaluate_custom(V.S_base, post_b2, V.subs_orig, ps=(0.0,), use_lr=True)
        d_xb = L.val_of(r_xb[0.08]) - L.val_of(base_xb[0.08])
        sd_xb = L.paired_sd(base_xb[0.08], r_xb[0.08], V.truth)
        d_p0 = L.val_of(r_p0[0.0]) - L.val_of(base_orig[0.0])
        b2_res[name] = dict(d_xb=d_xb, sd_xb=sd_xb, d_p0=d_p0, kw=kw)
        print(
            f"   {name:34s}: xb_p08 {L.val_of(r_xb[0.08]):.4f} ({d_xb:+.4f}, sd {sd_xb:.4f}) | p0 {L.val_of(r_p0[0.0]):.4f} ({d_p0:+.4f})",
            flush=True,
        )

    valid_b2 = [k for k in b2_res if b2_res[k]["d_p0"] >= -0.0015]
    top_b2 = sorted(valid_b2, key=lambda k: b2_res[k]["d_xb"], reverse=True)[:3]
    best_b2 = top_b2[0] if top_b2 else None
    print(f"\n>>> Top 3 B2 on val xb_p08 (p0 >= -0.0015): {[(k, round(b2_res[k]['d_xb'], 4), round(b2_res[k]['d_p0'], 4)) for k in top_b2]}", flush=True)

    # ------------------------------------------------------------------
    # B3: B1 + B2 combined on val
    # ------------------------------------------------------------------
    print("\n=== Part B3: B1 + B2 combined on val ===", flush=True)
    b1_fn_map = dict(b1_grid)
    # Test top 2 B1 (best_b1 and B1_slack_lam4/5) x top 3 B2
    b1_for_b3 = list(dict.fromkeys([x for x in [best_b1, "B1_slack_lam5", "B1_slack_lam4", "B1_slack_lam3"] if x in b1_fn_map]))[:3]
    b3_res = {}
    for b1_name in b1_for_b3:
        for b2_name in top_b2:
            kw = b2_res[b2_name]["kw"]
            qqm = qq_cen if kw["col_center"] else qq_raw
            dkw = {k: v for k, v in kw.items() if k != "col_center"}
            b1_fn = b1_fn_map[b1_name]

            def post_b3(S_sub, s, qqm=qqm, dkw=dkw, b1_fn=b1_fn):
                S_diff = diffuse_subset(S_sub, s, V.nq[s], qqm, **dkw)
                return b1_fn(S_diff, s)

            r_xb, _ = V.evaluate_custom(V.S_base, post_b3, V.subs_xb, ps=(0.08,), use_lr=True)
            r_o, _ = V.evaluate_custom(V.S_base, post_b3, V.subs_orig, ps=(0.0, 0.08), use_lr=True)
            d_xb = L.val_of(r_xb[0.08]) - L.val_of(base_xb[0.08])
            sd_xb = L.paired_sd(base_xb[0.08], r_xb[0.08], V.truth)
            d_p0 = L.val_of(r_o[0.0]) - L.val_of(base_orig[0.0])
            d_o08 = L.val_of(r_o[0.08]) - L.val_of(base_orig[0.08])
            cname = f"{b1_name}+{b2_name}"
            b3_res[cname] = dict(d_xb=d_xb, sd_xb=sd_xb, d_p0=d_p0, d_o08=d_o08, b1=b1_name, b2=b2_name)
            print(
                f"   {cname:55s}: xb_p08 {L.val_of(r_xb[0.08]):.4f} ({d_xb:+.4f}, sd {sd_xb:.4f}) | "
                f"orig_p08 {L.val_of(r_o[0.08]):.4f} ({d_o08:+.4f}) | p0 {L.val_of(r_o[0.0]):.4f} ({d_p0:+.4f})",
                flush=True,
            )

    # Select ONE overall best Part B config on val (among B1, B2, B3 with p0 >= -0.0015)
    pool_all = []
    if best_b1:
        pool_all.append(("B1", best_b1, b1_res[best_b1]["d_xb"], b1_res[best_b1]["d_p0"]))
    if best_b2:
        pool_all.append(("B2", best_b2, b2_res[best_b2]["d_xb"], b2_res[best_b2]["d_p0"]))
    for cname, info in b3_res.items():
        if info["d_p0"] >= -0.0015:
            pool_all.append(("B3", cname, info["d_xb"], info["d_p0"]))
    best_kind, best_name, best_dxb, best_dp0 = max(pool_all, key=lambda x: x[2])
    print(f"\n>>> OVERALL BEST PART B ON VAL: [{best_kind}] {best_name} (xb_p08 {best_dxb:+.4f}, p0 {best_dp0:+.4f})", flush=True)

    def make_post_fn(sp152: C.Split152, kind: str, name: str):
        def get_b1(b1_nm):
            if b1_nm == "B1_indep_per_bucket":
                return lambda S, s: sinkhorn_bucket_independent(S, sp152.nq[s], t=0.03)
            parts = b1_nm.split("_")
            use_slack = parts[1] == "slack"
            lam = float(parts[2].replace("lam", ""))
            return lambda S, s, us=use_slack, lm=lam: sinkhorn_bucket_two_slot(S, sp152.nq[s], t=0.03, lam=lm, use_slack=us)

        if kind == "B1":
            return get_b1(name)
        elif kind == "B2":
            kw = b2_res[name]["kw"]
            qqm = precompute_qq_matrices(sp152, col_center=kw["col_center"])
            dkw = {k: v for k, v in kw.items() if k != "col_center"}
            return lambda S, s: L.post(diffuse_subset(S, s, sp152.nq[s], qqm, **dkw), *L.TWO)
        elif kind == "B3":
            info = b3_res[name]
            b1_fn = get_b1(info["b1"])
            kw = b2_res[info["b2"]]["kw"]
            qqm = precompute_qq_matrices(sp152, col_center=kw["col_center"])
            dkw = {k: v for k, v in kw.items() if k != "col_center"}
            return lambda S, s: b1_fn(diffuse_subset(S, s, sp152.nq[s], qqm, **dkw), s)
        raise ValueError(kind)

    # Full val report for best Part B
    print("\n=== Full val report for OVERALL BEST Part B ===", flush=True)
    post_best_v = make_post_fn(V, best_kind, best_name)
    rv_xb, _ = V.evaluate_custom(V.S_base, post_best_v, V.subs_xb, ps=(0.08, 0.1), use_lr=True)
    rv_orig, _ = V.evaluate_custom(V.S_base, post_best_v, V.subs_orig, ps=(0.0, 0.08, 0.1), use_lr=True)
    for ln in C.format_diff(V, base_xb, rv_xb, (0.08, 0.1), label="[xb] ")[0]:
        print(ln, flush=True)
    print(C.format_breakdown(V, base_xb, rv_xb, p=0.08), flush=True)
    for ln in C.format_diff(V, base_orig, rv_orig, (0.0, 0.08, 0.1), label="[orig] ")[0]:
        print(ln, flush=True)
    print(C.format_breakdown(V, base_orig, rv_orig, p=0.08), flush=True)

    sel_out = dict(
        best_kind=best_kind, best_name=best_name, best_dxb=best_dxb, best_dp0=best_dp0,
        best_b1=best_b1, best_b2=best_b2,
        best_b2_kw=b2_res[best_b2]["kw"] if best_b2 else None,
        b3_info=b3_res.get(best_name),
    )
    with open(C.RUN_DIR / "partB_sel.json", "w") as f:
        json.dump(sel_out, f, indent=2)

    if args.confirm_test:
        print("\n=== [FINAL SINGLE CONFIRMATION] Part B on v2 big test ===", flush=True)
        T = C.Split152("test", graph=graph)
        bt_orig, _ = T.evaluate_std(T.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
        bt_xb, _ = T.evaluate_std(T.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)
        post_best_t = make_post_fn(T, best_kind, best_name)
        rt_xb, _ = T.evaluate_custom(T.S_base, post_best_t, T.subs_xb, ps=(0.08, 0.1), use_lr=True)
        rt_orig, _ = T.evaluate_custom(T.S_base, post_best_t, T.subs_orig, ps=(0.0, 0.08, 0.1), use_lr=True)
        for ln in C.format_diff(T, bt_xb, rt_xb, (0.08, 0.1), label="[xb] ")[0]:
            print(ln, flush=True)
        print(C.format_breakdown(T, bt_xb, rt_xb, p=0.08), flush=True)
        for ln in C.format_diff(T, bt_orig, rt_orig, (0.0, 0.08, 0.1), label="[orig] ")[0]:
            print(ln, flush=True)
        print(C.format_breakdown(T, bt_orig, rt_orig, p=0.08), flush=True)

    print(f"\nDone Part B in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
