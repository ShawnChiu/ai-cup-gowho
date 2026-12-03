"""Part A of B152: Spherical Probabilistic Backend (PSDA + Empirical-Bayes Shrunken vMF Mixture).

Evaluates on v2 big val ONLY during exploration & selection.
Final single confirmation on v2 big test is triggered separately via --confirm-test.
"""
import argparse
import json
import time
import numpy as np
from scipy.special import logsumexp

import common152 as C
import lib146 as L
from gowho.ensemble import official_points
from gowho.matching import colour_prototypes, l2_normalize
from gowho.moveseq.evaluation import prototype_scores


# ---------------------------------------------------------------------------
# 1. Exact PSDA (Brümmer et al. 2022 / Sholokhov et al. ICASSP 2023)
# ---------------------------------------------------------------------------

def vmf_kappa_mle(r_bar: float, d: int = 256) -> float:
    """Sra (2012) accurate approximation + 3 Newton steps for A_d(kappa) = r_bar."""
    r = float(np.clip(r_bar, 1e-6, 1.0 - 1e-6))
    k = r * (d - r * r) / (1.0 - r * r)
    for _ in range(3):
        eps = max(1e-4, 1e-5 * k)
        fp = (C.log_vmf_norm_const_inv(k + eps, d) - C.log_vmf_norm_const_inv(k - eps, d)) / (2 * eps)
        fpp = (
            C.log_vmf_norm_const_inv(k + eps, d)
            - 2.0 * C.log_vmf_norm_const_inv(k, d)
            + C.log_vmf_norm_const_inv(k - eps, d)
        ) / (eps * eps)
        if abs(fpp) < 1e-12:
            break
        k = max(1e-4, k - (fp - r) / fpp)
    return float(k)


def estimate_psda_params(G: np.ndarray, owner: np.ndarray, n_cand: int):
    """Estimate (b, w, mu0) purely from gallery (zero answers!)."""
    G64 = l2_normalize(G.astype(np.float64))
    d = G64.shape[1]
    sums = np.zeros((n_cand, d), dtype=np.float64)
    np.add.at(sums, owner, G64)

    protos = l2_normalize(sums)
    mean_proto = protos.mean(axis=0)
    r_b = float(np.linalg.norm(mean_proto))
    mu0 = mean_proto / max(r_b, 1e-12)
    b_mle = vmf_kappa_mle(r_b, d) if r_b > 1e-4 else 0.0

    # Leave-one-out within-player cosine (unbiased for finite n_c=10)
    loo_dir = l2_normalize(sums[owner] - G64)
    r_w_loo = float(np.mean(np.sum(G64 * loo_dir, axis=1)))
    r_w_naive = float(np.mean(np.sum(G64 * protos[owner], axis=1)))
    w_mle = vmf_kappa_mle(r_w_loo, d)

    # Exact gallery EM refinement for (b, w, mu0)
    b_em, w_em, mu0_em = max(b_mle, 1.0), w_mle, mu0.copy()
    for _ in range(10):
        eta = b_em * mu0_em[None, :] + w_em * sums
        eta_norm = np.linalg.norm(eta, axis=1, keepdims=True)
        eps = np.maximum(1e-4, 1e-5 * eta_norm)
        Ad = (
            C.log_vmf_norm_const_inv(eta_norm + eps, d)
            - C.log_vmf_norm_const_inv(eta_norm - eps, d)
        ) / (2 * eps)
        Ez = Ad * (eta / np.maximum(eta_norm, 1e-12))
        Ez_mean = Ez.mean(axis=0)
        rb_em = float(np.linalg.norm(Ez_mean))
        mu0_em = Ez_mean / max(rb_em, 1e-12)
        b_em = vmf_kappa_mle(rb_em, d) if rb_em > 1e-4 else 0.0
        rw_em = float(np.sum(sums * Ez) / len(G64))
        w_em = vmf_kappa_mle(rw_em, d)

    return dict(
        b_mle=b_mle, w_mle=w_mle, mu0_mle=mu0, r_b=r_b, r_w_loo=r_w_loo, r_w_naive=r_w_naive,
        b_em=b_em, w_em=w_em, mu0_em=mu0_em,
    )


def psda_llr_from_sums(s_q: np.ndarray, s_c: np.ndarray, b: float, w: float, mu0: np.ndarray) -> np.ndarray:
    """Compute exact (n_q, n_c) PSDA LLR matrix from sufficient statistic sums s_q and s_c."""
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

    phi0 = float(C.log_vmf_norm_const_inv(n0, d))
    phic = C.log_vmf_norm_const_inv(nc, d)
    phiq = C.log_vmf_norm_const_inv(nq, d)
    phicq = C.log_vmf_norm_const_inv(ncq, d)
    return phicq + phi0 - phic[None, :] - phiq[:, None]


def psda_scores(
    gal: np.ndarray,
    gal_owner: np.ndarray,
    gal_black: np.ndarray,
    q: np.ndarray,
    q_question: np.ndarray,
    q_black: np.ndarray,
    n_cand: int,
    *,
    mode: str = "raw",  # "raw", "col_center", "col_shrunk"
    use_em: bool = True,
    w_scale: float = 1.0,
    b_scale: float = 1.0,
    shrink: float = 10.0,
    hub_weight: float = 0.5,
    hub_k: int = 30,
    len_norm: str = "none",  # "none", "div_nq", "div_sqrt", "per_game_mean"
):
    """Exact PSDA scoring matrix (n_q, n_cand)."""
    G = l2_normalize(gal.astype(np.float64))
    Q = l2_normalize(q.astype(np.float64))
    gb = np.asarray(gal_black, bool)
    qb = np.asarray(q_black, bool)
    n_q = int(q_question.max()) + 1
    d = G.shape[1]

    if mode == "col_center":
        mu_b = G[gb].mean(axis=0, keepdims=True)
        mu_w = G[~gb].mean(axis=0, keepdims=True)
        G = l2_normalize(np.where(gb[:, None], G - mu_b, G - mu_w))
        Q = l2_normalize(np.where(qb[:, None], Q - mu_b, Q - mu_w))

    params = estimate_psda_params(G, gal_owner, n_cand)
    b = (params["b_em"] if use_em else params["b_mle"]) * b_scale
    w = (params["w_em"] if use_em else params["w_mle"]) * w_scale
    mu0 = params["mu0_em"] if use_em else params["mu0_mle"]
    nq_counts = np.bincount(q_question, minlength=n_q).astype(np.float64)

    if mode in ("raw", "col_center"):
        s_c = np.zeros((n_cand, d), dtype=np.float64)
        np.add.at(s_c, gal_owner, G)
        if len_norm == "per_game_mean":
            per_g = psda_llr_from_sums(Q, s_c, b, w, mu0)
            S = np.zeros((n_q, n_cand), dtype=np.float64)
            np.add.at(S, q_question, per_g)
            S /= nq_counts[:, None]
        else:
            s_q = np.zeros((n_q, d), dtype=np.float64)
            np.add.at(s_q, q_question, Q)
            S = psda_llr_from_sums(s_q, s_c, b, w, mu0)
            if len_norm == "div_nq":
                S = S / nq_counts[:, None]
            elif len_norm == "div_sqrt":
                S = S / np.sqrt(nq_counts)[:, None]

        if hub_weight > 0:
            H = psda_llr_from_sums(G, s_c, b, w, mu0)
            H[np.arange(len(G)), gal_owner] = -np.inf
            hub = np.partition(H, -hub_k, axis=0)[-hub_k:].mean(axis=0)
            if len_norm == "none":
                S = S - hub_weight * nq_counts[:, None] * hub[None, :]
            elif len_norm == "div_sqrt":
                S = S - hub_weight * np.sqrt(nq_counts)[:, None] * hub[None, :]
            else:
                S = S - hub_weight * hub[None, :]
        return S, params

    elif mode == "col_shrunk":
        cnt_all = np.bincount(gal_owner, minlength=n_cand).astype(np.float64)
        tot_all = np.zeros((n_cand, d), dtype=np.float64)
        np.add.at(tot_all, gal_owner, G)
        mean_all = tot_all / cnt_all[:, None]

        s_c_col = np.zeros((2, n_cand, d), dtype=np.float64)
        for side, mask in enumerate((gb, ~gb)):
            sc_raw = np.zeros((n_cand, d), dtype=np.float64)
            np.add.at(sc_raw, gal_owner[mask], G[mask])
            nc_side = np.bincount(gal_owner[mask], minlength=n_cand).astype(np.float64)
            s_c_col[side] = (cnt_all / (nc_side + shrink))[:, None] * (sc_raw + shrink * mean_all)

        if len_norm == "per_game_mean":
            per_g = np.empty((len(Q), n_cand), dtype=np.float64)
            if np.any(qb):
                per_g[qb] = psda_llr_from_sums(Q[qb], s_c_col[0], b, w, mu0)
            if np.any(~qb):
                per_g[~qb] = psda_llr_from_sums(Q[~qb], s_c_col[1], b, w, mu0)
            S = np.zeros((n_q, n_cand), dtype=np.float64)
            np.add.at(S, q_question, per_g)
            S /= nq_counts[:, None]
        else:
            s_qb = np.zeros((n_q, d), dtype=np.float64)
            s_qw = np.zeros((n_q, d), dtype=np.float64)
            np.add.at(s_qb, q_question[qb], Q[qb])
            np.add.at(s_qw, q_question[~qb], Q[~qb])
            S = psda_llr_from_sums(s_qb, s_c_col[0], b, w, mu0) + psda_llr_from_sums(s_qw, s_c_col[1], b, w, mu0)
            if len_norm == "div_nq":
                S = S / nq_counts[:, None]
            elif len_norm == "div_sqrt":
                S = S / np.sqrt(nq_counts)[:, None]

        if hub_weight > 0:
            H = np.empty((len(G), n_cand), dtype=np.float64)
            H[gb] = psda_llr_from_sums(G[gb], s_c_col[0], b, w, mu0)
            H[~gb] = psda_llr_from_sums(G[~gb], s_c_col[1], b, w, mu0)
            H[np.arange(len(G)), gal_owner] = -np.inf
            hub = np.partition(H, -hub_k, axis=0)[-hub_k:].mean(axis=0)
            if len_norm == "none":
                S = S - hub_weight * nq_counts[:, None] * hub[None, :]
            elif len_norm == "div_sqrt":
                S = S - hub_weight * np.sqrt(nq_counts)[:, None] * hub[None, :]
            else:
                S = S - hub_weight * hub[None, :]
        return S, params
    else:
        raise ValueError(mode)


# ---------------------------------------------------------------------------
# 2. Empirical-Bayes Shrunken vMF Mixture (LogSumExp)
# ---------------------------------------------------------------------------

def eb_vmf_mixture_scores(
    gal: np.ndarray,
    gal_owner: np.ndarray,
    gal_black: np.ndarray,
    q: np.ndarray,
    q_question: np.ndarray,
    q_black: np.ndarray,
    n_cand: int,
    *,
    lam: float = 0.6,
    tau: float = 15.0,
    shrink: float = 10.0,
    game_hub_w: float = 0.5,
    game_hub_k: int = 30,
    cand_hub_w: float = 0.0,
    col_center: bool = True,
    same_col_bonus: float = 0.0,
):
    """Empirical-Bayes Shrunken vMF Mixture (LogSumExp) for multimodal/inconsistent players."""
    G = l2_normalize(gal.astype(np.float64))
    Q = l2_normalize(q.astype(np.float64))
    gb = np.asarray(gal_black, bool)
    qb = np.asarray(q_black, bool)
    n_q = int(q_question.max()) + 1
    N_g = len(G)

    if col_center:
        mu_b = G[gb].mean(axis=0, keepdims=True)
        mu_w = G[~gb].mean(axis=0, keepdims=True)
        G = l2_normalize(np.where(gb[:, None], G - mu_b, G - mu_w))
        Q = l2_normalize(np.where(qb[:, None], Q - mu_b, Q - mu_w))

    protos = colour_prototypes(G.astype(np.float32), gal_owner, gb, n_cand, shrinkage=shrink).astype(np.float64)
    mu_g = np.where(gb[:, None], protos[0][gal_owner], protos[1][gal_owner])
    G_tilde = l2_normalize((1.0 - lam) * G + lam * mu_g)

    if game_hub_w > 0:
        hub_g = np.empty(N_g, dtype=np.float64)
        G32 = G.astype(np.float32)
        Gt32 = G_tilde.astype(np.float32)
        for s0 in range(0, N_g, 1500):
            s1 = min(N_g, s0 + 1500)
            sim_blk = G32 @ Gt32[s0:s1].T
            sim_blk[gal_owner[:, None] == gal_owner[None, s0:s1]] = -np.inf
            hub_g[s0:s1] = np.partition(sim_blk, -game_hub_k, axis=0)[-game_hub_k:].mean(axis=0)
    else:
        hub_g = np.zeros(N_g, dtype=np.float64)

    counts = np.bincount(gal_owner, minlength=n_cand)
    assert np.all(counts == counts[0]), "Expected uniform gallery size per candidate"
    m = int(counts[0])
    order = np.argsort(gal_owner, kind="stable")
    Gt_ord = G_tilde[order]
    hub_ord = hub_g[order]
    gb_ord = gb[order]

    def score_games(X, xb):
        out = np.empty((len(X), n_cand), dtype=np.float64)
        for s0 in range(0, len(X), 1024):
            s1 = min(len(X), s0 + 1024)
            sims = X[s0:s1] @ Gt_ord.T - game_hub_w * hub_ord[None, :]
            if same_col_bonus != 0.0:
                sims = sims + same_col_bonus * (xb[s0:s1, None] == gb_ord[None, :])
            sims = sims.reshape(s1 - s0, n_cand, m)
            out[s0:s1] = (logsumexp(tau * sims, axis=2) - np.log(m)) / tau
        return out

    per_q = score_games(Q, qb)
    S = np.zeros((n_q, n_cand), dtype=np.float64)
    np.add.at(S, q_question, per_q)
    nq_counts = np.bincount(q_question, minlength=n_q).astype(np.float64)
    S /= nq_counts[:, None]

    if cand_hub_w > 0:
        H = score_games(G, gb)
        H[np.arange(N_g), gal_owner] = -np.inf
        chub = np.partition(H, -30, axis=0)[-30:].mean(axis=0)
        S = S - cand_hub_w * chub[None, :]
    return S


# ---------------------------------------------------------------------------
# Helpers & Evaluation
# ---------------------------------------------------------------------------

def candidate_consistency(emb, n_cand):
    G = l2_normalize(emb["fwd_gal"].astype(np.float64))
    own = emb["gal_owner"]
    sums = np.zeros((n_cand, G.shape[1]))
    np.add.at(sums, own, G)
    loo_dir = l2_normalize(sums[own] - G)
    g_cos = np.sum(G * loo_dir, axis=1)
    return np.bincount(own, weights=g_cos, minlength=n_cand) / np.bincount(own, minlength=n_cand)


def standalone_metrics(S, V, low_cons_mask, ref_proto):
    pts = official_points(S, V.truth)
    t1 = float((S.argmax(1) == V.truth).mean())
    b_nq = {k: float(pts[V.nq == k].mean()) for k in (1, 2, 3, 5)}
    low_pts = float(pts[low_cons_mask].mean())
    hi_pts = float(pts[~low_cons_mask].mean())
    r_proto = L.row_pearson(S, ref_proto)
    r_ens = L.row_pearson(S, V.ens135)
    return dict(pts=float(pts.mean()), top1=t1, nq=b_nq, low_cons=low_pts, hi_cons=hi_pts, r_proto=r_proto, r_ens=r_ens)


def run_two_member(V, fn):
    s63 = fn(V.emb_b63)
    s80 = fn(V.emb_b80)
    return 0.5 * (L.gz(s63) + L.gz(s80)), s63, s80


PSDA_CONFIGS = [
    ("PSDA_raw_em_h0", dict(mode="raw", use_em=True, w_scale=1.0, hub_weight=0.0, len_norm="none")),
    ("PSDA_raw_em_h05", dict(mode="raw", use_em=True, w_scale=1.0, hub_weight=0.5, len_norm="none")),
    ("PSDA_raw_mle_h05", dict(mode="raw", use_em=False, w_scale=1.0, hub_weight=0.5, len_norm="none")),
    ("PSDA_raw_divnq_h05", dict(mode="raw", use_em=True, w_scale=1.0, hub_weight=0.5, len_norm="div_nq")),
    ("PSDA_raw_divsqrt_h05", dict(mode="raw", use_em=True, w_scale=1.0, hub_weight=0.5, len_norm="div_sqrt")),
    ("PSDA_raw_pgmean_h05", dict(mode="raw", use_em=True, w_scale=1.0, hub_weight=0.5, len_norm="per_game_mean")),
    ("PSDA_colcen_h0", dict(mode="col_center", use_em=True, w_scale=1.0, hub_weight=0.0, len_norm="none")),
    ("PSDA_colcen_h05", dict(mode="col_center", use_em=True, w_scale=1.0, hub_weight=0.5, len_norm="none")),
    ("PSDA_colcen_divnq_h05", dict(mode="col_center", use_em=True, w_scale=1.0, hub_weight=0.5, len_norm="div_nq")),
    ("PSDA_colcen_divsqrt_h05", dict(mode="col_center", use_em=True, w_scale=1.0, hub_weight=0.5, len_norm="div_sqrt")),
    ("PSDA_colcen_pgmean_h05", dict(mode="col_center", use_em=True, w_scale=1.0, hub_weight=0.5, len_norm="per_game_mean")),
    ("PSDA_colsh_h0", dict(mode="col_shrunk", use_em=True, w_scale=1.0, hub_weight=0.0, len_norm="none")),
    ("PSDA_colsh_h05", dict(mode="col_shrunk", use_em=True, w_scale=1.0, hub_weight=0.5, len_norm="none")),
    ("PSDA_colsh_divnq_h05", dict(mode="col_shrunk", use_em=True, w_scale=1.0, hub_weight=0.5, len_norm="div_nq")),
    ("PSDA_colsh_divsqrt_h05", dict(mode="col_shrunk", use_em=True, w_scale=1.0, hub_weight=0.5, len_norm="div_sqrt")),
    ("PSDA_colsh_pgmean_h05", dict(mode="col_shrunk", use_em=True, w_scale=1.0, hub_weight=0.5, len_norm="per_game_mean")),
    ("PSDA_colsh_w05_divnq_h05", dict(mode="col_shrunk", use_em=True, w_scale=0.5, hub_weight=0.5, len_norm="div_nq")),
    ("PSDA_colsh_w15_divnq_h05", dict(mode="col_shrunk", use_em=True, w_scale=1.5, hub_weight=0.5, len_norm="div_nq")),
    ("PSDA_colsh_w20_divnq_h05", dict(mode="col_shrunk", use_em=True, w_scale=2.0, hub_weight=0.5, len_norm="div_nq")),
    ("PSDA_colsh_divnq_h075", dict(mode="col_shrunk", use_em=True, w_scale=1.0, hub_weight=0.75, len_norm="div_nq")),
]

VMF_CONFIGS = [
    ("vMFmix_l05_t10_gh05", dict(lam=0.5, tau=10.0, game_hub_w=0.5, cand_hub_w=0.0, col_center=True)),
    ("vMFmix_l05_t20_gh05", dict(lam=0.5, tau=20.0, game_hub_w=0.5, cand_hub_w=0.0, col_center=True)),
    ("vMFmix_l05_t30_gh05", dict(lam=0.5, tau=30.0, game_hub_w=0.5, cand_hub_w=0.0, col_center=True)),
    ("vMFmix_l03_t20_gh05", dict(lam=0.3, tau=20.0, game_hub_w=0.5, cand_hub_w=0.0, col_center=True)),
    ("vMFmix_l07_t20_gh05", dict(lam=0.7, tau=20.0, game_hub_w=0.5, cand_hub_w=0.0, col_center=True)),
    ("vMFmix_l05_t20_gh05_ch03", dict(lam=0.5, tau=20.0, game_hub_w=0.5, cand_hub_w=0.3, col_center=True)),
    ("vMFmix_l03_t15_gh05_ch03", dict(lam=0.3, tau=15.0, game_hub_w=0.5, cand_hub_w=0.3, col_center=True)),
    ("vMFmix_l05_t20_gh05_nc", dict(lam=0.5, tau=20.0, game_hub_w=0.5, cand_hub_w=0.0, col_center=False)),
    ("vMFmix_l05_t20_gh05_cb02", dict(lam=0.5, tau=20.0, game_hub_w=0.5, cand_hub_w=0.0, col_center=True, same_col_bonus=0.02)),
    ("vMFmix_l07_t15_gh05_ch03", dict(lam=0.7, tau=15.0, game_hub_w=0.5, cand_hub_w=0.3, col_center=True)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-test", action="store_true", help="Run single final confirmation on test after val selection")
    args = ap.parse_args()

    t0 = time.time()
    graph = C.build_opponent_graph()
    V = C.Split152("val", graph=graph)
    n_cand = len(V.cids)

    cons = 0.5 * (candidate_consistency(V.emb_b63, n_cand) + candidate_consistency(V.emb_b80, n_cand))
    q25 = float(np.quantile(cons, 0.25))
    low_cons_q = cons[V.truth] <= q25
    print("=== Part A: Candidate consistency stats (val) ===", flush=True)
    print(f"   mean={cons.mean():.4f}, std={cons.std():.4f}, q25={q25:.4f}, min={cons.min():.4f}, max={cons.max():.4f} (low-cons qs: {low_cons_q.sum()}/2000)", flush=True)

    proto_mix, _, _ = run_two_member(
        V,
        lambda e: prototype_scores(e["fwd_gal"], e["gal_owner"], e["gal_black"], e["fwd_q"], e["q_question"], e["q_black"], n_cand).astype(np.float64),
    )
    m_proto = standalone_metrics(proto_mix, V, low_cons_q, proto_mix)
    print(
        f"\n[Ref: Proto (b63c+b80enr)] pts={m_proto['pts']:.4f} top1={m_proto['top1']:.4f} "
        f"(1g={m_proto['nq'][1]:.4f} 2g={m_proto['nq'][2]:.4f} 3g={m_proto['nq'][3]:.4f} 5g={m_proto['nq'][5]:.4f}) "
        f"lowCons={m_proto['low_cons']:.4f} hiCons={m_proto['hi_cons']:.4f} r_ens={m_proto['r_ens']:.4f}",
        flush=True,
    )

    print("\n=== Gallery-estimated PSDA parameters (zero answers!) ===", flush=True)
    for tag, emb in [("b63c", V.emb_b63), ("b80enr", V.emb_b80)]:
        p_raw = estimate_psda_params(emb["fwd_gal"], emb["gal_owner"], n_cand)
        print(
            f"   {tag} raw: r_b={p_raw['r_b']:.4f} b_mle={p_raw['b_mle']:.1f} b_em={p_raw['b_em']:.1f} | "
            f"r_w_loo={p_raw['r_w_loo']:.4f} w_mle={p_raw['w_mle']:.1f} w_em={p_raw['w_em']:.1f}",
            flush=True,
        )

    print("\n=== Part A1: PSDA variants standalone on val ===", flush=True)
    cand_mats = {}
    for name, kw in PSDA_CONFIGS:
        S_mix, _, _ = run_two_member(
            V,
            lambda e, kw=kw: psda_scores(
                e["fwd_gal"], e["gal_owner"], e["gal_black"], e["fwd_q"], e["q_question"], e["q_black"], n_cand, **kw
            )[0],
        )
        cand_mats[name] = S_mix
        m = standalone_metrics(S_mix, V, low_cons_q, proto_mix)
        print(
            f"   {name:26s}: pts={m['pts']:.4f} ({m['pts']-m_proto['pts']:+.4f}) top1={m['top1']:.4f} "
            f"[1g={m['nq'][1]:.4f} 2g={m['nq'][2]:.4f} 3g={m['nq'][3]:.4f} 5g={m['nq'][5]:.4f}] "
            f"lowC={m['low_cons']:.4f} ({m['low_cons']-m_proto['low_cons']:+.4f}) r_proto={m['r_proto']:.4f}",
            flush=True,
        )

    print("\n=== Part A2: Empirical-Bayes Shrunken vMF Mixture (LogSumExp) standalone on val ===", flush=True)
    for name, kw in VMF_CONFIGS:
        S_mix, _, _ = run_two_member(
            V,
            lambda e, kw=kw: eb_vmf_mixture_scores(
                e["fwd_gal"], e["gal_owner"], e["gal_black"], e["fwd_q"], e["q_question"], e["q_black"], n_cand, **kw
            ),
        )
        cand_mats[name] = S_mix
        m = standalone_metrics(S_mix, V, low_cons_q, proto_mix)
        print(
            f"   {name:26s}: pts={m['pts']:.4f} ({m['pts']-m_proto['pts']:+.4f}) top1={m['top1']:.4f} "
            f"[1g={m['nq'][1]:.4f} 2g={m['nq'][2]:.4f} 3g={m['nq'][3]:.4f} 5g={m['nq'][5]:.4f}] "
            f"lowC={m['low_cons']:.4f} ({m['low_cons']-m_proto['low_cons']:+.4f}) r_proto={m['r_proto']:.4f}",
            flush=True,
        )

    print("\n=== Part A3: Standalone Sinkhorn (no LR, fast check on orig p=0.08) ===", flush=True)
    proto_sh, _ = V.evaluate_std(proto_mix * (V.ens135.std() / proto_mix.std()), scheme="orig", ps=(0.08,), use_lr=False)
    v_proto_sh = L.val_of(proto_sh[0.08])
    print(f"   Proto (b63c+b80enr) Sinkhorn p=0.08: {v_proto_sh:.4f}", flush=True)

    sh_scores = {}
    for name, S_mat in cand_mats.items():
        S_scaled = S_mat * (V.ens135.std() / S_mat.std())
        r, _ = V.evaluate_std(S_scaled, scheme="orig", ps=(0.08,), use_lr=False)
        val_sh = L.val_of(r[0.08])
        sh_scores[name] = val_sh
        print(f"   {name:26s} Sinkhorn p=0.08: {val_sh:.4f} ({val_sh - v_proto_sh:+.4f})", flush=True)

    psda_names = [k for k in cand_mats if k.startswith("PSDA_")]
    vmf_names = [k for k in cand_mats if k.startswith("vMFmix_")]
    top_psda = sorted(psda_names, key=lambda k: sh_scores[k], reverse=True)[:2]
    if "PSDA_colsh_h05" not in top_psda:
        top_psda.append("PSDA_colsh_h05")
    top_vmf = sorted(vmf_names, key=lambda k: sh_scores[k], reverse=True)[:2]
    selected_for_mix = list(dict.fromkeys(top_psda + top_vmf))
    combo_name = "COMBO_psda_vmf"
    cand_mats[combo_name] = 0.5 * L.gz(cand_mats[top_psda[0]]) + 0.5 * L.gz(cand_mats[top_vmf[0]])
    selected_for_mix.append(combo_name)

    print("\n=== Part A4: Mixing into full B135-local pipeline (S_base + Sinkhorn + LR) on val p=0.08 ===", flush=True)
    base_val, _ = V.evaluate_std(V.S_base, scheme="orig", ps=(0.08,), use_lr=True)
    v_base = L.val_of(base_val[0.08])
    print(f"   S_base val orig p=0.08: {v_base:.4f}", flush=True)

    best_cfg = None
    best_diff = -1e9
    for name in selected_for_mix:
        X = cand_mats[name]
        for b_w in (0.05, 0.15, 0.30):
            S_try = L.mix(V.S_base, X, b_w)
            r, _ = V.evaluate_std(S_try, scheme="orig", ps=(0.08,), use_lr=True)
            v = L.val_of(r[0.08])
            d = v - v_base
            sd = L.paired_sd(base_val[0.08], r[0.08], V.truth)
            print(f"   mix(S_base, {name:26s}, b={b_w:.2f}): {v:.4f}  diff {d:+.4f}  sd {sd:.4f}", flush=True)
            if d > best_diff + 1e-12:
                best_diff = d
                best_cfg = (name, b_w)

    print("\n=== Part A4b: Mixing into F135 before rank+comm on val p=0.08 ===", flush=True)
    for name in [top_psda[0], top_vmf[0], combo_name]:
        X = cand_mats[name]
        for b_w in (0.10, 0.25):
            Fm = L.mix(V.F135, X, b_w)
            sd_f = Fm.std()
            S_try = Fm + 0.5 * sd_f * V.rank + 0.2 * sd_f * V.comm
            r, _ = V.evaluate_std(S_try, scheme="orig", ps=(0.08,), use_lr=True)
            v = L.val_of(r[0.08])
            d = v - v_base
            sd = L.paired_sd(base_val[0.08], r[0.08], V.truth)
            print(f"   preRC({name:26s}, b={b_w:.2f}): {v:.4f}  diff {d:+.4f}  sd {sd:.4f}", flush=True)
            if d > best_diff + 1e-12:
                best_diff = d
                best_cfg = ("preRC:" + name, b_w)

    print(f"\n>>> Best Part A on val orig p=0.08: {best_cfg} (diff {best_diff:+.4f})", flush=True)

    def build_best(sp152):
        nc = len(sp152.cids)
        cfg_name, bw = best_cfg
        pre_rc = cfg_name.startswith("preRC:")
        raw_name = cfg_name[len("preRC:"):] if pre_rc else cfg_name

        def get_X(nm):
            if nm == combo_name:
                return 0.5 * L.gz(get_X(top_psda[0])) + 0.5 * L.gz(get_X(top_vmf[0]))
            for n_, kw_ in PSDA_CONFIGS:
                if n_ == nm:
                    return run_two_member(sp152, lambda e, kw=kw_: psda_scores(
                        e["fwd_gal"], e["gal_owner"], e["gal_black"], e["fwd_q"], e["q_question"], e["q_black"], nc, **kw
                    )[0])[0]
            for n_, kw_ in VMF_CONFIGS:
                if n_ == nm:
                    return run_two_member(sp152, lambda e, kw=kw_: eb_vmf_mixture_scores(
                        e["fwd_gal"], e["gal_owner"], e["gal_black"], e["fwd_q"], e["q_question"], e["q_black"], nc, **kw
                    ))[0]
            raise ValueError(nm)

        X = get_X(raw_name)
        if pre_rc:
            Fm = L.mix(sp152.F135, X, bw)
            sd_f = Fm.std()
            return Fm + 0.5 * sd_f * sp152.rank + 0.2 * sd_f * sp152.comm
        return L.mix(sp152.S_base, X, bw)

    S_best_val = build_best(V)
    print("\n=== Full val report for best Part A config ===", flush=True)
    for scheme, ps in [("orig", (0.0, 0.08, 0.1)), ("xb", (0.08, 0.1))]:
        bv, _ = V.evaluate_std(V.S_base, scheme=scheme, ps=ps, use_lr=True)
        cv, _ = V.evaluate_std(S_best_val, scheme=scheme, ps=ps, use_lr=True)
        lines, _ = C.format_diff(V, bv, cv, ps, label=f"[{scheme}] ")
        for ln in lines:
            print(ln, flush=True)
        print(C.format_breakdown(V, bv, cv, p=0.08), flush=True)

    sel_info = dict(best_cfg=best_cfg, best_diff=best_diff, top_psda=top_psda, top_vmf=top_vmf)
    with open(C.RUN_DIR / "partA_sel.json", "w") as f:
        json.dump(sel_info, f, indent=2)

    if args.confirm_test:
        print("\n=== [FINAL SINGLE CONFIRMATION] Part A on v2 big test ===", flush=True)
        T = C.Split152("test", graph=graph)
        S_best_test = build_best(T)
        for scheme, ps in [("orig", (0.0, 0.08, 0.1)), ("xb", (0.08, 0.1))]:
            bt, _ = T.evaluate_std(T.S_base, scheme=scheme, ps=ps, use_lr=True)
            ct, _ = T.evaluate_std(S_best_test, scheme=scheme, ps=ps, use_lr=True)
            lines, _ = C.format_diff(T, bt, ct, ps, label=f"[{scheme}] ")
            for ln in lines:
                print(ln, flush=True)
            print(C.format_breakdown(T, bt, ct, p=0.08), flush=True)

    print(f"\nDone Part A in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
