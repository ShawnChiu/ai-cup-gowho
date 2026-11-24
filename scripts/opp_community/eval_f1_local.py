"""Issue #198 Sub-Track F1 (Leak-Free 6,807 Track):
Soft Top-K + Multi-Hop PPR + IDF Opponent Community Graph on Grand_v1_Full.

Strict protocol:
  1. Verify exact reproduction of Grand_v1_Full on val (diff == 0).
  2. Select single (graph_op, vote_rule, w_comm) strictly on v2 big val ONLY.
  3. Only if val primary metric (0.5*orig_0.08 + 0.5*xbd_0.08) > 0 on both schemes,
     evaluate ONCE on blind v2 big test!
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(os.environ.get("GOWHO_ROOT", "/home/shawn/Projects/ai_cup_gowho"))
for _p in (ROOT / "src", Path(__file__).resolve().parents[1] / "grand_eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lib146 as L
from grand_bench import GrandSplit, compare_eval
from gowho.rankprior import RankPriorModel, load_head, opponent_class_probs

OUT_DIR = ROOT / "runs/f1_ppr_comm"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_raw_coplay_adj_6807(min_conf: float = 0.85) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Return (W_90, W_soft) symmetric co-play adjacency on 6,807 train players ONLY (zero val/test leakage)."""
    meta = pd.read_parquet(ROOT / "data/processed/train/meta.parquet")
    spl = pd.read_csv(ROOT / "data/interim/splits_v2.csv").set_index("player_idx").sort_index()
    old_idx = np.flatnonzero(spl.split.to_numpy() == "train")
    T = len(old_idx)
    assert T == 6807
    cls = np.full(int(meta.player_idx.max()) + 1, -1, dtype=np.int64)
    cls[old_idx] = np.arange(T)

    h = np.load(ROOT / "runs/b120_opplabel/heads.npz")
    conf, opp_cls = h["a_opp"][0], h["a_opp"][1].astype(np.int64)
    own_cls = cls[meta.player_idx.to_numpy()[h["a_opp_rows"]]]

    k90 = (conf >= 0.90) & (own_cls >= 0)
    a90 = sp.coo_matrix((np.ones(k90.sum(), np.float64), (own_cls[k90], opp_cls[k90])), shape=(T, T)).tocsr()
    W90 = a90 + a90.T

    ks = (conf >= min_conf) & (own_cls >= 0)
    asoft = sp.coo_matrix((conf[ks].astype(np.float64), (own_cls[ks], opp_cls[ks])), shape=(T, T)).tocsr()
    Wsoft = asoft + asoft.T
    return W90, Wsoft


def make_graph_ops(W90: sp.csr_matrix, Wsoft: sp.csr_matrix) -> dict[str, tuple[sp.csr_matrix | np.ndarray, np.ndarray]]:
    """Build candidate graph propagation operators (M, col_idf)."""
    T = W90.shape[0]
    ops = {}

    # 0. Exact B134 baseline: D^{-1} W90, uniform col weight
    deg90 = np.asarray(W90.sum(axis=1)).ravel()
    A_row = sp.diags(1.0 / np.maximum(deg90, 1.0)) @ W90
    ops["b134_exact"] = (A_row, np.ones(T, dtype=np.float64))

    # Symmetric normalized adjacency on Wsoft: D^{-1/2} W D^{-1/2}
    degs = np.asarray(Wsoft.sum(axis=1)).ravel()
    inv_sqrt = sp.diags(1.0 / np.sqrt(np.maximum(degs, 1.0)))
    A_sym = (inv_sqrt @ Wsoft @ inv_sqrt).tocsr()
    A_sym2 = (A_sym @ A_sym).tocsr()

    A_row_s = (sp.diags(1.0 / np.maximum(degs, 1.0)) @ Wsoft).tocsr()
    A_row_s2 = (A_row_s @ A_row_s).tocsr()

    idf25 = (degs + 10.0) ** (-0.25)
    idf00 = np.ones(T, dtype=np.float64)

    ops["sym_1hop_idf"] = (A_sym, idf25)
    ops["sym_ppr2_a30_idf"] = ((0.70 * A_sym + 0.30 * A_sym2).tocsr(), idf25)
    ops["sym_ppr2_a50_idf"] = ((0.50 * A_sym + 0.50 * A_sym2).tocsr(), idf25)
    ops["row_ppr2_a35_idf"] = ((0.65 * A_row_s + 0.35 * A_row_s2).tocsr(), idf25)
    ops["row_ppr2_a35_noidf"] = ((0.65 * A_row_s + 0.35 * A_row_s2).tocsr(), idf00)
    return ops


def get_3head_probs(split_name: str, mfa_head: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    model = RankPriorModel.load(ROOT / "runs/b126_opprank/rank_prior.npz")
    emb_b63 = dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b63c_{split_name}.npz"))
    b80_tag = "b80val" if split_name == "val" else "b80test"
    emb_b80 = dict(np.load(ROOT / f"runs/b71_pool/emb/eval_{b80_tag}_{split_name}.npz"))
    emb_mfa = dict(np.load(ROOT / f"runs/c1_mfaconformer/out_v1/arcface/eval_mfa_{split_name}.npz"))
    head_b80 = load_head(ROOT / "runs/moveseq_nextmove_hd1/final.pt", len(model.class_rank))
    mfa_gal = emb_mfa["opp_gal"].astype(np.float32)
    mfa_gal /= np.maximum(np.linalg.norm(mfa_gal, axis=1, keepdims=True), 1e-12)
    mfa_q = emb_mfa["opp_q"].astype(np.float32)
    mfa_q /= np.maximum(np.linalg.norm(mfa_q, axis=1, keepdims=True), 1e-12)

    p_gal = (
        opponent_class_probs(emb_b63["opp_gal"], model.head, scale=model.scale)
        + opponent_class_probs(emb_b80["opp_gal"], head_b80, scale=model.scale)
        + opponent_class_probs(mfa_gal, mfa_head, scale=model.scale)
    ) / 3.0
    p_q = (
        opponent_class_probs(emb_b63["opp_q"], model.head, scale=model.scale)
        + opponent_class_probs(emb_b80["opp_q"], head_b80, scale=model.scale)
        + opponent_class_probs(mfa_q, mfa_head, scale=model.scale)
    ) / 3.0
    return p_gal, p_q, emb_b63["gal_owner"], emb_b63["q_question"], len(emb_b63["cids"]), len(emb_b63["qids"])


def compute_comm_variant(
    p_gal: np.ndarray,
    p_q: np.ndarray,
    gal_owner: np.ndarray,
    q_question: np.ndarray,
    n_c: int,
    n_q: int,
    M: sp.csr_matrix,
    col_idf: np.ndarray,
    vote_mode: str = "hard05",
) -> tuple[np.ndarray, float, float]:
    """Compute (comm_term, q_coverage, gal_loo_auc)."""
    T = p_gal.shape[1]

    def game_votes(probs: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
        if vote_mode == "hard05":
            top, cls = probs.max(axis=1), probs.argmax(axis=1)
            keep = top >= 0.5
            mat = sp.coo_matrix((top[keep].astype(np.float64), (np.flatnonzero(keep), cls[keep])), shape=(len(probs), T)).tocsr()
            return mat, keep
        if vote_mode == "soft_k5":
            k = 5
            idx = np.argpartition(-probs, k - 1, axis=1)[:, :k]
            vals = np.take_along_axis(probs, idx, axis=1).astype(np.float64)
            keep_entry = vals >= 0.06
            # Sharpen slightly so confident matches dominate while multi-candidate club matches survive
            w = np.where(keep_entry, vals ** 1.15, 0.0)
            rows = np.repeat(np.arange(len(probs)), k)[keep_entry.ravel()]
            cols = idx.ravel()[keep_entry.ravel()]
            dat = w.ravel()[keep_entry.ravel()]
            mat = sp.coo_matrix((dat, (rows, cols)), shape=(len(probs), T)).tocsr()
            has_game = probs.max(axis=1) >= 0.20
            return mat, has_game
        raise ValueError(vote_mode)

    Vg, ok_g = game_votes(p_gal)
    Vq, ok_q = game_votes(p_q)

    # Aggregate per candidate / question
    Og = sp.coo_matrix((np.ones(len(p_gal)), (gal_owner, np.arange(len(p_gal)))), shape=(n_c, len(p_gal))).tocsr()
    Oq = sp.coo_matrix((np.ones(len(p_q)), (q_question, np.arange(len(p_q)))), shape=(n_q, len(p_q))).tocsr()

    Cg = ((Og @ Vg) @ M).toarray() * col_idf[None, :]
    Cq = ((Oq @ Vq) @ M).toarray() * col_idf[None, :]
    Cg /= np.maximum(np.linalg.norm(Cg, axis=1, keepdims=True), 1e-9)
    Cq /= np.maximum(np.linalg.norm(Cq, axis=1, keepdims=True), 1e-9)

    has_q = np.bincount(q_question, weights=ok_q.astype(float), minlength=n_q) > 0
    if vote_mode == "soft_k5":
        # Zero out rows without any >=0.20 opponent recognition
        Vq_masked = Vq.multiply(ok_q[:, None])
        Cq = ((Oq @ Vq_masked) @ M).toarray() * col_idf[None, :]
        Cq /= np.maximum(np.linalg.norm(Cq, axis=1, keepdims=True), 1e-9)

    term = Cq @ Cg.T
    term = term - term.mean(axis=1, keepdims=True)
    term[~has_q] = 0.0
    term = term / max(float(term.std()), 1e-12)

    # Diagnostic Gallery LOO AUC (exact loo_comm.py protocol on games with ok_g)
    Vg_m = Vg.multiply(ok_g[:, None]) if vote_mode == "soft_k5" else Vg
    Cgame = (Vg_m @ M).toarray() * col_idf[None, :]
    Ccand = np.zeros((n_c, T), dtype=np.float64)
    np.add.at(Ccand, gal_owner, Cgame)
    cand_norm_all = np.linalg.norm(Ccand, axis=1)
    aucs = []
    for g in np.flatnonzero(ok_g)[:2000]:
        gn = float(np.linalg.norm(Cgame[g]))
        if gn < 1e-9:
            continue
        c = int(gal_owner[g])
        prof_c = Ccand[c] - Cgame[g]
        nc_loo = float(np.linalg.norm(prof_c))
        if nc_loo < 1e-9:
            continue
        q = Cgame[g] / gn
        dots = Ccand @ q
        nrs = cand_norm_all.copy()
        dots[c] = float(prof_c @ q)
        nrs[c] = nc_loo
        valid = nrs > 1e-9
        s = np.where(valid, dots / np.maximum(nrs, 1e-9), -np.inf)
        oth = valid.copy()
        oth[c] = False
        aucs.append(float(np.mean(s[oth] < s[c]) + 0.5 * np.mean(s[oth] == s[c])))
    return term, float(has_q.mean()), float(np.mean(aucs))


def main():
    t0 = time.time()
    print("=== Issue #198 Sub-Track F1: Soft Multi-Hop PPR + IDF Opponent Community ===", flush=True)
    W90, Wsoft = build_raw_coplay_adj_6807(min_conf=0.85)
    ops = make_graph_ops(W90, Wsoft)

    gv = GrandSplit("val")
    base_val = gv.eval_S(gv.S_grand, schemes=("orig", "xbd"))
    p_gal_v, p_q_v, own_v, qq_v, nc_v, nq_v = get_3head_probs("val", gv.mfa_head)

    # 1. Exact baseline self-check
    c_exact, cov_ex, auc_ex = compute_comm_variant(p_gal_v, p_q_v, own_v, qq_v, nc_v, nq_v, *ops["b134_exact"], vote_mode="hard05")
    max_c_err = float(np.max(np.abs(c_exact - gv.c3)))
    print(f"[Self-Check] b134_exact vs gv.c3 max_abs_err = {max_c_err:.2e} | cov={cov_ex:.3f} | gal_LOO_AUC={auc_ex:.4f}", flush=True)
    assert max_c_err < 1e-5, max_c_err

    # 2. VAL Grid Selection (ONLY on val!)
    print("\n--- [VAL Selection] Sweeping (graph_op, vote_mode, w_comm) on Grand_v1_Full ---", flush=True)
    best_cfg = None
    best_score = -1e9
    best_stats = None
    val_records = []

    for op_name in ("sym_1hop_idf", "sym_ppr2_a30_idf", "sym_ppr2_a50_idf", "row_ppr2_a35_idf", "row_ppr2_a35_noidf"):
        M, idf = ops[op_name]
        for vmode in ("hard05", "soft_k5"):
            cm_v, cov_v, auc_v = compute_comm_variant(p_gal_v, p_q_v, own_v, qq_v, nc_v, nq_v, M, idf, vote_mode=vmode)
            for wc in (0.20, 0.25):
                S_cand = gv.build_S(comm_term=cm_v, w_comm=wc)
                res_c = gv.eval_S(S_cand, schemes=("orig", "xbd"), orig_ps=(0.08,), xb_ps=(0.08,))
                do = float(L.val_of(res_c["orig"][0.08]) - L.val_of(base_val["orig"][0.08]))
                sdo = float(L.paired_sd(base_val["orig"][0.08], res_c["orig"][0.08], gv.truth))
                dx = float(L.val_of(res_c["xbd"][0.08]) - L.val_of(base_val["xbd"][0.08]))
                sdx = float(L.paired_sd(base_val["xbd"][0.08], res_c["xbd"][0.08], gv.truth))
                prim = 0.5 * (do + dx)
                rec = dict(op=op_name, vote=vmode, w_comm=wc, cov=cov_v, loo_auc=auc_v, d_orig08=do, sd_orig08=sdo, d_xbd08=dx, sd_xbd08=sdx, primary=prim)
                val_records.append(rec)
                print(
                    f"  {op_name:19s} {vmode:8s} w={wc:.2f} | LOO_AUC={auc_v:.4f} cov={cov_v:.3f} | "
                    f"orig08={do:+.4f}({sdo:.4f}) xbd08={dx:+.4f}({sdx:.4f}) -> mean={prim:+.4f}",
                    flush=True,
                )
                if prim > best_score + 1e-6:
                    best_score = prim
                    best_cfg = (op_name, vmode, wc)
                    best_stats = rec

    assert best_cfg is not None and best_stats is not None
    print(f"\n[VAL Winner] {best_cfg} -> primary_diff={best_score:+.4f} (LOO_AUC={best_stats['loo_auc']:.4f} vs base {auc_ex:.4f})", flush=True)

    # Check VAL gate before touching TEST!
    val_gate = best_stats["d_orig08"] > 0 and best_stats["d_xbd08"] > 0
    out_summary = dict(baseline_loo_auc_val=auc_ex, val_records=val_records, selected=best_stats, val_gate_passed=val_gate)

    if not val_gate:
        print("\n[STOP] VAL gate NOT passed (both orig08 and xbd08 must be > 0). Blind test NOT evaluated.", flush=True)
        (OUT_DIR / "f1_local_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
        return

    # Full VAL report + Single BLIND TEST Confirmation!
    op_win, vm_win, wc_win = best_cfg
    M_win, idf_win = ops[op_win]
    cm_v_win, _, _ = compute_comm_variant(p_gal_v, p_q_v, own_v, qq_v, nc_v, nq_v, M_win, idf_win, vote_mode=vm_win)
    res_v_full = gv.eval_S(gv.build_S(comm_term=cm_v_win, w_comm=wc_win), schemes=("orig", "xb", "xbd"))
    base_v_full = gv.eval_S(gv.S_grand, schemes=("orig", "xb", "xbd"))
    print("\n=== [VAL Full Breakdown of Selected Winner] ===", flush=True)
    val_full_cmp = compare_eval(gv, base_v_full, res_v_full, label=f"F1({op_win},{vm_win},w={wc_win})")

    print("\n=== [BLIND TEST Confirmation — Single Pre-Registered Run!] ===", flush=True)
    gt = GrandSplit("test", graph=gv.graph, mfa_head=gv.mfa_head)
    base_t_full = gt.eval_S(gt.S_grand, schemes=("orig", "xb", "xbd"))
    p_gal_t, p_q_t, own_t, qq_t, nc_t, nq_t = get_3head_probs("test", gt.mfa_head)
    _, _, auc_t_base = compute_comm_variant(p_gal_t, p_q_t, own_t, qq_t, nc_t, nq_t, *ops["b134_exact"], vote_mode="hard05")
    cm_t_win, cov_t_win, auc_t_win = compute_comm_variant(p_gal_t, p_q_t, own_t, qq_t, nc_t, nq_t, M_win, idf_win, vote_mode=vm_win)
    print(f"  [Test Gallery LOO AUC] b134_exact={auc_t_base:.4f} -> F1_winner={auc_t_win:.4f} ({auc_t_win-auc_t_base:+.4f}) | q_cov={cov_t_win:.3f}", flush=True)
    res_t_full = gt.eval_S(gt.build_S(comm_term=cm_t_win, w_comm=wc_win), schemes=("orig", "xb", "xbd"))
    test_full_cmp = compare_eval(gt, base_t_full, res_t_full, label=f"F1({op_win},{vm_win},w={wc_win})")

    d_tx = test_full_cmp["xbd"][0.08]["diff"]
    sd_tx = test_full_cmp["xbd"][0.08]["sd"]
    d_to = test_full_cmp["orig"][0.08]["diff"]
    d_t0 = test_full_cmp["orig"][0.0]["diff"]
    thr_t = max(0.0010, 2.0 * sd_tx)
    passed_test = (d_tx >= thr_t) and (d_to > 0.0) and (d_t0 >= -0.0003)
    print(
        f"\n[BLIND TEST VERDICT] xbd08={d_tx:+.4f} vs thr={thr_t:.4f} (2*sd={2*sd_tx:.4f}), "
        f"orig08={d_to:+.4f}, orig00={d_t0:+.4f} -> {'PASS (ADOPT)' if passed_test else 'NOT CONFIRMED'} "
        f"(elapsed={time.time()-t0:.1f}s)",
        flush=True,
    )
    out_summary.update(
        val_full=val_full_cmp,
        test_base_loo_auc=auc_t_base,
        test_win_loo_auc=auc_t_win,
        test_full=test_full_cmp,
        passed_blind_test=passed_test,
    )
    (OUT_DIR / "f1_local_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
