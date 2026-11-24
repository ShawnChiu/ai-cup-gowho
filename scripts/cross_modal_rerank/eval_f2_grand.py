"""Pre-Registered Leak-Free Evaluation for Issue #198 Sub-Track F2:
Cross-Modal Disentangled Dual-Stream Reranker (`CrossModalDualReranker`).

Strict protocol:
  1. Select single `(beta, a_b)` strictly on `v2 big val` on top of `Grand_v1_Full`.
  2. ONLY if `val` passes (`orig p=0.08 > 0` AND `xbd p=0.08 > 0`), run ONCE on blind `v2 big test`!
  3. Blind `test` adoption gate: `xbd p=0.08 >= max(+0.0012, 2.0 * sd)` AND `orig p=0.08 > 0` AND `orig p=0.00 >= -0.0005`.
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

ROOT = Path(os.environ.get("GOWHO_ROOT", "/home/shawn/Projects/ai_cup_gowho"))
for _p in (ROOT / "src", Path(__file__).resolve().parents[1] / "grand_eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lib146 as L
from grand_bench import GrandSplit, compare_eval

OUT_DIR = ROOT / "runs/f2_cm_rerank/out_v1"


def fuse_rerank_union(mats: list[np.ndarray], weights: list[float]) -> np.ndarray:
    normed = []
    for m in mats:
        fin = np.isfinite(m)
        row_mu = np.where(fin.any(1, keepdims=True), np.nanmean(m, axis=1, keepdims=True), 0.0)
        z = m - row_mu
        sd = float(np.nanstd(z))
        normed.append(z / max(sd, 1e-12))
    out = np.full_like(normed[0], np.nan, dtype=np.float64)
    any_fin = np.zeros_like(out, dtype=bool)
    num = np.zeros_like(out, dtype=np.float64)
    den = np.zeros_like(out, dtype=np.float64)
    for z, w in zip(normed, weights):
        f = np.isfinite(z)
        any_fin |= f
        num += np.where(f, w * z, 0.0)
        den += np.where(f, w, 0.0)
    out[any_fin] = num[any_fin] / np.maximum(den[any_fin], 1e-12)
    return out


def build_rr_cand(rr_base: np.ndarray, rr_cm: np.ndarray, beta: float) -> np.ndarray:
    if beta >= 1.0 - 1e-9:
        return rr_cm
    return fuse_rerank_union([rr_base, rr_cm], [1.0 - beta, beta])


def main():
    t0 = time.time()
    print("=== Issue #198 Sub-Track F2 Pre-Registered Evaluation on Grand_v1_Full ===", flush=True)
    gv = GrandSplit("val")
    base_val = gv.eval_S(gv.S_grand, schemes=("orig", "xb", "xbd"))
    rr_cm_v = L.aligned(OUT_DIR / "dualrr_cm_val.npz", gv.qids, gv.cids)

    best_cfg = None
    best_prim = -1e9
    best_rec = None
    val_grid = []

    print("\n--- [VAL Selection] Sweeping (beta, a_b) on Grand_v1_Full ---", flush=True)
    for beta in (0.35, 0.50, 0.65, 1.00):
        rr_mix_v = build_rr_cand(gv.rr_b25k, rr_cm_v, beta)
        for ab in (0.04, 0.055, 0.07):
            S_c = gv.build_S(rr_b_score=rr_mix_v, a_b=ab)
            res_c = gv.eval_S(S_c, schemes=("orig", "xbd"), orig_ps=(0.08,), xb_ps=(0.08,))
            do = float(L.val_of(res_c["orig"][0.08]) - L.val_of(base_val["orig"][0.08]))
            sdo = float(L.paired_sd(base_val["orig"][0.08], res_c["orig"][0.08], gv.truth))
            dx = float(L.val_of(res_c["xbd"][0.08]) - L.val_of(base_val["xbd"][0.08]))
            sdx = float(L.paired_sd(base_val["xbd"][0.08], res_c["xbd"][0.08], gv.truth))
            prim = 0.5 * (do + dx)
            rec = dict(beta=beta, a_b=ab, d_orig08=do, sd_orig08=sdo, d_xbd08=dx, sd_xbd08=sdx, primary=prim)
            val_grid.append(rec)
            print(f"  beta={beta:.2f} a_b={ab:.3f} | orig08={do:+.4f}({sdo:.4f}) xbd08={dx:+.4f}({sdx:.4f}) -> mean={prim:+.4f}", flush=True)
            if prim > best_prim + 1e-6:
                best_prim = prim
                best_cfg = (beta, ab)
                best_rec = rec

    assert best_cfg is not None and best_rec is not None
    print(f"\n[VAL Winner] beta={best_cfg[0]:.2f}, a_b={best_cfg[1]:.3f} -> mean_diff={best_prim:+.4f}", flush=True)
    val_gate = best_rec["d_orig08"] > 0.0 and best_rec["d_xbd08"] > 0.0
    summary = dict(val_grid=val_grid, selected=best_rec, val_gate_passed=val_gate)

    if not val_gate:
        print("\n[STOP] VAL gate NOT passed (both orig08 and xbd08 must be > 0). Blind test NOT evaluated.", flush=True)
        (ROOT / "runs/f2_cm_rerank/f2_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    beta_w, ab_w = best_cfg
    res_v_full = gv.eval_S(gv.build_S(rr_b_score=build_rr_cand(gv.rr_b25k, rr_cm_v, beta_w), a_b=ab_w), schemes=("orig", "xb", "xbd"))
    print("\n=== [VAL Full Breakdown of Selected Winner] ===", flush=True)
    val_full = compare_eval(gv, base_val, res_v_full, label=f"F2(beta={beta_w},a_b={ab_w})")

    print("\n=== [BLIND TEST Confirmation — Single Pre-Registered Run!] ===", flush=True)
    gt = GrandSplit("test", graph=gv.graph, mfa_head=gv.mfa_head)
    base_test = gt.eval_S(gt.S_grand, schemes=("orig", "xb", "xbd"))
    rr_cm_t = L.aligned(OUT_DIR / "dualrr_cm_test.npz", gt.qids, gt.cids)
    res_t_full = gt.eval_S(gt.build_S(rr_b_score=build_rr_cand(gt.rr_b25k, rr_cm_t, beta_w), a_b=ab_w), schemes=("orig", "xb", "xbd"))
    test_full = compare_eval(gt, base_test, res_t_full, label=f"F2(beta={beta_w},a_b={ab_w})")

    d_tx = test_full["xbd"][0.08]["diff"]
    sd_tx = test_full["xbd"][0.08]["sd"]
    d_to = test_full["orig"][0.08]["diff"]
    d_t0 = test_full["orig"][0.0]["diff"]
    thr = max(0.0012, 2.0 * sd_tx)
    passed = (d_tx >= thr) and (d_to > 0.0) and (d_t0 >= -0.0005)
    print(
        f"\n[BLIND TEST VERDICT] xbd08={d_tx:+.4f} vs thr={thr:.4f} (2*sd={2*sd_tx:.4f}), "
        f"orig08={d_to:+.4f}, orig00={d_t0:+.4f} -> {'PASS (ADOPT)' if passed else 'NOT CONFIRMED'} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    summary.update(val_full=val_full, test_full=test_full, passed_blind_test=passed)
    (ROOT / "runs/f2_cm_rerank/f2_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
