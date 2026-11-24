"""Evaluate Plan A Phase 2 (Global 6807-player Supervised SNR-WCCN/LDA + Gallery SNR-WCCN) in B135.

Selects best combination and weight on v2 big val ONLY, then confirms blind on v2 big test
(both orig and xb_disjoint, p=0.0, 0.08, 0.10, with paired bootstrap SD).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GOWHO_ROOT", "/home/shawn/Projects/ai_cup_gowho"))
_SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(_SCRIPTS / "grand_eval"))
sys.path.insert(0, str(_SCRIPTS / "humansl"))

from common152 import Split152, build_opponent_graph, format_breakdown, format_diff
from eval_plan_a_wccn import greedy_pts, wccn_score


def zmat(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / max(float(x.std()), 1e-12)


def get_humansl_scores(split: str, sp: Split152) -> dict[str, np.ndarray]:
    sup = dict(np.load(ROOT / f"runs/a1_humansl/scores_humansl_sup_tr_{split}.npz"))
    emb = dict(np.load(ROOT / f"runs/a1_humansl/humansl_emb_{split}.npz"))
    assert np.array_equal(sup["question_ids"].astype(str), sp.qids)
    assert np.array_equal(sup["candidate_ids"].astype(str), sp.cids)

    sc_glda = zmat(sup["scores_lda"].astype(np.float64))
    sc_enr = zmat(sup["scores_enr"].astype(np.float64))
    sc_gal4 = zmat(
        (
            zmat(wccn_score(emb["gal_delta_surp"], emb["q_delta_surp"], sp, reg=0.2, mode="snr_wccn"))
            + zmat(wccn_score(emb["gal_delta_phases"], emb["q_delta_phases"], sp, reg=0.2, mode="snr_wccn"))
            + zmat(wccn_score(emb["gal_delta_std"], emb["q_delta_std"], sp, reg=0.2, mode="snr_wccn"))
            + zmat(wccn_score(emb["gal_chosen_mean"], emb["q_chosen_mean"], sp, reg=0.2, mode="snr_wccn"))
        )
        / 4.0
    )
    # Clean blends
    sc_glda_gal = zmat(0.6 * sc_glda + 0.4 * sc_gal4)
    sc_all3 = zmat(0.55 * sc_glda + 0.35 * sc_gal4 + 0.10 * sc_enr)
    return {
        "Global-LDA": sc_glda,
        "Gallery-4V": sc_gal4,
        "ArcFace-Enr": sc_enr,
        "GlobalLDA+Gal4V": sc_glda_gal,
        "GlobalLDA+Gal4V+Enr": sc_all3,
    }


def main():
    graph = build_opponent_graph()
    sp_val = Split152("val", graph=graph)
    sp_test = Split152("test", graph=graph)

    val_scs = get_humansl_scores("val", sp_val)
    test_scs = get_humansl_scores("test", sp_test)

    print("=== Standalone Plan A Phase 2 (val vs test) ===")
    for k in val_scs:
        vp, vt = greedy_pts(val_scs[k], sp_val.truth)
        tp, tt = greedy_pts(test_scs[k], sp_test.truth)
        vr = float(np.corrcoef(sp_val.S_base.ravel(), val_scs[k].ravel())[0, 1])
        tr = float(np.corrcoef(sp_test.S_base.ravel(), test_scs[k].ravel())[0, 1])
        print(f"  {k:20s}: val={vp:.4f} (top1={vt:.4f}, r={vr:.3f}) | test={tp:.4f} (top1={tt:.4f}, r={tr:.3f})")

    # Select best variant + weight strictly on VAL
    base_val_o, _ = sp_val.evaluate_std(sp_val.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
    base_val_x, _ = sp_val.evaluate_std(sp_val.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)
    sd_val = sp_val.S_base.std()

    best_choice = None
    best_val_score = -1.0
    print("\n=== VAL Selection in Full B135 (orig & xb, p=0.08) ===")
    for k in ("Global-LDA", "GlobalLDA+Gal4V", "GlobalLDA+Gal4V+Enr"):
        for w in (0.08, 0.12, 0.16, 0.20):
            S_mix = sp_val.S_base + w * sd_val * val_scs[k]
            ro, _ = sp_val.evaluate_std(S_mix, scheme="orig", ps=(0.08,), use_lr=True)
            rx, _ = sp_val.evaluate_std(S_mix, scheme="xb", ps=(0.08,), use_lr=True)
            lo, do = format_diff(sp_val, base_val_o, ro, (0.08,), label=f"{k:20s} w={w:.2f} orig ")
            lx, dx = format_diff(sp_val, base_val_x, rx, (0.08,), label=f"{k:20s} w={w:.2f} xb   ")
            print(lo[0])
            print(lx[0])
            avg_gain = 0.5 * (do[0.08][2] + dx[0.08][2])
            if avg_gain > best_val_score:
                best_val_score = avg_gain
                best_choice = (k, w)

    # Full VAL & BLIND TEST confirmation on selected winner
    win_k, win_w = best_choice
    print(f"\n=== SELECTED ON VAL: {win_k} w={win_w:.2f} (avg val p=0.08 gain {best_val_score:+.4f}) ===")
    for name, sp, scs in [("val", sp_val, val_scs), ("test", sp_test, test_scs)]:
        bo, _ = sp.evaluate_std(sp.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
        bx, _ = sp.evaluate_std(sp.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)
        S_mix = sp.S_base + win_w * sp.S_base.std() * scs[win_k]
        ro, _ = sp.evaluate_std(S_mix, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
        rx, _ = sp.evaluate_std(S_mix, scheme="xb", ps=(0.08, 0.1), use_lr=True)
        lo, _ = format_diff(sp, bo, ro, (0.0, 0.08, 0.1), label=f"[{name} orig] ")
        lx, _ = format_diff(sp, bx, rx, (0.08, 0.1), label=f"[{name} xb  ] ")
        print("\n".join(lo))
        print("\n".join(lx))
        print(format_breakdown(sp, bx, rx, p=0.08))


if __name__ == "__main__":
    main()
