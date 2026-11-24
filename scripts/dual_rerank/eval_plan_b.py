"""Evaluate Plan B (Flash-SDPA Disentangled Dual-Stream Bidirectional Reranker, Top-30 Union) in B135.

Tests TWO clean integration points on v2 big val (select) and BLIND v2 big test (confirm):
  Mode 1 (pre-rankprior): Mix dualrr into F135 alongside rr10 BEFORE adding rank_prior + community.
  Mode 2 (post-rankprior, fixes Top-20 blind spot!): Mix dualrr directly onto S_base AFTER
         rank_prior + community, because dualrr scored the UNION of S_base@30 and ens135@30!
  Mode 3 (Plan B + Plan A combined): Verify Plan B and Plan A (KataGo HumanSL) stack additively!
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/shawn/Projects/ai_cup_gowho")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runs/b152_psda_xtrans"))
sys.path.insert(0, str(ROOT / "runs/a1_humansl"))

from common152 import Split152, build_opponent_graph, format_breakdown, format_diff
import lib146 as L
from gowho.ensemble import RANK_POINTS, mix_rerank
from eval_plan_a_sup import get_humansl_scores


def greedy_pts(sc: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    top5 = np.argsort(-sc, axis=1)[:, :5]
    pts = float(((top5 == truth[:, None]) * RANK_POINTS).sum(1).mean())
    t1 = float((top5[:, 0] == truth).mean())
    return pts, t1


def main():
    graph = build_opponent_graph()
    sp_val = Split152("val", graph=graph)
    sp_test = Split152("test", graph=graph)

    rr_val = L.aligned(ROOT / "runs/b160_dualrerank/dualrr_val.npz", sp_val.qids, sp_val.cids)
    rr_test = L.aligned(ROOT / "runs/b160_dualrerank/dualrr_test.npz", sp_test.qids, sp_test.cids)

    print("=== Standalone DualStreamReranker Sanity Check (on scored union candidates) ===")
    for name, sp, rr in [("val", sp_val, rr_val), ("test", sp_test, rr_test)]:
        # Compare rr alone (NaN -> -1e9) vs old rr10 alone vs ens135 alone
        rr_f = np.where(np.isfinite(rr), rr, -1e9)
        rr10_f = np.where(np.isfinite(sp.rr10), sp.rr10, -1e9)
        p_new, t_new = greedy_pts(rr_f, sp.truth)
        p_old, t_old = greedy_pts(rr10_f, sp.truth)
        p_ens, t_ens = greedy_pts(sp.ens135, sp.truth)
        p_sb, t_sb = greedy_pts(sp.S_base, sp.truth)
        cov_new = float(np.isfinite(rr[np.arange(len(sp.truth)), sp.truth]).mean())
        cov_old = float(np.isfinite(sp.rr10[np.arange(len(sp.truth)), sp.truth]).mean())
        # Correlation on overlapping finite pairs
        ok = np.isfinite(rr) & np.isfinite(sp.rr10)
        corr = float(np.corrcoef(rr[ok], sp.rr10[ok])[0, 1])
        print(
            f"  [{name}] truth_cov: old_rr10={cov_old:.4f} -> dualrr={cov_new:.4f} | "
            f"greedy: ens135={p_ens:.4f}, old_rr10={p_old:.4f}, dualrr={p_new:.4f} (top1={t_new:.4f}), S_base={p_sb:.4f} | "
            f"corr(dualrr, old_rr10)={corr:.3f}"
        )

    base_val_o, _ = sp_val.evaluate_std(sp_val.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
    base_val_x, _ = sp_val.evaluate_std(sp_val.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)

    print("\n=== VAL Selection: Mode 1 (mix into F135 before rank/comm) vs Mode 2 (mix onto S_base after rank/comm) ===")
    best_cfg = None
    best_gain = -1.0
    for mode in ("post_sbase", "pre_f135"):
        for a in (0.05, 0.10, 0.15, 0.20, 0.25):
            if mode == "post_sbase":
                S = mix_rerank(sp_val.S_base, rr_val, a)
            else:
                F = mix_rerank(sp_val.F135, rr_val, a)
                sd = F.std()
                S = F + 0.5 * sd * sp_val.rank + 0.2 * sd * sp_val.comm
            ro, _ = sp_val.evaluate_std(S, scheme="orig", ps=(0.08,), use_lr=True)
            rx, _ = sp_val.evaluate_std(S, scheme="xb", ps=(0.08,), use_lr=True)
            lo, do = format_diff(sp_val, base_val_o, ro, (0.08,), label=f"{mode:10s} a={a:.2f} orig ")
            lx, dx = format_diff(sp_val, base_val_x, rx, (0.08,), label=f"{mode:10s} a={a:.2f} xb   ")
            print(lo[0])
            print(lx[0])
            g = 0.5 * (do[0.08][2] + dx[0.08][2])
            if g > best_gain:
                best_gain = g
                best_cfg = (mode, a)

    win_mode, win_a = best_cfg
    print(f"\n=== SELECTED PLAN B ON VAL: {win_mode} a={win_a:.2f} (avg val p=0.08 gain {best_gain:+.4f}) ===")

    # Full VAL & BLIND TEST evaluation of Plan B alone AND Plan B + Plan A combined!
    val_a = get_humansl_scores("val", sp_val)["GlobalLDA+Gal4V"]
    test_a = get_humansl_scores("test", sp_test)["GlobalLDA+Gal4V"]

    for name, sp, rr, sc_a in [("val", sp_val, rr_val, val_a), ("test", sp_test, rr_test, test_a)]:
        bo, _ = sp.evaluate_std(sp.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
        bx, _ = sp.evaluate_std(sp.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)

        if win_mode == "post_sbase":
            S_b = mix_rerank(sp.S_base, rr, win_a)
        else:
            F = mix_rerank(sp.F135, rr, win_a)
            sd = F.std()
            S_b = F + 0.5 * sd * sp.rank + 0.2 * sd * sp.comm

        print(f"\n--- [{name}] Plan B alone ({win_mode} a={win_a:.2f}) ---")
        ro, _ = sp.evaluate_std(S_b, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
        rx, _ = sp.evaluate_std(S_b, scheme="xb", ps=(0.08, 0.1), use_lr=True)
        lo, _ = format_diff(sp, bo, ro, (0.0, 0.08, 0.1), label=f"[{name} B orig] ")
        lx, _ = format_diff(sp, bx, rx, (0.08, 0.1), label=f"[{name} B xb  ] ")
        print("\n".join(lo))
        print("\n".join(lx))
        print(format_breakdown(sp, bx, rx, p=0.08))

        # Plan B + Plan A (w=0.14) combined!
        S_ab = S_b + 0.14 * S_b.std() * sc_a
        print(f"\n--- [{name}] Plan A + Plan B combined ---")
        ro2, _ = sp.evaluate_std(S_ab, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
        rx2, _ = sp.evaluate_std(S_ab, scheme="xb", ps=(0.08, 0.1), use_lr=True)
        lo2, _ = format_diff(sp, bo, ro2, (0.0, 0.08, 0.1), label=f"[{name} A+B orig] ")
        lx2, _ = format_diff(sp, bx, rx2, (0.08, 0.1), label=f"[{name} A+B xb  ] ")
        print("\n".join(lo2))
        print("\n".join(lx2))
        print(format_breakdown(sp, bx, rx2, p=0.08))


if __name__ == "__main__":
    main()
