"""Evaluate Plan B 25k Full-Convergence (24,842 steps + full cosine decay) standalone, in B135, and in Grand Ensemble."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/shawn/Projects/ai_cup_gowho")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runs/b152_psda_xtrans"))
sys.path.insert(0, str(ROOT / "runs/b146_midlayer"))
sys.path.insert(0, str(ROOT / "runs/a1_humansl"))
sys.path.insert(0, str(ROOT / "runs/c1_mfaconformer"))

import common152 as C
import lib146 as L
from eval_plan_a_sup import get_humansl_scores
from eval_plan_c_and_grand import compute_rank_comm_3head, load_mfa_head, mix_ens_preserve_scale
from gowho.ensemble import RANK_POINTS, mix_rerank


def greedy_pts(sc: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    top5 = np.argsort(-sc, axis=1)[:, :5]
    pts = float(((top5 == truth[:, None]) * RANK_POINTS).sum(1).mean())
    t1 = float((top5[:, 0] == truth).mean())
    return pts, t1


def main():
    graph = C.build_opponent_graph()
    sp_val = C.Split152("val", graph=graph)
    sp_test = C.Split152("test", graph=graph)

    rr25_val = L.aligned(ROOT / "runs/b160_dualrerank_25k/dualrr_val.npz", sp_val.qids, sp_val.cids)
    rr25_test = L.aligned(ROOT / "runs/b160_dualrerank_25k/dualrr_test.npz", sp_test.qids, sp_test.cids)
    rr10k_val = L.aligned(ROOT / "runs/b160_dualrerank/dualrr_val.npz", sp_val.qids, sp_val.cids)
    rr10k_test = L.aligned(ROOT / "runs/b160_dualrerank/dualrr_test.npz", sp_test.qids, sp_test.cids)

    print("=== [1] Standalone Plan B 25k vs Plan B 9.8k vs old rr10 ===", flush=True)
    for name, sp, r25, r10k in [("val", sp_val, rr25_val, rr10k_val), ("test", sp_test, rr25_test, rr10k_test)]:
        p25, t25 = greedy_pts(np.where(np.isfinite(r25), r25, -1e9), sp.truth)
        p10k, t10k = greedy_pts(np.where(np.isfinite(r10k), r10k, -1e9), sp.truth)
        pold, told = greedy_pts(np.where(np.isfinite(sp.rr10), sp.rr10, -1e9), sp.truth)
        ok = np.isfinite(r25) & np.isfinite(sp.rr10)
        corr = float(np.corrcoef(r25[ok], sp.rr10[ok])[0, 1])
        cov = float(np.isfinite(r25[np.arange(len(sp.truth)), sp.truth]).mean())
        print(
            f"  [{name:4s}] PlanB_9.8k={p10k:.4f} (t1={t10k:.4f}) -> PlanB_25k={p25:.4f} (t1={t25:.4f}, +{p25-p10k:.4f}) | "
            f"old_rr10={pold:.4f} | corr_with_old={corr:.3f} | truth_cov={cov:.4f}",
            flush=True,
        )

    # [2] In B135 baseline (VAL selection -> BLIND TEST)
    bvo, _ = sp_val.evaluate_std(sp_val.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
    bvx, _ = sp_val.evaluate_std(sp_val.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)
    print("\n=== [2] Plan B 25k inside B135 (VAL weight selection) ===", flush=True)
    best_a, best_g = 0.0, -1.0
    for a in (0.03, 0.06, 0.10, 0.14):
        F = mix_rerank(sp_val.F135, rr25_val, a)
        S = F + 0.5 * F.std() * sp_val.rank + 0.2 * F.std() * sp_val.comm
        ro, _ = sp_val.evaluate_std(S, scheme="orig", ps=(0.08,), use_lr=True)
        rx, _ = sp_val.evaluate_std(S, scheme="xb", ps=(0.08,), use_lr=True)
        lo, do = C.format_diff(sp_val, bvo, ro, (0.08,), label=f"B25k a={a:.2f} orig ")
        lx, dx = C.format_diff(sp_val, bvx, rx, (0.08,), label=f"B25k a={a:.2f} xb   ")
        print(lo[0]); print(lx[0])
        g = 0.5 * (do[0.08][2] + dx[0.08][2])
        if g > best_g:
            best_g, best_a = g, a

    print(f"\n=== [3] Selected Plan B 25k (a={best_a:.2f}) on BLIND TEST in B135 ===", flush=True)
    bto, _ = sp_test.evaluate_std(sp_test.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
    btx, _ = sp_test.evaluate_std(sp_test.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)
    Ft = mix_rerank(sp_test.F135, rr25_test, best_a)
    St = Ft + 0.5 * Ft.std() * sp_test.rank + 0.2 * Ft.std() * sp_test.comm
    rto, _ = sp_test.evaluate_std(St, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
    rtx, _ = sp_test.evaluate_std(St, scheme="xb", ps=(0.08, 0.1), use_lr=True)
    print("\n".join(C.format_diff(sp_test, bto, rto, (0.0, 0.08, 0.1), label="[test B25k orig] ")[0]))
    print("\n".join(C.format_diff(sp_test, btx, rtx, (0.08, 0.1), label="[test B25k xb  ] ")[0]))

    # [4] Check Plan B 25k inside Grand Ensemble (B135 + Plan C + 3rd Head + Plan A) on VAL & BLIND TEST!
    out_dir = ROOT / "runs/c1_mfaconformer/out_v1/arcface"
    enr_dir = out_dir / "enrolled"
    mfa_head = load_mfa_head(out_dir / "arcface_final.pkl", 6807)

    print("\n=== [4] Plan B 25k inside Grand Ensemble (B135 + Plan C + 3rd Head + Plan A, std LR) ===", flush=True)
    for name, sp, r25 in [("val", sp_val, rr25_val), ("test", sp_test, rr25_test)]:
        mfa_enr = L.aligned(enr_dir / f"scores_{name}_enr.npz", sp.qids, sp.cids)
        r3, c3, _ = compute_rank_comm_3head(name, sp.qids, sp.cids, graph, mfa_head, out_dir / f"eval_mfa_{name}.npz")
        sc_a = get_humansl_scores(name, sp)["GlobalLDA+Gal4V"]
        ens_c = mix_ens_preserve_scale(sp.ens135, mfa_enr, 0.65)
        F0 = L.mix(ens_c, sp.rr10, L.A_RR)
        S0 = F0 + 0.5 * F0.std() * r3 + 0.2 * F0.std() * c3
        S0 = S0 + 0.14 * S0.std() * sc_a
        g0o, _ = sp.evaluate_std(S0, scheme="orig", ps=(0.0, 0.08), use_lr=True)
        g0x, _ = sp.evaluate_std(S0, scheme="xb", ps=(0.08,), use_lr=True)

        for ab in (0.04, 0.08, 0.12):
            Fb = mix_rerank(F0, r25, ab)
            Sb = Fb + 0.5 * Fb.std() * r3 + 0.2 * Fb.std() * c3
            Sb = Sb + 0.14 * Sb.std() * sc_a
            go, _ = sp.evaluate_std(Sb, scheme="orig", ps=(0.0, 0.08), use_lr=True)
            gx, _ = sp.evaluate_std(Sb, scheme="xb", ps=(0.08,), use_lr=True)
            print(C.format_diff(sp, g0o, go, (0.08,), label=f"[{name} Grand+B25k({ab:.2f}) orig] ")[0][0])
            print(C.format_diff(sp, g0x, gx, (0.08,), label=f"[{name} Grand+B25k({ab:.2f}) xb  ] ")[0][0])


if __name__ == "__main__":
    main()
