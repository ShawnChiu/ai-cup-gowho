"""Evaluate Plan A (KataGo HumanSL Counterfactual Choice Residual) inside full B135 Split152.

Tests:
1. Zero-shot standalone greedy pts & top1 across all extracted HumanSL variants
   (delta_mean, delta_surp, delta_ent, delta_std, delta_top1, delta_phases, chosen_mean, scalars).
2. Unsupervised whitening / PCA / ZCA on gallery+query residuals (zero label leakage).
3. Fusion with full B135 (S_base = F135 + 0.5*sd*rank + 0.2*sd*comm) on v2 big val
   under BOTH orig and xb_disjoint (p=0.0, 0.08, 0.1) with paired bootstrap SD.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/shawn/Projects/ai_cup_gowho")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runs/b152_psda_xtrans"))
sys.path.insert(0, str(ROOT / "runs/b153_sharedgames"))

from common152 import Split152, build_opponent_graph, format_breakdown, format_diff
import lib146 as L
from gowho.ensemble import RANK_POINTS
from gowho.matching import colour_prototypes, gallery_hubness, l2_normalize, score_colour_prototypes


def greedy_pts(sc: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    top5 = np.argsort(-sc, axis=1)[:, :5]
    pts = float(((top5 == truth[:, None]) * RANK_POINTS).sum(1).mean())
    t1 = float((top5[:, 0] == truth).mean())
    return pts, t1


def proto_score(gal, q, sp, shrink=10.0, hub_w=0.5, center=True, whiten_reg=None):
    g = gal.astype(np.float64).copy()
    qe = q.astype(np.float64).copy()
    if center:
        mu = g.mean(axis=0, keepdims=True)
        g -= mu
        qe -= mu
    if whiten_reg is not None:
        # Unsupervised ZCA whitening using gallery covariance only (zero label leakage)
        cov = (g.T @ g) / max(len(g), 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + whiten_reg)
        W = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
        g = g @ W
        qe = qe @ W
    g = l2_normalize(g.astype(np.float32))
    qe = l2_normalize(qe.astype(np.float32))
    protos = colour_prototypes(g, sp.owner, sp.emb_b63["gal_black"], len(sp.cids), shrinkage=shrink)
    sc = score_colour_prototypes(qe, sp.emb_b63["q_black"], protos, sp.qq)
    if hub_w > 0:
        hub = gallery_hubness(g, sp.owner, sp.emb_b63["gal_black"], protos, k=30)
        sc = sc - hub_w * hub
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", type=Path, default=ROOT / "runs/a1_humansl")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    args = ap.parse_args()

    graph = build_opponent_graph()
    sp = Split152(args.split, graph=graph)
    d = dict(np.load(args.emb_dir / f"humansl_emb_{args.split}.npz"))
    assert np.array_equal(d["qids"].astype(str), sp.qids)
    assert np.array_equal(d["cids"].astype(str), sp.cids)

    print(f"=== Plan A KataGo HumanSL Evaluation on {args.split} ===")
    variants = ["delta_mean", "delta_surp", "delta_ent", "delta_std", "delta_top1", "delta_phases", "chosen_mean", "scalars"]
    scores_map = {}
    for k in variants:
        sc = proto_score(d[f"gal_{k}"], d[f"q_{k}"], sp, center=True, whiten_reg=None)
        pts, t1 = greedy_pts(sc, sp.truth)
        scores_map[k] = sc
        print(f"  [raw ] {k:16s}: greedy_pts={pts:.4f}  top1={t1:.4f}")
        if d[f"gal_{k}"].shape[1] <= 1200:
            for reg in (1e-1, 1e-2, 1e-3):
                sc_w = proto_score(d[f"gal_{k}"], d[f"q_{k}"], sp, center=True, whiten_reg=reg)
                pts_w, t1_w = greedy_pts(sc_w, sp.truth)
                key_w = f"{k}_zca_{reg:g}"
                scores_map[key_w] = sc_w
                if reg == 1e-2 or pts_w > pts:
                    print(f"  [ZCA {reg:5g}] {k:12s}: greedy_pts={pts_w:.4f}  top1={t1_w:.4f}")

    # Combined multi-view HumanSL score (z-scored sum of top views)
    def zmat(x):
        return (x - x.mean()) / max(x.std(), 1e-12)

    best_k = max(scores_map, key=lambda k: greedy_pts(scores_map[k], sp.truth)[0])
    print(f"\nBest single view: {best_k} -> greedy_pts={greedy_pts(scores_map[best_k], sp.truth)[0]:.4f}, top1={greedy_pts(scores_map[best_k], sp.truth)[1]:.4f}")

    # Build top-5 view combo (dedup by base feature family)
    ranked = sorted(scores_map.keys(), key=lambda k: -greedy_pts(scores_map[k], sp.truth)[0])
    combo_keys = ranked[:4]
    sc_combo = sum(zmat(scores_map[k]) for k in combo_keys) / len(combo_keys)
    c_pts, c_t1 = greedy_pts(sc_combo, sp.truth)
    print(f"  [COMBO top4] {combo_keys}: greedy_pts={c_pts:.4f}  top1={c_t1:.4f}")
    scores_map["combo"] = sc_combo

    # Pick best HumanSL matrix and test fusion into full B135 (S_base)
    pick_k = "combo" if c_pts >= greedy_pts(scores_map[best_k], sp.truth)[0] else best_k
    sc_best = zmat(scores_map[pick_k])
    # Also check correlation with B135 S_base!
    corr = float(np.corrcoef(sp.S_base.ravel(), sc_best.ravel())[0, 1])
    print(f"\nCorrelation between HumanSL ({pick_k}) and B135 S_base: r={corr:.4f}")
    print(f"Testing fusion of best HumanSL ({pick_k}) into full B135 S_base (orig & xb, p=0.08):")
    base_orig, _ = sp.evaluate_std(sp.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
    base_xb, _ = sp.evaluate_std(sp.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)
    sd = sp.S_base.std()

    for w in (0.01, 0.02, 0.04, 0.06, 0.10, 0.15):
        S_mix = sp.S_base + w * sd * sc_best
        r_o, _ = sp.evaluate_std(S_mix, scheme="orig", ps=(0.08,), use_lr=True)
        r_x, _ = sp.evaluate_std(S_mix, scheme="xb", ps=(0.08,), use_lr=True)
        lo, _ = format_diff(sp, base_orig, r_o, (0.08,), label=f"orig w={w:.2f} ")
        lx, _ = format_diff(sp, base_xb, r_x, (0.08,), label=f"xb   w={w:.2f} ")
        print(lo[0])
        print(lx[0])


if __name__ == "__main__":
    main()
