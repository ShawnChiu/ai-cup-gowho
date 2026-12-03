"""Test Gallery Within-Class Whitening (WCCN / Regularized LDA) on Plan A HumanSL residuals.

Strictly ZERO query leakage:
- Within-player covariance S_W is computed ONLY from the pool's gallery games (using known gallery player_ids).
- Between-player covariance S_B is computed ONLY from the pool's gallery games.
- Transform W = (S_W + lam * I)^{-1/2} (or regularized LDA) is applied to both gallery and query embeddings.
- Also tests adding whitened HumanSL residuals to B135 (S_base) under orig and xb_disjoint (p=0.0, 0.08, 0.1).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GOWHO_ROOT", "/home/shawn/Projects/ai_cup_gowho"))
_SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(_SCRIPTS / "grand_eval"))
sys.path.insert(0, str(ROOT / "runs/b153_sharedgames"))

from common152 import Split152, build_opponent_graph, format_breakdown, format_diff
from gowho.ensemble import RANK_POINTS
from gowho.matching import colour_prototypes, gallery_hubness, l2_normalize, score_colour_prototypes


def greedy_pts(sc: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    top5 = np.argsort(-sc, axis=1)[:, :5]
    pts = float(((top5 == truth[:, None]) * RANK_POINTS).sum(1).mean())
    t1 = float((top5[:, 0] == truth).mean())
    return pts, t1


def wccn_score(gal, q, sp, shrink=10.0, hub_w=0.5, reg=0.05, mode="wccn", lda_dim=192):
    """Gallery-only within-class whitening (WCCN) or regularized LDA. Zero query leakage."""
    g = gal.astype(np.float64).copy()
    qe = q.astype(np.float64).copy()
    mu = g.mean(axis=0, keepdims=True)
    g -= mu
    qe -= mu

    n_c = len(sp.cids)
    owner = sp.owner
    # Compute gallery per-player means strictly on gallery
    cnt = np.bincount(owner, minlength=n_c).astype(np.float64)[:, None]
    means = np.zeros((n_c, g.shape[1]), dtype=np.float64)
    np.add.at(means, owner, g)
    means /= np.maximum(cnt, 1.0)

    # Within-player scatter S_W (normalized by N)
    diff = g - means[owner]
    S_W = (diff.T @ diff) / max(len(g), 1)
    tr_scale = np.trace(S_W) / S_W.shape[0]
    S_W_reg = S_W + (reg * tr_scale) * np.eye(S_W.shape[0])

    eigvals, eigvecs = np.linalg.eigh(S_W_reg)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 1e-12))
    W_wccn = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T

    if mode == "wccn":
        gt = g @ W_wccn
        qt = qe @ W_wccn
    elif mode == "lda":
        # Project between-class scatter into WCCN space, take top eigenvectors
        m_w = means @ W_wccn
        S_B_w = (m_w.T @ m_w) / n_c
        eb, vb = np.linalg.eigh(S_B_w)
        k = min(lda_dim, len(eb))
        P = vb[:, -k:]  # top k discriminative directions
        gt = (g @ W_wccn) @ P
        qt = (qe @ W_wccn) @ P
    elif mode == "snr_wccn":
        # Weight each eigendirection in WCCN space by sqrt(max(eb - 1/10, 0)) = optimal Bayes SNR!
        m_w = means @ W_wccn
        S_B_w = (m_w.T @ m_w) / n_c
        eb, vb = np.linalg.eigh(S_B_w)
        # Expected noise floor in S_B_w for 10 games/player is ~1/10 = 0.1
        snr = np.maximum(eb - 0.08, 0.0)
        scale = np.sqrt(snr / (snr + 0.1 + 1e-12))
        P = vb * scale[None, :]
        gt = (g @ W_wccn) @ P
        qt = (qe @ W_wccn) @ P
    else:
        raise ValueError(mode)

    gt = l2_normalize(gt.astype(np.float32))
    qt = l2_normalize(qt.astype(np.float32))
    protos = colour_prototypes(gt, owner, sp.emb_b63["gal_black"], n_c, shrinkage=shrink)
    sc = score_colour_prototypes(qt, sp.emb_b63["q_black"], protos, sp.qq)
    if hub_w > 0:
        hub = gallery_hubness(gt, owner, sp.emb_b63["gal_black"], protos, k=30)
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

    # Build concatenated multi-view representation
    views = {
        "delta_surp": (d["gal_delta_surp"], d["q_delta_surp"]),
        "delta_mean": (d["gal_delta_mean"], d["q_delta_mean"]),
        "delta_ent": (d["gal_delta_ent"], d["q_delta_ent"]),
        "delta_std": (d["gal_delta_std"], d["q_delta_std"]),
        "delta_phases": (d["gal_delta_phases"], d["q_delta_phases"]),
        "chosen_mean": (d["gal_chosen_mean"], d["q_chosen_mean"]),
    }
    # Rich concat of delta_surp + delta_std + chosen_mean (1152-d)
    views["concat_surp_std_ch"] = (
        np.concatenate([d["gal_delta_surp"], d["gal_delta_std"], d["gal_chosen_mean"]], axis=1),
        np.concatenate([d["q_delta_surp"], d["q_delta_std"], d["q_chosen_mean"]], axis=1),
    )

    print(f"=== Gallery WCCN / SNR-WCCN / LDA on Plan A ({args.split}) ===")
    best_sc_by_view = {}
    for name, (gv, qv) in views.items():
        for mode in ("wccn", "snr_wccn", "lda"):
            for reg in (0.05, 0.2):
                sc = wccn_score(gv, qv, sp, reg=reg, mode=mode, lda_dim=192)
                pts, t1 = greedy_pts(sc, sp.truth)
                if mode == "snr_wccn" or pts > 0.16:
                    print(f"  {name:18s} {mode:9s} reg={reg:.2f}: greedy={pts:.4f}  top1={t1:.4f}")
                if name not in best_sc_by_view or pts > best_sc_by_view[name][0]:
                    best_sc_by_view[name] = (pts, f"{mode}_r{reg}", sc)

    def zmat(x):
        return (x - x.mean()) / max(x.std(), 1e-12)

    print("\nBest per view:")
    for k, (pts, tag, _) in sorted(best_sc_by_view.items(), key=lambda kv: -kv[1][0]):
        print(f"  {k:20s} ({tag:14s}): greedy={pts:.4f}")

    # Blend top diverse views (all gallery-only snr_wccn reg=0.2 — fixed clean recipe!)
    sc_clean = (
        zmat(wccn_score(*views["delta_surp"], sp, reg=0.2, mode="snr_wccn"))
        + zmat(wccn_score(*views["delta_phases"], sp, reg=0.2, mode="snr_wccn"))
        + zmat(wccn_score(*views["delta_std"], sp, reg=0.2, mode="snr_wccn"))
        + zmat(wccn_score(*views["chosen_mean"], sp, reg=0.2, mode="snr_wccn"))
    ) / 4.0
    pts_c, t1_c = greedy_pts(sc_clean, sp.truth)
    corr = float(np.corrcoef(sp.S_base.ravel(), sc_clean.ravel())[0, 1])
    print(f"\n[CLEAN 4-VIEW SNR-WCCN] greedy={pts_c:.4f}  top1={t1_c:.4f}  corr_with_B135={corr:.4f}")

    base_orig, _ = sp.evaluate_std(sp.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
    base_xb, _ = sp.evaluate_std(sp.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)
    sd = sp.S_base.std()

    for w in (0.04, 0.08, 0.12, 0.16, 0.20):
        S_mix = sp.S_base + w * sd * zmat(sc_clean)
        r_o, _ = sp.evaluate_std(S_mix, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
        r_x, _ = sp.evaluate_std(S_mix, scheme="xb", ps=(0.08, 0.1), use_lr=True)
        lo, _ = format_diff(sp, base_orig, r_o, (0.0, 0.08, 0.1), label=f"orig w={w:.2f} ")
        lx, _ = format_diff(sp, base_xb, r_x, (0.08, 0.1), label=f"xb   w={w:.2f} ")
        print("\n".join(lo))
        print("\n".join(lx))


if __name__ == "__main__":
    main()
