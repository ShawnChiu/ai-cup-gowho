"""Fit closed-form ALL-8007-Player Global SNR-WCCN/LDA for Plan A (KataGo HumanSL) on pub2 & priv2.

Uses ALREADY-EXTRACTED local features (zero extra GPU needed!):
  - train split: 6,807 players (77,873 games) from train_humansl_tr_g12_s24.npz
  - val gallery:   600 players ( 6,000 games) from humansl_emb_val.npz
  - test gallery:  600 players ( 6,000 games) from humansl_emb_test.npz
Total: ALL 8,007 training+val+test players (89,873 games, zero leakage into pub2/priv2!).

Saves scores_humansl_all8007_{pub2,priv2}.npz containing:
  - scores_glda: Global 8007-player SNR-WCCN/LDA scores
  - scores_gal4: Pool Gallery 4-view SNR-WCCN scores
  - scores:      0.6 * z(scores_glda) + 0.4 * z(scores_gal4)  (exact val-selected recipe!)
  - gal_lda, q_lda: 8007-class LDA per-game embeddings (for Top-5 Local LR!)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/shawn/Projects/ai_cup_gowho")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runs/a1_humansl"))

from gowho.matching import colour_prototypes, gallery_hubness, l2_normalize, score_colour_prototypes
from train_humansl_head import proto_eval, stack_views


def zmat(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / max(float(x.std()), 1e-12)


def gallery_snr_wccn(gal, q, owner, gal_black, qq, q_black, n_cands, reg=0.2):
    g = gal.astype(np.float64).copy()
    qe = q.astype(np.float64).copy()
    mu = g.mean(axis=0, keepdims=True)
    g -= mu
    qe -= mu
    cnt = np.bincount(owner, minlength=n_cands).astype(np.float64)[:, None]
    means = np.zeros((n_cands, g.shape[1]), dtype=np.float64)
    np.add.at(means, owner, g)
    means /= np.maximum(cnt, 1.0)
    diff = g - means[owner]
    S_W = (diff.T @ diff) / max(len(g), 1)
    S_W += reg * (np.trace(S_W) / S_W.shape[0]) * np.eye(S_W.shape[0])
    ew, vw = np.linalg.eigh(S_W)
    W = (vw * (1.0 / np.sqrt(np.maximum(ew, 1e-12)))[None, :]) @ vw.T
    m_w = means @ W
    S_B = (m_w.T @ m_w) / n_cands
    eb, vb = np.linalg.eigh(S_B)
    snr = np.maximum(eb - 0.08, 0.0)
    P = vb * np.sqrt(snr / (snr + 0.1 + 1e-12))[None, :]
    gt = l2_normalize(((g @ W) @ P).astype(np.float32))
    qt = l2_normalize(((qe @ W) @ P).astype(np.float32))
    protos = colour_prototypes(gt, owner, gal_black, n_cands, shrinkage=10.0)
    sc = score_colour_prototypes(qt, q_black, protos, qq)
    hub = gallery_hubness(gt, owner, gal_black, protos, k=30)
    return sc - 0.5 * hub


def main():
    t0 = time.time()
    emb_dir = ROOT / "runs/a1_humansl"
    tr = dict(np.load(emb_dir / "train_humansl_tr_g12_s24.npz"))
    ev_v = dict(np.load(emb_dir / "humansl_emb_val.npz"))
    ev_t = dict(np.load(emb_dir / "humansl_emb_test.npz"))

    X_tr = stack_views(tr)
    y_tr = tr["y"].astype(np.int64)
    n_tr = int(tr["n_classes"])  # 6807

    X_v = stack_views(ev_v, "gal_")
    y_v = n_tr + ev_v["gal_owner"].astype(np.int64)
    n_v = len(ev_v["cids"])  # 600

    X_t = stack_views(ev_t, "gal_")
    y_t = n_tr + n_v + ev_t["gal_owner"].astype(np.int64)
    n_t = len(ev_t["cids"])  # 600

    X_all = np.concatenate([X_tr, X_v, X_t], axis=0)
    y_all = np.concatenate([y_tr, y_v, y_t], axis=0)
    n_all = n_tr + n_v + n_t
    assert n_all == 8007, n_all
    print(f"Fitting ALL-{n_all}-player Global SNR-WCCN/LDA on {len(X_all)} games ({X_all.shape[1]}-d)...", flush=True)

    mu = X_all.mean(axis=0, keepdims=True)
    sd = np.maximum(X_all.std(axis=0, keepdims=True), 1e-4)
    Xn = ((X_all - mu) / sd).astype(np.float64)

    cnt = np.bincount(y_all, minlength=n_all).astype(np.float64)[:, None]
    means = np.zeros((n_all, Xn.shape[1]), dtype=np.float64)
    np.add.at(means, y_all, Xn)
    means /= np.maximum(cnt, 1.0)
    diff = Xn - means[y_all]
    S_W = (diff.T @ diff) / len(Xn)
    S_W += 0.15 * (np.trace(S_W) / S_W.shape[0]) * np.eye(S_W.shape[0])
    ew, vw = np.linalg.eigh(S_W)
    W_wccn = (vw * (1.0 / np.sqrt(np.maximum(ew, 1e-12)))[None, :]) @ vw.T
    m_w = means @ W_wccn
    S_B = (m_w.T @ m_w) / n_all
    eb, vb = np.linalg.eigh(S_B)
    snr = np.maximum(eb - 0.08, 0.0)
    P_lda = (W_wccn @ (vb * np.sqrt(snr / (snr + 0.1 + 1e-12))[None, :])).astype(np.float32)
    print(f"Fitted P_lda {P_lda.shape} in {time.time()-t0:.1f}s", flush=True)

    for pool in ("pub2", "priv2"):
        d = dict(np.load(emb_dir / f"humansl_emb_{pool}.npz"))
        qids, cids = d["qids"].astype(str), d["cids"].astype(str)
        owner, gal_b = d["gal_owner"], d["gal_black"]
        qq, q_b = d["q_question"], d["q_black"]
        nc = len(cids)

        Xg = ((stack_views(d, "gal_") - mu) / sd).astype(np.float32)
        Xq = ((stack_views(d, "q_") - mu) / sd).astype(np.float32)
        g_lda, q_lda = Xg @ P_lda, Xq @ P_lda
        sc_glda = proto_eval(g_lda, q_lda, owner, gal_b, qq, q_b, nc)

        sc_gal4 = (
            zmat(gallery_snr_wccn(d["gal_delta_surp"], d["q_delta_surp"], owner, gal_b, qq, q_b, nc, reg=0.2))
            + zmat(gallery_snr_wccn(d["gal_delta_phases"], d["q_delta_phases"], owner, gal_b, qq, q_b, nc, reg=0.2))
            + zmat(gallery_snr_wccn(d["gal_delta_std"], d["q_delta_std"], owner, gal_b, qq, q_b, nc, reg=0.2))
            + zmat(gallery_snr_wccn(d["gal_chosen_mean"], d["q_chosen_mean"], owner, gal_b, qq, q_b, nc, reg=0.2))
        ) / 4.0

        sc_combo = zmat(0.6 * zmat(sc_glda) + 0.4 * zmat(sc_gal4))
        out_p = emb_dir / f"scores_humansl_all8007_{pool}.npz"
        np.savez(
            out_p,
            scores=sc_combo.astype(np.float32),
            scores_glda=sc_glda.astype(np.float32),
            scores_gal4=sc_gal4.astype(np.float32),
            question_ids=qids,
            candidate_ids=cids,
            gal_lda=g_lda.astype(np.float32),
            q_lda=q_lda.astype(np.float32),
        )
        print(f"Saved {out_p} (shape={sc_combo.shape})", flush=True)


if __name__ == "__main__":
    main()
