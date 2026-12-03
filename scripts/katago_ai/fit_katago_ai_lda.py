"""Fit Global SNR-WCCN/LDA for Plan A2 (Superhuman KataGo kata1-b18c384nbt).

Supports both:
  1. Leak-free 6,807-player mode (train split only -> val & test blind confirmation)
  2. ALL-8,007-player mode (train + val + test -> pub2 & priv2 official pools)

Saves scores_katago_ai_sup_{mode}_{pool}.npz with:
  - scores:      0.6 * z(scores_glda) + 0.4 * z(scores_gal4)
  - scores_glda: Global SNR-WCCN/LDA scores
  - scores_gal4: Pool Gallery 4-view SNR-WCCN scores
  - gal_lda, q_lda: Global LDA per-game embeddings (for Top-5 Local LR!)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

for _cand in [Path.cwd() / "src", Path(__file__).resolve().parents[2] / "src"]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from gowho.ensemble import RANK_POINTS
from gowho.matching import colour_prototypes, gallery_hubness, l2_normalize, score_colour_prototypes


def zmat(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / max(float(x.std()), 1e-12)


def stack_views(d: dict, prefix: str = "") -> np.ndarray:
    parts = [
        d[f"{prefix}delta_surp"].astype(np.float32),
        d[f"{prefix}delta_mean"].astype(np.float32),
        d[f"{prefix}delta_ent"].astype(np.float32),
        d[f"{prefix}delta_std"].astype(np.float32),
        d[f"{prefix}chosen_mean"].astype(np.float32),
        d[f"{prefix}scalars"].astype(np.float32),
    ]
    return np.concatenate(parts, axis=1)


def proto_eval(gal, q, owner, gal_black, qq, q_black, n_cands):
    g = l2_normalize(gal.astype(np.float32))
    qe = l2_normalize(q.astype(np.float32))
    protos = colour_prototypes(g, owner, gal_black, n_cands, shrinkage=10.0)
    sc = score_colour_prototypes(qe, q_black, protos, qq)
    hub = gallery_hubness(g, owner, gal_black, protos, k=30)
    return sc - 0.5 * hub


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


def fit_lda(X: np.ndarray, y: np.ndarray, n_cls: int):
    mu = X.mean(axis=0, keepdims=True)
    sd = np.maximum(X.std(axis=0, keepdims=True), 1e-4)
    Xn = ((X - mu) / sd).astype(np.float64)
    cnt = np.bincount(y, minlength=n_cls).astype(np.float64)[:, None]
    means = np.zeros((n_cls, Xn.shape[1]), dtype=np.float64)
    np.add.at(means, y, Xn)
    means /= np.maximum(cnt, 1.0)
    diff = Xn - means[y]
    S_W = (diff.T @ diff) / len(Xn)
    S_W += 0.15 * (np.trace(S_W) / S_W.shape[0]) * np.eye(S_W.shape[0])
    ew, vw = np.linalg.eigh(S_W)
    W_wccn = (vw * (1.0 / np.sqrt(np.maximum(ew, 1e-12)))[None, :]) @ vw.T
    m_w = means @ W_wccn
    S_B = (m_w.T @ m_w) / n_cls
    eb, vb = np.linalg.eigh(S_B)
    snr = np.maximum(eb - 0.08, 0.0)
    P_lda = (W_wccn @ (vb * np.sqrt(snr / (snr + 0.1 + 1e-12))[None, :])).astype(np.float32)
    return mu, sd, P_lda


def score_and_save(emb_dir: Path, data_root: Path, pools: list[str], tag: str, mu, sd, P_lda):
    import pandas as pd

    for pool in pools:
        d = dict(np.load(emb_dir / f"katago_ai_emb_{pool}.npz"))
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
        out_p = emb_dir / f"scores_katago_ai_{tag}_{pool}.npz"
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
        msg = f"Saved {out_p}"
        ans_p = data_root / f"interim/v2/eval_v2_big/{pool}/answers.csv"
        if pool in ("val", "test") and ans_p.exists():
            ans = pd.read_csv(ans_p).set_index("question_id")["player_id"].astype(str)
            cpos = {c: i for i, c in enumerate(cids)}
            truth = np.array([cpos[ans.loc[q]] for q in qids], dtype=np.int64)
            for nm, sc in (("Gal4V", sc_gal4), ("GlobalLDA", sc_glda), ("Combo", sc_combo)):
                t5 = np.argsort(-sc, axis=1)[:, :5]
                pts = float(((t5 == truth[:, None]) * RANK_POINTS).sum(1).mean())
                t1 = float((t5[:, 0] == truth).mean())
                msg += f" | {nm}={pts:.4f} (t1={t1:.4f})"
        print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", type=Path, default=Path("runs/a2_katago_ai"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--train-npz", type=Path, default=Path("runs/a2_katago_ai/train_katago_ai_tr_g12_s24.npz"))
    args = ap.parse_args()

    t0 = time.time()
    tr = dict(np.load(args.train_npz))
    X_tr = stack_views(tr)
    y_tr = tr["y"].astype(np.int64)
    n_tr = int(tr["n_classes"])

    print(f"1) Fitting leak-free {n_tr}-player Global SNR-WCCN/LDA on {len(X_tr)} games...", flush=True)
    mu_tr, sd_tr, P_tr = fit_lda(X_tr, y_tr, n_tr)
    print(f"   Fitted in {time.time()-t0:.1f}s", flush=True)
    score_and_save(args.emb_dir, args.data_root, ["val", "test", "pub2", "priv2"], "sup_tr", mu_tr, sd_tr, P_tr)

    ev_v = dict(np.load(args.emb_dir / "katago_ai_emb_val.npz"))
    ev_t = dict(np.load(args.emb_dir / "katago_ai_emb_test.npz"))
    X_all = np.concatenate([X_tr, stack_views(ev_v, "gal_"), stack_views(ev_t, "gal_")], axis=0)
    y_all = np.concatenate([
        y_tr,
        n_tr + ev_v["gal_owner"].astype(np.int64),
        n_tr + len(ev_v["cids"]) + ev_t["gal_owner"].astype(np.int64),
    ], axis=0)
    n_all = n_tr + len(ev_v["cids"]) + len(ev_t["cids"])
    print(f"\n2) Fitting ALL-{n_all}-player Global SNR-WCCN/LDA on {len(X_all)} games...", flush=True)
    mu_all, sd_all, P_all = fit_lda(X_all, y_all, n_all)
    score_and_save(args.emb_dir, args.data_root, ["pub2", "priv2"], "all8007", mu_all, sd_all, P_all)


if __name__ == "__main__":
    main()
