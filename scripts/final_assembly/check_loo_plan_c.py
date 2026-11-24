"""Pre-registered Issue #190 Leak-Free Verification for Plan C ALL-12 (Items 1, 2, 6-part-2).

Runs strictly on desktop CPU (CUDA_VISIBLE_DEVICES=-1) using exact desktop protocols
(gauge.loo_scores / judge138.py / opp137.py, paired candidate bootstrap NB=1000, seed=0):

  - Item 1: Plan C ALL-12 Stage-2 RAW vs Plan C v1 Stage-2 RAW (Official Gallery LOO).
            Threshold: pub2 > 0 & priv2 > 0 & merged diff >= max(+0.0020, 2*sd).
  - Item 2: 0.8 * ALL-12 + 0.2 * v1 (Stage-2 RAW) vs single winner of Item 1.
            Threshold: pub2 > 0 & priv2 > 0 & merged diff >= 2*sd.
  - Item 6 (part 2): Opponent Head Official Gallery LOO AUC (exact opp137.py protocol):
            Test Plan C ALL-12 (8,007-class Stage-2 raw head):
              - 5-head (b63c, b80raw, b80all, b63call24, mfa_all12) vs 4-head (b63c, b80raw, b80all, b63call24)
              - 5-head (with mfa_all12) vs 5-head (with mfav1)
              - 6-head (with both mfav1 + mfa_all12) vs best 5-head
            Threshold: pub2 > 0 & priv2 > 0 & merged AUC diff >= max(+0.0020, 2*sd).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("GOWHO_ROOT", r"D:\Project\ai-cup-gowho"))
sys.path.insert(0, str(ROOT / "runs/b134_oppcomm"))
sys.path.insert(0, str(ROOT / "runs/b116_rerank_enroll"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runs/b160_dualrerank_all8007/src"))
sys.path.insert(0, str(ROOT / "runs/final_grand"))

from check_loo_prechecks import POOLS, loo_scores, paired_bootstrap_report, points


def ensure_all12_head(all12_dir: Path) -> Path:
    hp = all12_dir / "head_8007.npy"
    if not hp.exists():
        ck_path = all12_dir / "arcface_final.pkl"
        if not ck_path.exists():
            ck_path = all12_dir / "arcface_latest.pkl"
        print(f"Extracting 8,007-class head from {ck_path} ...", flush=True)
        with open(ck_path, "rb") as f:
            ck = pickle.load(f)
        w = np.array(ck["params"]["arcface_weight"][:8007], dtype=np.float32, copy=True)
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        np.save(hp, w)
        print(f"Saved {hp} {w.shape}", flush=True)
    return hp


def run_items_1_and_2() -> dict:
    t0 = time.time()
    v1_dir = ROOT / "runs/c1_mfaconformer/out_v1/arcface"
    all_dir = ROOT / "runs/c1_mfaconformer/out_all12/arcface"
    pts_v1, pts_all, pts_8020 = {}, {}, {}
    owners, ncands = {}, {}

    for pool in POOLS:
        dv1 = np.load(v1_dir / f"eval_mfa_{pool}.npz", allow_pickle=True)
        dall = np.load(all_dir / f"eval_mfa_{pool}.npz", allow_pickle=True)
        for k in ("gal_owner", "gal_black", "cids"):
            assert np.array_equal(dv1[k], dall[k]), (pool, k)
        own, gb, nc = dv1["gal_owner"], dv1["gal_black"].astype(bool), len(dv1["cids"])
        owners[pool], ncands[pool] = own, nc
        S_v1 = loo_scores(dv1["fwd_gal"], own, gb, nc)
        S_all = loo_scores(dall["fwd_gal"], own, gb, nc)
        zm = lambda x: (x - x.mean()) / x.std()
        S_blend = 0.8 * zm(S_all) + 0.2 * zm(S_v1)
        pts_v1[pool] = points(S_v1, own)
        pts_all[pool] = points(S_all, own)
        pts_8020[pool] = points(S_blend, own)
        print(
            f"[Item 1&2 {pool}] RAW LOO: v1={pts_v1[pool].mean():.4f}  "
            f"all12={pts_all[pool].mean():.4f}  blend8020={pts_8020[pool].mean():.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    r1 = paired_bootstrap_report(
        "Item 1: Plan C ALL-12 RAW vs Plan C v1 RAW",
        pts_all,
        pts_v1,
        owners,
        ncands,
        min_abs=0.0020,
    )
    winner_pts = pts_all if r1["passed"] else pts_v1
    winner_name = "all12" if r1["passed"] else "v1"
    r2 = paired_bootstrap_report(
        f"Item 2: Plan C 0.8*ALL-12 + 0.2*v1 RAW vs single winner ({winner_name})",
        pts_8020,
        winner_pts,
        owners,
        ncands,
        min_abs=0.0,
    )
    if r2["passed"]:
        final_choice = "blend8020"
    else:
        final_choice = winner_name
    print(f"\n>>> Plan C Pre-Registered Final Choice: {final_choice}", flush=True)
    return dict(item1=r1, item2=r2, final_choice=final_choice)


def run_item6_part2() -> dict:
    import j126local as J
    from comm126b import heads as load_b63_b80_heads, post

    t0 = time.time()
    all_dir = ROOT / "runs/c1_mfaconformer/out_all12/arcface"
    hp_all12 = ensure_all12_head(all_dir)

    meta = pd.read_parquet(ROOT / "data/processed/train/meta.parquet")
    train = J.train_classes(meta)
    rank_all = meta.groupby("player_idx")["rank_idx"].first().sort_index()
    spl = pd.read_csv(ROOT / "data/interim/splits_v2.csv").set_index("player_idx").sort_index()
    old_idx = train.index.to_numpy()
    onehot8 = np.eye(J.R)[rank_all.to_numpy()]
    K, _ = J.kernel_from_heads(meta, train)
    W_b63, W_b80 = load_b63_b80_heads()

    def load_pt_head(rel_path: str, n_cls: int) -> np.ndarray:
        ck = torch.load(ROOT / rel_path, map_location="cpu", weights_only=False)
        w = ck["state"]["identity_head.weight"].float().numpy()[:n_cls]
        return w / np.linalg.norm(w, axis=1, keepdims=True)

    W_b80all = load_pt_head("runs/moveseq_nextmove_hd1all/final.pt", 8007)
    W_b63all24 = load_pt_head("runs/moveseq_b63call24/final.pt", 8007)
    W_mfav1 = np.load(ROOT / "runs/c1_mfaconformer/out_v1/arcface/head_6807.npy").astype(np.float32)
    W_mfa12 = np.load(hp_all12).astype(np.float32)

    def loo_auc(L: np.ndarray, own: np.ndarray, n_c: int) -> np.ndarray:
        lL = J.ALPHA * np.log(L + 1e-12)
        SC = np.zeros((n_c, J.R))
        np.add.at(SC, own, lL)
        def sm(x):
            x = x - x.max(-1, keepdims=True)
            p = np.exp(x)
            return p / p.sum(-1, keepdims=True)
        S = np.log(L @ sm(SC).T + 1e-300)
        s_own = np.log((L * sm(SC[own] - lL)).sum(1) + 1e-300)
        oth = np.ones_like(S, bool)
        oth[np.arange(len(own)), own] = False
        lt = ((S < s_own[:, None]) & oth).sum(1)
        eq = ((S == s_own[:, None]) & oth).sum(1)
        return (lt + 0.5 * eq) / (n_c - 1)

    def to_8007(opp_emb: np.ndarray, W: np.ndarray) -> np.ndarray:
        p = post(opp_emb.astype(np.float32), W)
        if p.shape[1] == 8007:
            return p
        out = np.zeros((len(p), 8007), np.float32)
        out[:, old_idx] = p
        return out

    keys = ("h4_no_c", "h5_v1", "h5_all12", "h6_both", "single_all12")
    auc_map = {k: {} for k in keys}
    owners, ncands = {}, {}
    for pool in POOLS:
        emb_dir = ROOT / "runs/b71_pool/emb"
        e_b63 = np.load(emb_dir / f"eval_b63c_{pool}.npz", allow_pickle=True)
        e_b80 = np.load(emb_dir / f"eval_b80raw_{pool}.npz", allow_pickle=True)
        e_b80all = np.load(emb_dir / f"eval_b80all_{pool}.npz", allow_pickle=True)
        e_b63all = np.load(emb_dir / f"eval_b63call24_{pool}.npz", allow_pickle=True)
        e_v1 = np.load(ROOT / f"runs/c1_mfaconformer/out_v1/arcface/eval_mfa_{pool}.npz", allow_pickle=True)
        e_12 = np.load(all_dir / f"eval_mfa_{pool}.npz", allow_pickle=True)
        own, n_c = e_b63["gal_owner"], len(e_b63["cids"])
        owners[pool], ncands[pool] = own, n_c

        p63 = to_8007(e_b63["opp_gal"], W_b63)
        p80 = to_8007(e_b80["opp_gal"], W_b80)
        p80a = to_8007(e_b80all["opp_gal"], W_b80all)
        p63a = to_8007(e_b63all["opp_gal"], W_b63all24)
        pv1 = to_8007(e_v1["opp_gal"], W_mfav1)
        p12 = to_8007(e_12["opp_gal"], W_mfa12)

        combos = {
            "h4_no_c": (p63 + p80 + p80a + p63a) / 4.0,
            "h5_v1": (p63 + p80 + p80a + p63a + pv1) / 5.0,
            "h5_all12": (p63 + p80 + p80a + p63a + p12) / 5.0,
            "h6_both": (p63 + p80 + p80a + p63a + pv1 + p12) / 6.0,
            "single_all12": p12,
        }
        for k, P in combos.items():
            L = J.game_lik(P @ onehot8, e_b63["gal_hd1"], e_b63["gal_black"], K)
            auc_map[k][pool] = loo_auc(L, own, n_c)
        print(
            f"[Item 6p2 {pool}] AUC: "
            + "  ".join(f"{k}={auc_map[k][pool].mean():.4f}" for k in keys)
            + f" ({time.time()-t0:.1f}s)",
            flush=True,
        )

    r_add12 = paired_bootstrap_report("Item 6d: +Plan C ALL-12 (5-head) vs 4-head", auc_map["h5_all12"], auc_map["h4_no_c"], owners, ncands, min_abs=0.0020)
    r_swap = paired_bootstrap_report("Item 6e: 5-head (ALL-12) vs 5-head (v1)", auc_map["h5_all12"], auc_map["h5_v1"], owners, ncands, min_abs=0.0000)
    best5 = "h5_all12" if r_swap["merged_diff"] >= 0 else "h5_v1"
    r_6h = paired_bootstrap_report(f"Item 6f: 6-head (v1 + ALL-12) vs best 5-head ({best5})", auc_map["h6_both"], auc_map[best5], owners, ncands, min_abs=0.0020)
    return dict(add_all12_vs_4h=r_add12, all12_vs_v1_5h=r_swap, six_vs_best5=r_6h, best5=best5)


def main():
    t0 = time.time()
    res = {
        "plan_c_loo": run_items_1_and_2(),
        "item6_opp_part2": run_item6_part2(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = ROOT / "runs/final_grand/check_plan_c_190.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_p} in {res['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
