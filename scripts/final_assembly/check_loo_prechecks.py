"""Pre-registered Issue #190 Leak-Free Official Gallery LOO & Opponent AUC Pre-Checks.

Runs strictly on desktop CPU (CUDA_VISIBLE_DEVICES=-1) using exact desktop protocols
(gauge.loo_scores / judge138.py / opp137.py, paired candidate bootstrap NB=1000, seed=0):

  - Item 3: Family 1 Slot (#170 4-way equal [Incumbent] vs 3-slot 1/3:1/6:1/6:1/3 [Challenger])
            strictly on RAW un-enrolled embeddings (b63call24, b80raw, b80all, b90).
  - Item 4: Plan A1 (6,807 Global-LDA [Incumbent] vs 8,007 Global-LDA [Challenger])
            strictly on gal_lda ONLY (zero pool-fitted Gal4V leakage!).
  - Item 6 (part 1): Opponent Head LOO AUC (exact opp137.py protocol)
            Incumbent = #166 3-head (B63c + B80raw + B80all)
            Test adding: (6a) b63call24 (8,007-class)
                         (6b) Plan C v1 (6,807-class, for Tier-1 Backup verification)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("GOWHO_ROOT", r"D:\Project\ai-cup-gowho"))
sys.path.insert(0, str(ROOT / "runs/b134_oppcomm"))
sys.path.insert(0, str(ROOT / "runs/b116_rerank_enroll"))
sys.path.insert(0, str(ROOT / "runs/b127_offloo"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runs/b160_dualrerank_all8007/src"))

from gowho.matching import colour_prototypes, l2_normalize
from gowho.ensemble import RANK_POINTS

POOLS = ("pub2", "priv2")
NB = 1000
SHRINK = 10.0
HUB = 0.5
HUB_K = 30


def loo_scores(G: np.ndarray, owner: np.ndarray, gb: np.ndarray, n: int, batch: int = 256) -> np.ndarray:
    """Exact copy of runs/b127_offloo/gauge.py::loo_scores (zero query leakage, exact LOO)."""
    G = l2_normalize(np.asarray(G, dtype=np.float32))
    N = len(G)
    gb = np.asarray(gb, bool)
    idx = np.arange(N)
    P = colour_prototypes(G, owner, gb, n, shrinkage=SHRINK)
    H = np.where(gb[:, None], G @ P[0].T, G @ P[1].T)
    Hm = H.copy()
    Hm[np.arange(N), owner] = -np.inf
    top = -np.sort(-np.partition(Hm, -(HUB_K + 1), axis=0)[-(HUB_K + 1):], axis=0)
    sumk, kth, k1 = top[:HUB_K].sum(0).astype(np.float64), top[HUB_K - 1], top[HUB_K]
    G64 = G.astype(np.float64)
    total = np.zeros((n, G.shape[1]))
    np.add.at(total, owner, G64)
    sums = np.zeros((2, n, G.shape[1]))
    cnt = np.zeros((2, n))
    for side, m in enumerate((gb, ~gb)):
        np.add.at(sums[side], owner[m], G64[m])
        cnt[side] = np.bincount(owner[m], minlength=n)
    nall = np.bincount(owner, minlength=n).astype(np.float64)
    out = np.empty((N, n), np.float32)
    for s0 in range(0, N, batch):
        g = idx[s0:s0 + batch]
        B = len(g)
        c = owner[g]
        side = np.where(gb[g], 0, 1)
        mean_all = (total[c] - G64[g]) / (nall[c] - 1)[:, None]
        newP = np.empty((2, B, G.shape[1]), np.float32)
        for t in (0, 1):
            hit = side == t
            st = sums[t][c] - hit[:, None] * G64[g]
            nt = cnt[t][c] - hit
            newP[t] = l2_normalize((st + SHRINK * mean_all) / (nt + SHRINK)[:, None])
        Hc = np.where(gb[:, None], G @ newP[0].T, G @ newP[1].T)
        Hc[owner[:, None] == c[None, :]] = -np.inf
        penc = np.partition(Hc, -HUB_K, axis=0)[-HUB_K:].mean(0)
        hg = Hm[g]
        pen = np.where(hg >= kth[None, :], (sumk[None, :] - hg + k1[None, :]) / HUB_K, sumk[None, :] / HUB_K)
        pen[np.arange(B), c] = penc
        sc = H[g].copy()
        sc[np.arange(B), c] = np.einsum("bd,bd->b", G[g], newP[side, np.arange(B)])
        out[s0:s0 + B] = sc - HUB * pen
    return out


def points(S: np.ndarray, truth: np.ndarray) -> np.ndarray:
    top5 = np.argsort(-S, axis=1)[:, :5]
    return ((top5 == truth[:, None]) * RANK_POINTS).sum(1)


def paired_bootstrap_report(
    name: str,
    pts_new: dict[str, np.ndarray],
    pts_old: dict[str, np.ndarray],
    owners: dict[str, np.ndarray],
    n_cands: dict[str, int],
    min_abs: float = 0.0,
) -> dict:
    rng = np.random.default_rng(0)
    res = {}
    for pool in POOLS:
        d = pts_new[pool] - pts_old[pool]
        n = n_cands[pool]
        own = owners[pool]
        res[pool] = dict(
            new=float(pts_new[pool].mean()),
            old=float(pts_old[pool].mean()),
            diff=float(d.mean()),
            s=np.bincount(own, weights=d, minlength=n),
            c=np.bincount(own, minlength=n).astype(float),
            n=n,
        )
    bs = {p: [] for p in POOLS}
    bs["merged"] = []
    for _ in range(NB):
        ts = tc = 0.0
        for pool in POOLS:
            r = res[pool]
            j = rng.integers(0, r["n"], r["n"])
            ss, cc = r["s"][j].sum(), r["c"][j].sum()
            bs[pool].append(ss / cc)
            ts += ss
            tc += cc
        bs["merged"].append(ts / tc)
    sd = {k: float(np.std(v)) for k, v in bs.items()}
    tot = sum(res[p]["s"].sum() for p in POOLS) / sum(res[p]["c"].sum() for p in POOLS)
    thr_2sd = 2.0 * sd["merged"]
    thr_ceil = math.ceil(thr_2sd * 1000.0 - 1e-9) / 1000.0
    thr_eff = max(min_abs, thr_2sd)
    passed = bool(res["pub2"]["diff"] > 0 and res["priv2"]["diff"] > 0 and tot >= thr_eff)
    z = tot / max(sd["merged"], 1e-12)
    print(f"\n=== {name} ===", flush=True)
    for pool in POOLS:
        r = res[pool]
        print(
            f"  [{pool:5s}] old={r['old']:.4f} -> new={r['new']:.4f}  diff={r['diff']:+.4f} "
            f"(sd={sd[pool]:.4f}, +-2sd [{r['diff']-2*sd[pool]:+.4f}, {r['diff']+2*sd[pool]:+.4f}])",
            flush=True,
        )
    print(
        f"  [MERGED] diff={tot:+.4f} (sd={sd['merged']:.4f}, z={z:+.2f}s) | "
        f"thr=max({min_abs:.4f}, 2*sd={thr_2sd:.4f})={thr_eff:.4f} (ceil001={thr_ceil:.3f}) -> "
        f"{'PASS (UPGRADE)' if passed else 'FAIL (KEEP INCUMBENT)'}",
        flush=True,
    )
    return dict(
        name=name,
        passed=passed,
        merged_diff=float(tot),
        merged_sd=sd["merged"],
        z_score=float(z),
        thr_eff=float(thr_eff),
        thr_ceil=float(thr_ceil),
        pools={p: dict(old=res[p]["old"], new=res[p]["new"], diff=res[p]["diff"], sd=sd[p]) for p in POOLS},
    )


def run_item3_family1() -> dict:
    t0 = time.time()
    emb_dir = ROOT / "runs/b71_pool/emb"
    pts_4way, pts_3slot, pts_4way_z, pts_3slot_z = {}, {}, {}, {}
    owners, ncands = {}, {}
    indiv = {}
    for pool in POOLS:
        mats = {}
        ref_own = ref_cids = ref_gb = None
        for tag in ("b63call24", "b80raw", "b80all", "b90"):
            d = np.load(emb_dir / f"eval_{tag}_{pool}.npz", allow_pickle=True)
            own, gb, cids = d["gal_owner"], d["gal_black"].astype(bool), d["cids"].astype(str)
            if ref_own is None:
                ref_own, ref_cids, ref_gb = own, cids, gb
            else:
                assert np.array_equal(own, ref_own) and np.array_equal(cids, ref_cids) and np.array_equal(gb, ref_gb), tag
            mats[tag] = loo_scores(d["fwd_gal"], own, gb, len(cids))
            indiv[(pool, tag)] = float(points(mats[tag], own).mean())
        owners[pool] = ref_own
        ncands[pool] = len(ref_cids)
        # Raw mean (matches ensemble.combine)
        S_4way = 0.25 * (mats["b63call24"] + mats["b80raw"] + mats["b80all"] + mats["b90"])
        S_3slot = (mats["b63call24"] + 0.5 * (mats["b80raw"] + mats["b80all"]) + mats["b90"]) / 3.0
        pts_4way[pool] = points(S_4way, ref_own)
        pts_3slot[pool] = points(S_3slot, ref_own)
        # Global-z diagnostic
        zm = lambda x: (x - x.mean()) / x.std()
        S_4way_z = 0.25 * (zm(mats["b63call24"]) + zm(mats["b80raw"]) + zm(mats["b80all"]) + zm(mats["b90"]))
        S_3slot_z = (zm(mats["b63call24"]) + 0.5 * (zm(mats["b80raw"]) + zm(mats["b80all"])) + zm(mats["b90"])) / 3.0
        pts_4way_z[pool] = points(S_4way_z, ref_own)
        pts_3slot_z[pool] = points(S_3slot_z, ref_own)
        print(
            f"[Item 3 {pool}] indiv raw LOO: "
            + "  ".join(f"{t}={indiv[(pool, t)]:.4f}" for t in ("b63call24", "b80raw", "b80all", "b90"))
            + f"  ({time.time()-t0:.1f}s)",
            flush=True,
        )
    r_raw = paired_bootstrap_report("Item 3: Family 1 (3-slot vs #170 4-way equal, RAW mean)", pts_3slot, pts_4way, owners, ncands)
    r_z = paired_bootstrap_report("Item 3 [diag]: Family 1 (3-slot vs 4-way, global-z)", pts_3slot_z, pts_4way_z, owners, ncands)
    return dict(primary=r_raw, diag_z=r_z, indiv={f"{p}_{t}": v for (p, t), v in indiv.items()})


def run_item4_plan_a1() -> dict:
    t0 = time.time()
    a1_dir = ROOT / "runs/a1_humansl"
    pts_6807, pts_8007, owners, ncands = {}, {}, {}, {}
    for pool in POOLS:
        emb = np.load(a1_dir / f"humansl_emb_{pool}.npz", allow_pickle=True)
        d6 = np.load(a1_dir / f"scores_humansl_sup_tr_{pool}.npz", allow_pickle=True)
        d8 = np.load(a1_dir / f"scores_humansl_all8007_{pool}.npz", allow_pickle=True)
        assert np.array_equal(d6["candidate_ids"].astype(str), emb["cids"].astype(str))
        assert np.array_equal(d8["candidate_ids"].astype(str), emb["cids"].astype(str))
        own, gb, nc = emb["gal_owner"], emb["gal_black"].astype(bool), len(emb["cids"])
        # Self-check: strictly gal_lda ONLY (zero Gal4V!)
        S6 = loo_scores(d6["gal_lda"], own, gb, nc)
        S8 = loo_scores(d8["gal_lda"], own, gb, nc)
        pts_6807[pool] = points(S6, own)
        pts_8007[pool] = points(S8, own)
        owners[pool] = own
        ncands[pool] = nc
        print(f"[Item 4 {pool}] Plan A1 gal_lda LOO computed ({time.time()-t0:.1f}s)", flush=True)
    return paired_bootstrap_report("Item 4: Plan A1 Global-LDA (8,007 vs 6,807, strictly gal_lda ONLY)", pts_8007, pts_6807, owners, ncands)


def run_item6_opp_heads() -> dict:
    """Exact opp137.py LOO AUC protocol on pub2 + priv2."""
    import j126local as J
    from comm126b import heads as load_b63_b80_heads, post

    t0 = time.time()
    meta = pd.read_parquet(ROOT / "data/processed/train/meta.parquet")
    train = J.train_classes(meta)
    rank_all = meta.groupby("player_idx")["rank_idx"].first().sort_index()
    assert len(rank_all) == 8007 and (rank_all.index.to_numpy() == np.arange(8007)).all()
    spl = pd.read_csv(ROOT / "data/interim/splits_v2.csv").set_index("player_idx").sort_index()
    old_idx = train.index.to_numpy()
    assert (np.flatnonzero(spl.split.to_numpy() == "train") == old_idx).all()
    onehot8 = np.eye(J.R)[rank_all.to_numpy()]
    K, _ = J.kernel_from_heads(meta, train)
    W_b63, W_b80 = load_b63_b80_heads()  # both (6807, 256)

    def load_pt_head(rel_path: str, n_cls: int) -> np.ndarray:
        ck = torch.load(ROOT / rel_path, map_location="cpu", weights_only=False)
        w = ck["state"]["identity_head.weight"].float().numpy()[:n_cls]
        return w / np.linalg.norm(w, axis=1, keepdims=True)

    W_b80all = load_pt_head("runs/moveseq_nextmove_hd1all/final.pt", 8007)
    W_b63all24 = load_pt_head("runs/moveseq_b63call24/final.pt", 8007)
    W_mfav1 = np.load(ROOT / "runs/c1_mfaconformer/out_v1/arcface/head_6807.npy").astype(np.float32)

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

    def embed_probs_8007(opp_emb: np.ndarray, W: np.ndarray) -> np.ndarray:
        p = post(opp_emb.astype(np.float32), W)
        if p.shape[1] == 8007:
            return p
        out = np.zeros((len(p), 8007), np.float32)
        out[:, old_idx] = p
        return out

    auc_map = {k: {} for k in ("old2", "h3_166", "h4_plus_b63all24", "h4_plus_mfav1", "h5_both", "single_b63all24", "single_mfav1")}
    owners, ncands = {}, {}
    for pool in POOLS:
        emb_dir = ROOT / "runs/b71_pool/emb"
        e_b63 = np.load(emb_dir / f"eval_b63c_{pool}.npz", allow_pickle=True)
        e_b80 = np.load(emb_dir / f"eval_b80raw_{pool}.npz", allow_pickle=True)
        e_b80all = np.load(emb_dir / f"eval_b80all_{pool}.npz", allow_pickle=True)
        e_b63all = np.load(emb_dir / f"eval_b63call24_{pool}.npz", allow_pickle=True)
        e_mfav1 = np.load(ROOT / f"runs/c1_mfaconformer/out_v1/arcface/eval_mfa_{pool}.npz", allow_pickle=True)
        for e in (e_b80, e_b80all, e_b63all, e_mfav1):
            for f in ("gal_owner", "gal_black", "gal_hd1", "q_question"):
                assert np.array_equal(e[f], e_b63[f]), (pool, f)
        own, n_c = e_b63["gal_owner"], len(e_b63["cids"])
        owners[pool], ncands[pool] = own, n_c

        p_b63 = embed_probs_8007(e_b63["opp_gal"], W_b63)
        p_b80 = embed_probs_8007(e_b80["opp_gal"], W_b80)
        p_b80all = embed_probs_8007(e_b80all["opp_gal"], W_b80all)
        p_b63all = embed_probs_8007(e_b63all["opp_gal"], W_b63all24)
        p_mfav1 = embed_probs_8007(e_mfav1["opp_gal"], W_mfav1)

        combos = {
            "old2": (p_b63 + p_b80) / 2.0,
            "h3_166": (p_b63 + p_b80 + p_b80all) / 3.0,
            "h4_plus_b63all24": (p_b63 + p_b80 + p_b80all + p_b63all) / 4.0,
            "h4_plus_mfav1": (p_b63 + p_b80 + p_b80all + p_mfav1) / 4.0,
            "h5_both": (p_b63 + p_b80 + p_b80all + p_b63all + p_mfav1) / 5.0,
            "single_b63all24": p_b63all,
            "single_mfav1": p_mfav1,
        }
        for k, P in combos.items():
            L = J.game_lik(P @ onehot8, e_b63["gal_hd1"], e_b63["gal_black"], K)
            auc_map[k][pool] = loo_auc(L, own, n_c)
        print(
            f"[Item 6 {pool}] AUC: "
            + "  ".join(f"{k}={auc_map[k][pool].mean():.4f}" for k in ("old2", "h3_166", "h4_plus_b63all24", "h4_plus_mfav1", "h5_both"))
            + f" ({time.time()-t0:.1f}s)",
            flush=True,
        )

    out = {}
    # Sanity reproduction of #166 (+0.0064 expected)
    out["repro_166"] = paired_bootstrap_report("Item 6 [sanity]: #166 3-head vs old 2-head", auc_map["h3_166"], auc_map["old2"], owners, ncands, min_abs=0.0020)
    # Pre-registered 6a: + b63call24 on top of #166 3-head
    out["add_b63call24"] = paired_bootstrap_report("Item 6a: +b63call24 (4-head) vs #166 3-head", auc_map["h4_plus_b63all24"], auc_map["h3_166"], owners, ncands, min_abs=0.0020)
    # 6b: + Plan C v1 on top of #166 3-head and on top of 4-head
    out["add_mfav1_to_3h"] = paired_bootstrap_report("Item 6b: +Plan C v1 (4-head) vs #166 3-head", auc_map["h4_plus_mfav1"], auc_map["h3_166"], owners, ncands, min_abs=0.0020)
    out["add_mfav1_to_4h"] = paired_bootstrap_report("Item 6c: +Plan C v1 (5-head) vs 4-head (+b63call24)", auc_map["h5_both"], auc_map["h4_plus_b63all24"], owners, ncands, min_abs=0.0020)
    return out


def main():
    t0 = time.time()
    print(f"=== Issue #190 Pre-Checks (ROOT={ROOT}) ===", flush=True)
    res = {
        "item3_family1": run_item3_family1(),
        "item4_plan_a1": run_item4_plan_a1(),
        "item6_opp_part1": run_item6_opp_heads(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = ROOT / "runs/final_grand/prechecks_190.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_p} in {res['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
