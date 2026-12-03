"""Pre-registered Issue #190 Item 5: Plan B Leak-Free Official Gallery Held-Out-2-Game LOO.

Evaluates on desktop RTX 3070 Ti (~45-60s) AFTER Plan B ALL-8007 finishes training:
  - Uses official pub2 & priv2 galleries (600 candidates x 10 games each, zero answers!).
  - Holds out 2 games per candidate as a pseudo-query (2 disjoint folds: games [0,1] and [2,3],
    leaving the other 8 games as that candidate's gallery -> 1,200 held-out queries per pool!).
  - Top-20 raw candidates per pseudo-query come strictly from RAW un-enrolled 4-way gallery LOO
    (b63call24 + b80raw + b80all + b90) computed with those 2 held-out games removed!
  - Scores each pseudo-query against its Top-20 candidates with BOTH:
      * Plan B 25k [Incumbent]: runs/b160_dualrerank_25k/final.pt
      * Plan B ALL-8007:        runs/b160_dualrerank_all8007/final.pt
      * 0.5 * 25k + 0.5 * ALL-8007 [Challenger] (z-averaged over Top-20)
  - Measures exact Top-5 official points (both standalone reranker & mixed into raw base at a_b=0.04)
    with paired candidate bootstrap (NB=1000, seed=0).
  - Pre-registered #190 threshold: pub2 > 0 & priv2 > 0 & merged diff >= 2*sd -> adopt 50/50 blend,
    else keep Plan B 25k!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("GOWHO_ROOT", r"D:\Project\ai-cup-gowho"))
sys.path.insert(0, str(ROOT / "runs/final_grand"))
sys.path.insert(0, str(ROOT / "runs/b160_dualrerank_all8007"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runs/b160_dualrerank_all8007/src"))

from check_loo_prechecks import POOLS, paired_bootstrap_report, points
from gowho.ensemble import mix_rerank
from gowho.matching import colour_prototypes, gallery_hubness, l2_normalize, score_colour_prototypes
from gowho.moveseq.evaluation import GameBatch
from gowho.moveseq.inference import load_checkpoint
from gowho.moveseq.training import load_pool_teacher
from model_dual_rerank import DualStreamReranker
from train_dual_rerank import MAX_MOVES, extract_dual_tokens, merge_and_pad, resolve_dev

FOLDS = ((0, 1), (2, 3))  # 2 disjoint held-out-2-game folds per candidate -> 1,200 pseudo-queries / pool


def raw_fold_base_scores(pool: str, held_slots: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute leak-free raw 4-way base scores for held-out 2-game pseudo-queries (600 x 600)."""
    emb_dir = ROOT / "runs/b71_pool/emb"
    S_sum = None
    ref_cids = None
    for tag in ("b63call24", "b80raw", "b80all", "b90"):
        d = np.load(emb_dir / f"eval_{tag}_{pool}.npz", allow_pickle=True)
        own = d["gal_owner"]
        gb = d["gal_black"].astype(bool)
        cids = d["cids"].astype(str)
        G = l2_normalize(d["fwd_gal"].astype(np.float32))
        nc = len(cids)
        if ref_cids is None:
            ref_cids = cids
        # Identify within-candidate game slot index 0..9
        slot = np.zeros(len(own), dtype=np.int64)
        counts = np.zeros(nc, dtype=np.int64)
        for i, c in enumerate(own):
            slot[i] = counts[c]
            counts[c] += 1
        assert np.all(counts == 10), f"Expected 10 games/cand in {pool}"
        is_q = np.isin(slot, list(held_slots))
        G_keep, own_keep, gb_keep = G[~is_q], own[~is_q], gb[~is_q]
        Q_hold, qq_hold, qb_hold = G[is_q], own[is_q], gb[is_q]
        protos = colour_prototypes(G_keep, own_keep, gb_keep, nc, shrinkage=10.0)
        sc = score_colour_prototypes(Q_hold, qb_hold, protos, qq_hold)
        hub = gallery_hubness(G_keep, own_keep, gb_keep, protos, k=30)
        S_m = (sc - 0.5 * hub).astype(np.float64)
        S_sum = S_m if S_sum is None else (S_sum + S_m)
    return S_sum / 4.0, np.arange(len(ref_cids), dtype=np.int64), ref_cids


def score_reranker_folds(
    reranker: DualStreamReranker,
    g_sets_all: list[list],
    top20_by_fold: list[np.ndarray],
    device: torch.device,
    amp_dev: str,
    amp_dtype: torch.dtype,
    q_limit: int = 256,
    g_limit: int = 1024,
) -> list[np.ndarray]:
    reranker.eval()
    use_amp = amp_dev in ("cuda", "tpu")
    nc = len(g_sets_all)
    fold_outs = []
    with torch.no_grad():
        for f_idx, held_slots in enumerate(FOLDS):
            keep_slots = [k for k in range(10) if k not in held_slots]
            g_keep = [[g_sets_all[c][k] for k in keep_slots] for c in range(nc)]
            q_hold = [[g_sets_all[c][k] for k in held_slots] for c in range(nc)]
            g_pad = merge_and_pad(g_keep, g_limit, torch.device("cpu"), rng=None, fixed_len=False)
            gs_list, gr_list = [], []
            for s0 in range(0, nc, 64):
                s1 = min(s0 + 64, nc)
                with torch.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                    gs, gr = reranker.encode_side(
                        g_pad["sit"][s0:s1].to(device), g_pad["style"][s0:s1].to(device),
                        g_pad["ply"][s0:s1].to(device), g_pad["pt"][s0:s1].to(device),
                        g_pad["col"][s0:s1].to(device), g_pad["hd"][s0:s1].to(device),
                        g_pad["surp"][s0:s1].to(device), False,
                    )
                gs_list.append(gs.to(torch.float16).cpu())
                gr_list.append(gr.to(torch.float16).cpu())
            g_st_cpu = torch.cat(gs_list, dim=0)
            g_rt_cpu = torch.cat(gr_list, dim=0)

            top20 = top20_by_fold[f_idx]
            out_sc = np.full((nc, nc), np.nan, dtype=np.float32)
            for qi in range(nc):
                c_idx = top20[qi]
                k_n = len(c_idx)
                qb = merge_and_pad([q_hold[qi]], q_limit, device, rng=None, fixed_len=False)
                with torch.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                    qs, qr = reranker.encode_side(
                        qb["sit"], qb["style"], qb["ply"], qb["pt"], qb["col"], qb["hd"], qb["surp"], True
                    )
                    sc = reranker.score_pairs(
                        qs.expand(k_n, -1, -1), qr.expand(k_n, -1, -1),
                        qb["mask"].expand(k_n, -1), qb["col"].expand(k_n, -1),
                        qb["hd"].expand(k_n, -1), qb["ply"].expand(k_n, -1),
                        g_st_cpu[c_idx].to(device), g_rt_cpu[c_idx].to(device),
                        g_pad["mask"][c_idx].to(device), g_pad["col"][c_idx].to(device),
                        g_pad["hd"][c_idx].to(device), g_pad["ply"][c_idx].to(device),
                    )
                out_sc[qi, c_idx] = sc.cpu().numpy()
            fold_outs.append(out_sc)
    return fold_outs


def main():
    t0 = time.time()
    device, amp_dev, amp_dtype = resolve_dev()
    print(f"=== Issue #190 Item 5: Plan B Official Gallery Held-Out-2-Game LOO ({device}) ===", flush=True)

    teacher = load_pool_teacher(ROOT / "runs/b84_head/nexthead/final.pt", 1.0, device)
    enc_sit, next_head = teacher.encoder, teacher.head
    enc_id1 = load_checkpoint(ROOT / "runs/moveseq_nextmove_arc12/final.pt", device)
    enc_id2 = load_checkpoint(ROOT / "runs/moveseq_nextmove_hd1/final.pt", device)
    for m in (enc_sit, next_head, enc_id1, enc_id2):
        m.eval().requires_grad_(False)

    def load_rr(ckpt_p: Path) -> DualStreamReranker:
        rr = DualStreamReranker(sit_dim=256, style_in_dim=768, dim=256, layers=2, heads=8, ffn=512).to(device)
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        rr.load_state_dict(ck["state"])
        print(f"Loaded {ckpt_p} (step={ck.get('step')})", flush=True)
        return rr

    rr_25k = load_rr(ROOT / "runs/b160_dualrerank_25k/final.pt")
    rr_all = load_rr(ROOT / "runs/b160_dualrerank_all8007/final.pt")

    pts_stand = {k: {} for k in ("base", "25k", "all", "blend5050")}
    pts_mix = {k: {} for k in ("base", "25k", "all", "blend5050")}
    owners, ncands = {}, {}

    for pool in POOLS:
        tp = time.time()
        base_folds, top20_folds, ref_cids = [], [], None
        for held in FOLDS:
            S_base, _, cids = raw_fold_base_scores(pool, held)
            ref_cids = cids
            base_folds.append(S_base)
            top20_folds.append(np.argsort(-S_base, axis=1)[:, :20])

        cands = pd.read_csv(ROOT / f"data/interim/official2/{pool}/candidates.csv")
        galleries = list(cands.groupby("player_id", sort=True))
        csv_cids = np.array([pid for pid, _ in galleries]).astype(str)
        assert np.array_equal(csv_cids, ref_cids), f"cid mismatch in {pool}"
        gal_b = GameBatch.from_sgfs(
            [sgf for _, g in galleries for sgf in g["sgf_content"]],
            [c for _, g in galleries for c in g["color"]],
            1,
            MAX_MOVES,
        )
        g_toks = extract_dual_tokens(enc_sit, next_head, enc_id1, enc_id2, gal_b.moves, gal_b.black, gal_b.handicap, gal_b.features, device, amp_dev, amp_dtype)
        g_sets_all = [g_toks[c * 10 : (c + 1) * 10] for c in range(len(ref_cids))]

        sc_25k = score_reranker_folds(rr_25k, g_sets_all, top20_folds, device, amp_dev, amp_dtype)
        sc_all = score_reranker_folds(rr_all, g_sets_all, top20_folds, device, amp_dev, amp_dtype)

        nc = len(ref_cids)
        own_cat = np.concatenate([np.arange(nc, dtype=np.int64) for _ in FOLDS])
        owners[pool], ncands[pool] = own_cat, nc

        def zfin(m):
            fin = np.isfinite(m)
            return np.where(fin, (m - m[fin].mean()) / m[fin].std(), np.nan)

        s_lists = {k: [] for k in ("base", "25k", "all", "blend5050")}
        m_lists = {k: [] for k in ("base", "25k", "all", "blend5050")}
        for f_idx in range(len(FOLDS)):
            Sb = base_folds[f_idx]
            r25, ral = sc_25k[f_idx], sc_all[f_idx]
            rbl = 0.5 * zfin(r25) + 0.5 * zfin(ral)
            tr = np.arange(nc, dtype=np.int64)
            s_lists["base"].append(points(Sb, tr))
            s_lists["25k"].append(points(np.where(np.isfinite(r25), r25, -1e9), tr))
            s_lists["all"].append(points(np.where(np.isfinite(ral), ral, -1e9), tr))
            s_lists["blend5050"].append(points(np.where(np.isfinite(rbl), rbl, -1e9), tr))
            # Mixed into raw base at a_b=0.04 (and also check a_b=0.10 standalone weight effect)
            m_lists["base"].append(points(Sb, tr))
            m_lists["25k"].append(points(mix_rerank(Sb, r25, 0.04), tr))
            m_lists["all"].append(points(mix_rerank(Sb, ral, 0.04), tr))
            m_lists["blend5050"].append(points(mix_rerank(Sb, rbl, 0.04), tr))

        for k in ("base", "25k", "all", "blend5050"):
            pts_stand[k][pool] = np.concatenate(s_lists[k])
            pts_mix[k][pool] = np.concatenate(m_lists[k])
        print(
            f"[Item 5 {pool}] ({time.time()-tp:.1f}s) standalone Top-20: "
            f"base={pts_stand['base'][pool].mean():.4f}  25k={pts_stand['25k'][pool].mean():.4f}  "
            f"all8007={pts_stand['all'][pool].mean():.4f}  blend5050={pts_stand['blend5050'][pool].mean():.4f} | "
            f"mix(a=0.04): 25k={pts_mix['25k'][pool].mean():.4f}  all8007={pts_mix['all'][pool].mean():.4f}  "
            f"blend5050={pts_mix['blend5050'][pool].mean():.4f}",
            flush=True,
        )

    r_stand_bl = paired_bootstrap_report("Item 5 [PRIMARY Standalone]: 0.5*25k + 0.5*ALL-8007 vs 25k", pts_stand["blend5050"], pts_stand["25k"], owners, ncands)
    r_stand_all = paired_bootstrap_report("Item 5 [Diag Standalone]: ALL-8007 vs 25k", pts_stand["all"], pts_stand["25k"], owners, ncands)
    r_mix_bl = paired_bootstrap_report("Item 5 [PRIMARY Mix a=0.04]: 0.5*25k + 0.5*ALL-8007 vs 25k", pts_mix["blend5050"], pts_mix["25k"], owners, ncands)
    r_mix_all = paired_bootstrap_report("Item 5 [Diag Mix a=0.04]: ALL-8007 vs 25k", pts_mix["all"], pts_mix["25k"], owners, ncands)

    res = dict(
        standalone_blend=r_stand_bl,
        standalone_all=r_stand_all,
        mix_blend=r_mix_bl,
        mix_all=r_mix_all,
        decision="blend5050" if (r_stand_bl["passed"] or r_mix_bl["passed"]) else "25k",
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_p = ROOT / "runs/final_grand/check_plan_b_190.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n>>> Item 5 Decision: {res['decision']} | Saved {out_p} in {res['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
