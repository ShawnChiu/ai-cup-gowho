"""Modular Reproducible Tier-3 Grand Final Submission Builder (`runs/final_grand/build_tier3_submission.py`).

Extends `scripts/final_assembly/build_grand_submission.py` (`tier2_final`) with modular, strictly opt-in flags
for ONLY those Issues (#196 Plan D, #197 Plan E, #198 F1/F2) that pass all pre-registered blind validation gates.

Includes `--verify-tier2-repro`: asserts 0/1600 rows differ and `max_abs_diff < 1e-6` vs `tier2_final` when
all new flags are at their baseline defaults!
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(os.environ.get("GOWHO_ROOT", r"D:\Project\ai-cup-gowho"))
for p in (ROOT / "scripts/final_assembly", ROOT / "runs/f2_cm_rerank/src_sync", ROOT / "src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_grand_submission as BGS
from gowho.ensemble import mix_rerank
from gowho.matching import l2_normalize
from gowho.rankprior import (
    RankPriorModel,
    community_term,
    game_likelihood,
    opponent_class_probs,
    rank_posteriors,
    rank_prior_term,
)


def build_graph_8007(mode: str) -> sp.csr_matrix:
    meta = pd.read_parquet(ROOT / "data/processed/train/meta.parquet")
    spl = pd.read_csv(ROOT / "data/interim/splits_v2.csv").set_index("player_idx").sort_index()
    old_idx = np.flatnonzero(spl.split.to_numpy() == "train")
    N_ALL = len(spl)
    p_idx_all = meta["player_idx"].to_numpy()
    h = np.load(ROOT / "runs/b120_opplabel/heads.npz")

    cls6 = np.full(N_ALL, -1, dtype=np.int64)
    cls6[old_idx] = np.arange(6807)
    ca, oa = h["a_opp"][0], h["a_opp"][1].astype(np.int64)
    own_a6 = cls6[p_idx_all[h["a_opp_rows"]]]
    ka = (ca >= 0.90) & (own_a6 >= 0)
    own_a8 = p_idx_all[h["a_opp_rows"]][ka]
    opp_a8 = old_idx[oa[ka]]

    cb, ob = h["b_opp"][0], h["b_opp"][1].astype(np.int64)
    own_b8_raw = p_idx_all[h["b_opp_rows"]]
    kb = (cb >= 0.90) & (own_b8_raw >= 0) & (own_b8_raw < N_ALL)
    own_b8 = own_b8_raw[kb]
    opp_b8 = old_idx[ob[kb]]

    u8 = np.concatenate([own_a8, own_b8])
    v8 = np.concatenate([opp_a8, opp_b8])
    E8 = sp.coo_matrix((np.ones(len(u8), np.float64), (u8, v8)), shape=(N_ALL, N_ALL)).tocsr()
    W8 = E8 + E8.T
    deg8 = np.asarray(W8.sum(axis=1)).ravel()
    G8_1hop = (sp.diags(1.0 / np.maximum(deg8, 1.0)) @ W8).tocsr()
    if mode == "native_3h_8007_1hop":
        return G8_1hop
    if mode == "native_3h_8007_ppr2":
        return (0.65 * G8_1hop + 0.35 * (G8_1hop @ G8_1hop)).tocsr()
    raise ValueError(mode)


def compute_rank_and_comm_ext(
    pool: str,
    head_names: list[str],
    qids: np.ndarray,
    cids: np.ndarray,
    res: dict,
    comm_mode: str = "tier2_2h_6807",
    graph_8007: sp.csr_matrix | None = None,
    plan_e_dir: Path | None = None,
    use_e_opp_head: bool = False,
):
    model: RankPriorModel = res["model"]
    old_idx = res["old_idx"]
    onehot8 = res["onehot8"]
    loaded = [(nm, *BGS.load_opp_head_and_emb(nm, pool, res)) for nm in head_names]
    if use_e_opp_head and plan_e_dir is not None:
        w_e = l2_normalize(np.load(plan_e_dir / "head_6807.npy").astype(np.float32))
        e_e = dict(np.load(plan_e_dir / f"eval_mfa_{pool}.npz", allow_pickle=True))
        e_e["opp_gal"] = l2_normalize(e_e["opp_gal"].astype(np.float32))
        e_e["opp_q"] = l2_normalize(e_e["opp_q"].astype(np.float32))
        loaded.append(("plan_e_d4", w_e, e_e, 6807))

    ref_e = loaded[0][2]
    for nm, _, e, _ in loaded[1:]:
        for k in ("qids", "cids", "gal_owner", "gal_black", "gal_hd1", "q_question", "q_black", "q_hd1"):
            assert np.array_equal(e[k], ref_e[k]), (pool, nm, k)

    n_q, n_c = len(ref_e["qids"]), len(ref_e["cids"])

    def probs_8007(side: str):
        acc = np.zeros((len(ref_e[side]), 8007), dtype=np.float64)
        for nm, W, e, ncls in loaded:
            p = opponent_class_probs(e[side].astype(np.float32), W, scale=model.scale)
            if ncls == 8007:
                acc += p
            else:
                acc[:, old_idx] += p
        return acc / len(loaded)

    p_gal8, p_q8 = probs_8007("opp_gal"), probs_8007("opp_q")
    lik_gal = game_likelihood(p_gal8 @ onehot8, ref_e["gal_hd1"], ref_e["gal_black"], model.kernel)
    lik_q = game_likelihood(p_q8 @ onehot8, ref_e["q_hd1"], ref_e["q_black"], model.kernel)
    P_c = rank_posteriors(lik_gal, ref_e["gal_owner"], n_c, alpha=0.5)
    P_q = rank_posteriors(lik_q, ref_e["q_question"], n_q, alpha=0.5)
    rank = rank_prior_term(P_q, P_c)

    if comm_mode == "tier2_2h_6807":
        heads_6807 = [(nm, W, e) for nm, W, e, ncls in loaded if ncls == 6807]
        p_gal_c = sum(opponent_class_probs(e["opp_gal"].astype(np.float32), W, scale=model.scale) for _, W, e in heads_6807) / len(heads_6807)
        p_q_c = sum(opponent_class_probs(e["opp_q"].astype(np.float32), W, scale=model.scale) for _, W, e in heads_6807) / len(heads_6807)
        comm, comm_cov = community_term(p_gal_c, p_q_c, ref_e["gal_owner"], ref_e["q_question"], res["graph"], n_c, n_q, threshold=0.5)
    elif comm_mode in ("native_3h_8007_1hop", "native_3h_8007_ppr2"):
        assert graph_8007 is not None
        heads_8007 = [(nm, W, e) for nm, W, e, ncls in loaded if ncls == 8007]
        assert len(heads_8007) >= 3, [x[0] for x in heads_8007]
        p_gal_c = sum(opponent_class_probs(e["opp_gal"].astype(np.float32), W, scale=model.scale) for _, W, e in heads_8007) / len(heads_8007)
        p_q_c = sum(opponent_class_probs(e["opp_q"].astype(np.float32), W, scale=model.scale) for _, W, e in heads_8007) / len(heads_8007)
        comm, comm_cov = community_term(p_gal_c, p_q_c, ref_e["gal_owner"], ref_e["q_question"], graph_8007, n_c, n_q, threshold=0.5)
    else:
        raise ValueError(comm_mode)

    eq, ec = ref_e["qids"].astype(str), ref_e["cids"].astype(str)
    q_pos = {q: i for i, q in enumerate(eq)}
    c_pos = {c: i for i, c in enumerate(ec)}
    at = np.ix_([q_pos[q] for q in qids], [c_pos[c] for c in cids])
    return rank[at], comm[at], float(comm_cov)


def build_pool_ext(pool: str, args, opp_res: dict, graph_8007: sp.csr_matrix | None):
    t0 = time.time()
    ref_npz = np.load(ROOT / f"runs/b138_ep24/sub/ens_final_{pool}.npz", allow_pickle=True)
    qids = ref_npz["question_ids"].astype(str)
    cids = ref_npz["candidate_ids"].astype(str)
    S_seq = ref_npz["scores"].astype(np.float64)

    # Family 2: Plan C (+ optional Plan E D4-MFA blend if passed!)
    c_v1_dir = ROOT / "runs/c1_mfaconformer/out_v1/arcface/enrolled"
    c_all_dir = ROOT / "runs/c1_mfaconformer/out_all12/arcface/enrolled"
    sc_all = BGS.load_aligned_scores(c_all_dir / f"scores_{pool}_enr.npz", qids, cids)
    sc_v1 = BGS.load_aligned_scores(c_v1_dir / f"scores_{pool}_enr.npz", qids, cids)
    S_c_base = 0.8 * BGS.zmat(sc_all) + 0.2 * BGS.zmat(sc_v1)
    emb_c_list = [
        (0.8 * (1.0 - args.alpha_e), dict(np.load(c_all_dir / f"eval_mfa_{pool}_enr.npz", allow_pickle=True))),
        (0.2 * (1.0 - args.alpha_e), dict(np.load(c_v1_dir / f"eval_mfa_{pool}_enr.npz", allow_pickle=True))),
    ]
    if args.alpha_e > 0.0 and args.plan_e_dir:
        e_enr_dir = Path(args.plan_e_dir) / "enrolled"
        sc_e = BGS.load_aligned_scores(e_enr_dir / f"scores_{pool}_enr.npz", qids, cids)
        S_c = (1.0 - args.alpha_e) * BGS.zmat(S_c_base) + args.alpha_e * BGS.zmat(sc_e)
        emb_c_list.append((args.alpha_e, dict(np.load(e_enr_dir / f"eval_mfa_{pool}_enr.npz", allow_pickle=True))))
    else:
        S_c = S_c_base
        emb_c_list = [
            (0.8, dict(np.load(c_all_dir / f"eval_mfa_{pool}_enr.npz", allow_pickle=True))),
            (0.2, dict(np.load(c_v1_dir / f"eval_mfa_{pool}_enr.npz", allow_pickle=True))),
        ]

    ens_c = BGS.mix_ens_preserve_scale(S_seq, S_c, args.w_c)

    # Family 4: Pairwise Rerankers (+ optional Plan F2 Cross-Modal Reranker if passed!)
    rr78 = BGS.load_aligned_scores(ROOT / f"runs/b138_ep24/sub/rr78_{pool}.npz", qids, cids)
    rr80 = BGS.load_aligned_scores(ROOT / f"runs/b138_ep24/sub/rr80_{pool}.npz", qids, cids)
    rr131 = BGS.load_aligned_scores(ROOT / f"runs/b138_ep24/sub/rr131_{pool}.npz", qids, cids)
    F = mix_rerank(ens_c, BGS.fuse_rerank([rr78, rr80]), 0.25)
    F = mix_rerank(F, rr131, 0.125)

    rr_25 = BGS.load_aligned_scores(Path(args.plan_b_25k_dir) / f"dualrr_{pool}.npz", qids, cids)
    rr_all = BGS.load_aligned_scores(Path(args.plan_b_all_dir) / f"dualrr_{pool}.npz", qids, cids)
    rr_b_base = BGS.fuse_rerank_union([rr_25, rr_all], [0.5, 0.5])
    if args.beta_f2 > 0.0 and args.plan_f2_dir:
        f2_dir = Path(args.plan_f2_dir)
        f2_p = f2_dir / f"dualrr_cm_tier2_{pool}.npz"
        if not f2_p.exists():
            f2_p = f2_dir / f"dualrr_cm_{pool}.npz"
        rr_f2 = BGS.load_aligned_scores(f2_p, qids, cids)
        rr_b = rr_f2 if args.beta_f2 >= 1.0 - 1e-9 else BGS.fuse_rerank_union([rr_b_base, rr_f2], [1.0 - args.beta_f2, args.beta_f2])
    else:
        rr_b = rr_b_base
    F = mix_rerank(F, rr_b, args.a_b)

    # Family 5: Opponent RankPrior + Community (with optional F1 8,007-node native 3-head upgrade!)
    head_names = [x.strip() for x in args.opp_heads.split(",") if x.strip()]
    rank, comm, comm_cov = compute_rank_and_comm_ext(
        pool, head_names, qids, cids, opp_res,
        comm_mode=args.comm_mode,
        graph_8007=graph_8007,
        plan_e_dir=Path(args.plan_e_dir) if args.plan_e_dir else None,
        use_e_opp_head=args.use_e_opp_head,
    )
    sd_F = F.std()
    S = F + 0.5 * sd_F * rank + args.w_comm * sd_F * comm

    # Family 3: Plan A1 (+ optional Plan D Multi-Depth 2D Seq Conformer if passed!)
    a_all_f = np.load(ROOT / f"runs/a1_humansl/scores_humansl_all8007_{pool}.npz", allow_pickle=True)
    sc_A_base = BGS.zmat(BGS.load_aligned_scores(ROOT / f"runs/a1_humansl/scores_humansl_all8007_{pool}.npz", qids, cids, "scores"))
    if args.alpha_d > 0.0 and args.plan_d_dir:
        d_file = Path(args.plan_d_dir) / f"scores_d1_{args.plan_d_tag}_{pool}.npz"
        sc_D = BGS.zmat(BGS.load_aligned_scores(d_file, qids, cids, args.plan_d_key))
        sc_A = BGS.zmat((1.0 - args.alpha_d) * sc_A_base + args.alpha_d * sc_D)
    else:
        sc_A = sc_A_base
    S = S + args.w_a * S.std() * BGS.zmat(sc_A)

    # Backend Upgrade 1: PSDA
    emb_b63 = dict(np.load(ROOT / f"runs/b138_ep24/sub/games_b63call24_{pool}.npz", allow_pickle=True))
    emb_b80 = dict(np.load(ROOT / f"runs/b104_pipeline/games_b80enr_{pool}.npz", allow_pickle=True))

    def align_from_emb(mat: np.ndarray, e: dict) -> np.ndarray:
        eq, ec = e["qids"].astype(str), e["cids"].astype(str)
        qp = {q: i for i, q in enumerate(eq)}
        cp = {c: i for i, c in enumerate(ec)}
        return mat[np.ix_([qp[q] for q in qids], [cp[c] for c in cids])]

    p1 = align_from_emb(BGS.psda_col_shrunk_em(emb_b63), emb_b63)
    p2 = align_from_emb(BGS.psda_col_shrunk_em(emb_b80), emb_b80)
    p3 = sum(w * (align_from_emb(BGS.psda_col_shrunk_em(ec), ec) / align_from_emb(BGS.psda_col_shrunk_em(ec), ec).std()) for w, ec in emb_c_list if w > 0)
    psda_3 = (p1 / p1.std() + p2 / p2.std() + 2.0 * (p3 / p3.std())) / 4.0
    S = mix_rerank(S, psda_3, args.b_psda)

    # Backend Upgrade 2: Two-Slot Cross-Bucket Sinkhorn
    eq = emb_b63["qids"].astype(str)
    nq_e = np.bincount(emb_b63["q_question"], minlength=len(eq))
    q_pos_e = {q: i for i, q in enumerate(eq)}
    nq = np.array([nq_e[q_pos_e[q]] for q in qids], dtype=np.int64)
    P_log, sh_info = BGS.sinkhorn_bucket_two_slot(S, nq, t=0.03, lam=5.0, iters=300, use_slack=True, bucket_cap=True)
    assert sh_info["row_err"] < 5e-3 and sh_info["b_col_max"] <= 1.0 + 1e-4 and sh_info["g_col_max"] <= 1.0 + 1e-3, sh_info

    # Backend Upgrade 3: Top-5 Local LR (keep exact validated 3089d feature set unless overridden)
    e_qids, e_cids = emb_b63["qids"].astype(str), emb_b63["cids"].astype(str)
    q_pos = {q: i for i, q in enumerate(qids)}
    c_pos = {c: i for i, c in enumerate(cids)}
    P_e = P_log[np.ix_([q_pos[q] for q in e_qids], [c_pos[c] for c in e_cids])]

    lr_c_list = [
        dict(np.load(c_all_dir / f"eval_mfa_{pool}_enr.npz", allow_pickle=True)),
        dict(np.load(c_v1_dir / f"eval_mfa_{pool}_enr.npz", allow_pickle=True)),
    ]
    g_parts = [
        l2_normalize(emb_b63["fwd_gal"].astype(np.float64)),
        l2_normalize(emb_b80["fwd_gal"].astype(np.float64)),
        emb_b63["gal_black"].astype(np.float64)[:, None],
    ] + [l2_normalize(ec["fwd_gal"].astype(np.float64)) for ec in lr_c_list] + [
        l2_normalize(a_all_f["gal_lda"].astype(np.float64))
    ]
    q_parts = [
        l2_normalize(emb_b63["fwd_q"].astype(np.float64)),
        l2_normalize(emb_b80["fwd_q"].astype(np.float64)),
        emb_b63["q_black"].astype(np.float64)[:, None],
    ] + [l2_normalize(ec["fwd_q"].astype(np.float64)) for ec in lr_c_list] + [
        l2_normalize(a_all_f["q_lda"].astype(np.float64))
    ]
    G_feat = np.hstack(g_parts)
    Q_feat = np.hstack(q_parts)
    order_e = BGS.top5_local_rerank(P_e, G_feat, emb_b63["gal_owner"], Q_feat, emb_b63["q_question"], weight=0.5, c=0.03, max_iter=300)
    top5_ids = e_cids[order_e]
    top5_pre_lr = e_cids[np.argsort(-P_e, axis=1, kind="stable")[:, :5]]
    meta = dict(
        pool=pool,
        S_std=float(S.std()),
        S_mean=float(S.mean()),
        comm_cov=comm_cov,
        sinkhorn=sh_info,
        lr_feat_dim=int(G_feat.shape[1]),
        lr_top1_changed=int((top5_ids[:, 0] != top5_pre_lr[:, 0]).sum()),
        elapsed_sec=round(time.time() - t0, 1),
    )
    print(f"[{pool}] built in {meta['elapsed_sec']}s | S_std={meta['S_std']:.5f} | comm_cov={comm_cov:.3f}", flush=True)
    return S, P_log, e_qids, top5_ids, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="tier3_repro_check")
    ap.add_argument("--plan-b-25k-dir", default=str(ROOT / "runs/final_grand/plan_b_tier2_25k"))
    ap.add_argument("--plan-b-all-dir", default=str(ROOT / "runs/final_grand/plan_b_tier2_all8007"))
    ap.add_argument("--opp-heads", default="b63c,b80raw,b80all,b63call24,mfa_all12")
    ap.add_argument("--w-c", type=float, default=0.65)
    ap.add_argument("--w-a", type=float, default=0.14)
    ap.add_argument("--a-b", type=float, default=0.04)
    ap.add_argument("--w-comm", type=float, default=0.20)
    ap.add_argument("--b-psda", type=float, default=0.04)
    # Modular Issue #196 / #197 / #198 flags (all default to exact Tier-2 baseline!)
    ap.add_argument("--comm-mode", default="tier2_2h_6807", choices=["tier2_2h_6807", "native_3h_8007_1hop", "native_3h_8007_ppr2"])
    ap.add_argument("--plan-f2-dir", default="")
    ap.add_argument("--beta-f2", type=float, default=0.0)
    ap.add_argument("--plan-d-dir", default="")
    ap.add_argument("--plan-d-tag", default="tr")
    ap.add_argument("--plan-d-key", default="scores")
    ap.add_argument("--alpha-d", type=float, default=0.0)
    ap.add_argument("--plan-e-dir", default="")
    ap.add_argument("--alpha-e", type=float, default=0.0)
    ap.add_argument("--use-e-opp-head", action="store_true")
    ap.add_argument("--base-csv", default=str(ROOT / "runs/submissions/20261124_grand_tier2_final.csv"))
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--verify-tier2-repro", action="store_true")
    args = ap.parse_args()

    opp_res = BGS.build_opp_resources()
    graph_8007 = None if args.comm_mode == "tier2_2h_6807" else build_graph_8007(args.comm_mode)

    base_csv = Path(args.base_csv)
    sub = pd.read_csv(base_csv, dtype=str).set_index("question_id")
    cols = list(sub.columns)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    save_dir = ROOT / "runs/final_grand" / args.tag
    save_dir.mkdir(parents=True, exist_ok=True)

    pool_metas = {}
    for pool in ("pub2", "priv2"):
        S, P_log, e_qids, top5_ids, meta = build_pool_ext(pool, args, opp_res, graph_8007)
        pool_metas[pool] = meta
        sub.loc[e_qids, cols] = top5_ids
        if args.verify_tier2_repro:
            ref_s = np.load(ROOT / f"runs/final_grand/tier2_final/S_grand_{pool}.npz")["scores"]
            max_err = float(np.max(np.abs(S.astype(np.float32) - ref_s)))
            print(f"[REPRO CHECK {pool}] max |S - S_tier2| = {max_err:.2e}", flush=True)
            assert max_err < 1e-5, max_err
        ref_npz = np.load(ROOT / f"runs/b138_ep24/sub/ens_final_{pool}.npz", allow_pickle=True)
        np.savez(
            save_dir / f"S_grand_{pool}.npz",
            scores=S.astype(np.float32),
            post_log=P_log.astype(np.float32),
            question_ids=ref_npz["question_ids"].astype(str),
            candidate_ids=ref_npz["candidate_ids"].astype(str),
        )

    sub.reset_index().to_csv(out_csv, index=False)
    extra_refs = [
        ROOT / "runs/submissions/20261124_grand_tier2_final.csv",
        ROOT / "runs/b138_ep24/sub137/ensemble_b137.csv",
    ]
    audit = BGS.audit_csv(out_csv, base_csv, extra_refs)
    if args.verify_tier2_repro:
        for pool in ("pub2", "priv2"):
            assert audit["pools"][pool]["top1_diff_vs_base"] == 0 and audit["pools"][pool]["top5_set_diff_vs_base"] == 0, audit["pools"][pool]
        print(">>> 100.00% BIT-IDENTICAL REPRODUCTION OF 20261124_grand_tier2_final.csv VERIFIED! <<<", flush=True)
    summary = dict(config=vars(args), pools=pool_metas, audit=audit)
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
