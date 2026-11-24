"""Test 3 zero-GPU upgrades stacked on top of our +0.0090 Grand Ensemble (B135 + Plan C + Plan A):

  Upgrade 1: Top-5 Local LR upgraded with Plan C (mfa_enr 320-d) and Plan A (HumanSL Global-LDA)
             per-game embeddings (isolated LR cache, zero pollution of B152 cache).
  Upgrade 2: #176 B1 cross-bucket two-slot Sinkhorn (PB.sinkhorn_bucket_two_slot, use_slack=True;
             NO #178-debunked B2!).
  Upgrade 3: #176 PSDA (col_shrunk, use_em=True, hub=0.5) computed across B63c + B80_enr + Plan C.

Strict validation protocol: select on v2 big val ONLY, confirm BLIND on v2 big test (orig & xb).
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import multiprocessing as mp
import pickle
import sys
import time
import warnings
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
import partA_psda as PA
import partB_xtrans as PB
from eval_plan_a_sup import get_humansl_scores
from eval_plan_c_and_grand import (
    compute_rank_comm_3head,
    load_mfa_head,
    mix_ens_preserve_scale,
)
from gowho.ensemble import RANK_POINTS, mix_rerank

LR_CACHE_DIR = ROOT / "runs/c1_mfaconformer/lr_cache_plus"
LR_CACHE_DIR.mkdir(parents=True, exist_ok=True)

_W = {}


def _init_w(G, Q, owner, qq, nq_rows, c_val):
    _W.update(G=G, Q=Q, C=c_val)
    _W["by_owner"] = [np.flatnonzero(owner == k) for k in range(int(owner.max()) + 1)]
    _W["by_q"] = [np.flatnonzero(qq == i) for i in range(nq_rows)]


def _local_lr_worker(items):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    warnings.simplefilter("ignore", ConvergenceWarning)
    G, Q, c_val = _W["G"], _W["Q"], _W["C"]
    out = np.zeros((len(items), 5))
    for j, (i, cs) in enumerate(items):
        rows = [_W["by_owner"][k] for k in cs]
        X = G[np.concatenate(rows)]
        y = np.repeat(np.arange(5), [len(r) for r in rows])
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-8] = 1.0
        clf = LogisticRegression(C=c_val, max_iter=300, solver="lbfgs").fit((X - mu) / sd, y)
        out[j] = clf.predict_log_proba((Q[_W["by_q"][i]] - mu) / sd).sum(0)
    return out


def eval_with_custom_lr(sp: C.Split152, S: np.ndarray, post_fn, subs_dict, G_feat, Q_feat, cache_tag: str, ps=(0.08,), c_lr=0.03, a_lr=0.5):
    cache_path = LR_CACHE_DIR / f"gd_{sp.name}_{cache_tag}.pkl"
    gd = pickle.load(open(cache_path, "rb")) if cache_path.exists() else {}
    res = {}
    for p in ps:
        subs = subs_dict[p]

        def one(s):
            P = post_fn(S[s], s)
            t5 = np.argsort(-P, 1, kind="stable")[:, :5]
            return t5, np.take_along_axis(P, t5, 1)

        pl = list(C.TPOOL.map(one, subs))
        keys = {(int(i), tuple(sorted(int(x) for x in c))) for s, (t5, _) in zip(subs, pl) for i, c in zip(s, t5)}
        todo = sorted(k for k in keys if k not in gd)
        if todo:
            t0 = time.time()
            chunks = [ch for ch in np.array_split(np.arange(len(todo)), 16) if len(ch)]
            ctx = mp.get_context("fork")
            with ctx.Pool(2, initializer=_init_w, initargs=(G_feat, Q_feat, sp.owner, sp.qq, len(sp.qids), c_lr)) as pool:
                out = pool.map(_local_lr_worker, [[todo[k] for k in ch] for ch in chunks])
            gmat = np.vstack(out)
            for idx_k, k in enumerate(todo):
                gd[k] = dict(zip(k[1], gmat[idx_k]))
            pickle.dump(gd, open(cache_path, "wb"))
            print(f"      [LR-{cache_tag}] trained {len(todo)} sets in {time.time()-t0:.1f}s", flush=True)

        tot = np.zeros(len(sp.truth))
        cnt = np.zeros(len(sp.truth))
        for s, (t5, P5) in zip(subs, pl):
            g = np.array([[gd[(int(i), tuple(sorted(int(x) for x in c)))][int(k)] for k in c] for i, c in zip(s, t5)])
            key = L.z5(P5) + a_lr * L.z5(g)
            order = np.take_along_axis(t5, np.argsort(-key, 1, kind="stable"), 1)
            tr = sp.truth[s]
            np.add.at(tot, s, ((order == tr[:, None]) * RANK_POINTS).sum(1))
            np.add.at(cnt, s, 1)
        res[p] = (tot, cnt)
    return res


def build_grand_S(sp: C.Split152, split: str, graph, mfa_head, w_c=0.65, w_a=0.14, a_b=0.025):
    out_dir = ROOT / "runs/c1_mfaconformer/out_v1/arcface"
    enr_dir = out_dir / "enrolled"
    mfa_enr = L.aligned(enr_dir / f"scores_{split}_enr.npz", sp.qids, sp.cids)
    r3, c3, _ = compute_rank_comm_3head(split, sp.qids, sp.cids, graph, mfa_head, out_dir / f"eval_mfa_{split}.npz")
    sc_a = get_humansl_scores(split, sp)["GlobalLDA+Gal4V"]
    rr_b = L.aligned(ROOT / f"runs/b160_dualrerank/dualrr_{split}.npz", sp.qids, sp.cids)

    ens_c = mix_ens_preserve_scale(sp.ens135, mfa_enr, w_c)
    F = L.mix(ens_c, sp.rr10, L.A_RR)
    if a_b > 0:
        F = mix_rerank(F, rr_b, a_b)
    S = F + 0.5 * F.std() * r3 + 0.2 * F.std() * c3
    if w_a > 0:
        S = S + w_a * S.std() * sc_a
    return S


def load_extra_lr_feats(sp: C.Split152, split: str):
    em_c = dict(np.load(ROOT / f"runs/c1_mfaconformer/out_v1/arcface/enrolled/eval_mfa_{split}_enr.npz"))
    em_a = dict(np.load(ROOT / f"runs/a1_humansl/scores_humansl_sup_tr_{split}.npz"))
    assert np.array_equal(em_c["qids"].astype(str), sp.qids)
    assert np.array_equal(em_c["cids"].astype(str), sp.cids)
    # Keep exact sp.G (b63c + b80enr + colour) and append L2-normalized Plan C & Plan A
    G_c = np.hstack([sp.sp.G, L.l2(em_c["fwd_gal"])])
    Q_c = np.hstack([sp.sp.Q, L.l2(em_c["fwd_q"])])
    G_ca = np.hstack([G_c, L.l2(em_a["gal_lda"])])
    Q_ca = np.hstack([Q_c, L.l2(em_a["q_lda"])])
    return (G_c, Q_c), (G_ca, Q_ca), em_c


def main():
    graph = C.build_opponent_graph()
    out_dir = ROOT / "runs/c1_mfaconformer/out_v1/arcface"
    mfa_head = load_mfa_head(out_dir / "arcface_final.pkl", 6807)

    sp_val = C.Split152("val", graph=graph)
    sp_test = C.Split152("test", graph=graph)

    S_val = build_grand_S(sp_val, "val", graph, mfa_head, w_c=0.65, w_a=0.14, a_b=0.025)
    S_test = build_grand_S(sp_test, "test", graph, mfa_head, w_c=0.65, w_a=0.14, a_b=0.025)

    (Gv_c, Qv_c), (Gv_ca, Qv_ca), em_cv = load_extra_lr_feats(sp_val, "val")
    (Gt_c, Qt_c), (Gt_ca, Qt_ca), em_ct = load_extra_lr_feats(sp_test, "test")

    # Baselines: B135 S_base AND Grand Ensemble with standard LR + standard 2-slot Sinkhorn
    print("=== [VAL] Baselines: B135 S_base vs Grand Ensemble (std LR + std Sinkhorn) ===", flush=True)
    b135_vo, _ = sp_val.evaluate_std(sp_val.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
    b135_vx, _ = sp_val.evaluate_std(sp_val.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)
    g_vo, _ = sp_val.evaluate_std(S_val, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
    g_vx, _ = sp_val.evaluate_std(S_val, scheme="xb", ps=(0.08, 0.1), use_lr=True)
    print("\n".join(C.format_diff(sp_val, b135_vo, g_vo, (0.0, 0.08, 0.1), label="Grand vs B135 orig ")[0]))
    print("\n".join(C.format_diff(sp_val, b135_vx, g_vx, (0.08, 0.1), label="Grand vs B135 xb   ")[0]))

    std_post = lambda S_sub, s: L.post(S_sub, *L.TWO)
    b1_post_val = lambda S_sub, s: PB.sinkhorn_bucket_two_slot(S_sub, sp_val.nq[s], t=0.03, lam=5.0, use_slack=True)
    b1_post_test = lambda S_sub, s: PB.sinkhorn_bucket_two_slot(S_sub, sp_test.nq[s], t=0.03, lam=5.0, use_slack=True)

    # Upgrade 1 on VAL: LR_plus_C vs LR_plus_CA
    print("\n=== [VAL Upgrade 1] Top-5 Local LR with Plan C & Plan A embeddings (delta vs Grand std-LR) ===", flush=True)
    lr_c_vo = eval_with_custom_lr(sp_val, S_val, std_post, sp_val.subs_orig, Gv_c, Qv_c, "plusC", ps=(0.0, 0.08))
    lr_c_vx = eval_with_custom_lr(sp_val, S_val, std_post, sp_val.subs_xb, Gv_c, Qv_c, "plusC", ps=(0.08,))
    print("\n".join(C.format_diff(sp_val, g_vo, lr_c_vo, (0.0, 0.08), label="LR+C orig ")[0]))
    print("\n".join(C.format_diff(sp_val, g_vx, lr_c_vx, (0.08,), label="LR+C xb   ")[0]))

    lr_ca_vo = eval_with_custom_lr(sp_val, S_val, std_post, sp_val.subs_orig, Gv_ca, Qv_ca, "plusCA", ps=(0.0, 0.08))
    lr_ca_vx = eval_with_custom_lr(sp_val, S_val, std_post, sp_val.subs_xb, Gv_ca, Qv_ca, "plusCA", ps=(0.08,))
    print("\n".join(C.format_diff(sp_val, g_vo, lr_ca_vo, (0.0, 0.08), label="LR+CA orig ")[0]))
    print("\n".join(C.format_diff(sp_val, g_vx, lr_ca_vx, (0.08,), label="LR+CA xb   ")[0]))

    # Pick best LR on VAL
    g_lrc = 0.5 * ((L.val_of(lr_c_vo[0.08]) - L.val_of(g_vo[0.08])) + (L.val_of(lr_c_vx[0.08]) - L.val_of(g_vx[0.08])))
    g_lrca = 0.5 * ((L.val_of(lr_ca_vo[0.08]) - L.val_of(g_vo[0.08])) + (L.val_of(lr_ca_vx[0.08]) - L.val_of(g_vx[0.08])))
    best_lr = "old"
    if g_lrc > 0.0002 or g_lrca > 0.0002:
        best_lr = "plusCA" if g_lrca >= g_lrc else "plusC"
    print(f"  -> Selected LR on VAL: {best_lr} (d_plusC={g_lrc:+.4f}, d_plusCA={g_lrca:+.4f})", flush=True)

    # Upgrade 2 on VAL: #176 B1 cross-bucket two-slot Sinkhorn
    print("\n=== [VAL Upgrade 2] #176 B1 Cross-Bucket Sinkhorn (delta vs Grand std-Sinkhorn) ===", flush=True)
    b1_vo, _ = sp_val.evaluate_custom(S_val, b1_post_val, sp_val.subs_orig, ps=(0.0, 0.08), use_lr=True)
    b1_vx, _ = sp_val.evaluate_custom(S_val, b1_post_val, sp_val.subs_xb, ps=(0.08, 0.1), use_lr=True)
    print("\n".join(C.format_diff(sp_val, g_vo, b1_vo, (0.0, 0.08), label="B1 orig ")[0]))
    print("\n".join(C.format_diff(sp_val, g_vx, b1_vx, (0.08, 0.1), label="B1 xb   ")[0]))
    use_b1 = (L.val_of(b1_vx[0.08]) - L.val_of(g_vx[0.08])) > 0.0002 and (L.val_of(b1_vo[0.0]) - L.val_of(g_vo[0.0])) > -0.0015

    # Upgrade 3 on VAL: #176 PSDA across B63c + B80_enr + Plan C
    print("\n=== [VAL Upgrade 3] #176 PSDA (B63c + B80_enr + Plan C) mixed into S_grand ===", flush=True)
    def psda_3mem(sp_obj, em_c_obj):
        nc = len(sp_obj.cids)
        s1 = PA.psda_scores(sp_obj.emb_b63["fwd_gal"], sp_obj.emb_b63["gal_owner"], sp_obj.emb_b63["gal_black"], sp_obj.emb_b63["fwd_q"], sp_obj.emb_b63["q_question"], sp_obj.emb_b63["q_black"], nc, mode="col_shrunk", use_em=True, shrink=10.0, hub_weight=0.5, len_norm="none")[0]
        s2 = PA.psda_scores(sp_obj.emb_b80["fwd_gal"], sp_obj.emb_b80["gal_owner"], sp_obj.emb_b80["gal_black"], sp_obj.emb_b80["fwd_q"], sp_obj.emb_b80["q_question"], sp_obj.emb_b80["q_black"], nc, mode="col_shrunk", use_em=True, shrink=10.0, hub_weight=0.5, len_norm="none")[0]
        s3 = PA.psda_scores(em_c_obj["fwd_gal"].astype(np.float32), em_c_obj["gal_owner"], em_c_obj["gal_black"], em_c_obj["fwd_q"].astype(np.float32), em_c_obj["q_question"], em_c_obj["q_black"], nc, mode="col_shrunk", use_em=True, shrink=10.0, hub_weight=0.5, len_norm="none")[0]
        return (s1 / s1.std() + s2 / s2.std() + 2.0 * s3 / s3.std()) / 4.0

    psda_v = psda_3mem(sp_val, em_cv)
    best_b_psda = 0.0
    best_g_psda = 0.0
    for bp in (0.04, 0.08):
        S_p = L.mix(S_val, psda_v, bp)
        po, _ = sp_val.evaluate_std(S_p, scheme="orig", ps=(0.08,), use_lr=True)
        px, _ = sp_val.evaluate_std(S_p, scheme="xb", ps=(0.08,), use_lr=True)
        lo, do = C.format_diff(sp_val, g_vo, po, (0.08,), label=f"PSDA b={bp:.2f} orig ")
        lx, dx = C.format_diff(sp_val, g_vx, px, (0.08,), label=f"PSDA b={bp:.2f} xb   ")
        print(lo[0]); print(lx[0])
        gp = 0.5 * (do[0.08][2] + dx[0.08][2])
        if gp > best_g_psda + 0.0002:
            best_g_psda, best_b_psda = gp, bp

    # FINAL COMBINED BLIND TEST CONFIRMATION!
    print(f"\n========================================================================")
    print(f"SELECTED UPGRADES ON VAL: best_lr={best_lr}, use_b1={use_b1}, psda_b={best_b_psda:.2f}")
    print(f"========================================================================")
    psda_t = psda_3mem(sp_test, em_ct) if best_b_psda > 0 else None

    for name, sp, S_raw, psda_m, pfn_b1, (Gc, Qc), (Gca, Qca) in [
        ("val", sp_val, S_val, psda_v, b1_post_val, (Gv_c, Qv_c), (Gv_ca, Qv_ca)),
        ("test", sp_test, S_test, psda_t, b1_post_test, (Gt_c, Qt_c), (Gt_ca, Qt_ca)),
    ]:
        bo_135, _ = sp.evaluate_std(sp.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
        bx_135, _ = sp.evaluate_std(sp.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)
        go_std, _ = sp.evaluate_std(S_raw, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
        gx_std, _ = sp.evaluate_std(S_raw, scheme="xb", ps=(0.08, 0.1), use_lr=True)

        S_fin = L.mix(S_raw, psda_m, best_b_psda) if best_b_psda > 0 else S_raw
        pfn = pfn_b1 if use_b1 else std_post
        if best_lr == "old":
            ro, _ = sp.evaluate_custom(S_fin, pfn, sp.subs_orig, ps=(0.0, 0.08, 0.1), use_lr=True)
            rx, _ = sp.evaluate_custom(S_fin, pfn, sp.subs_xb, ps=(0.08, 0.1), use_lr=True)
        else:
            Gf, Qf = (Gca, Qca) if best_lr == "plusCA" else (Gc, Qc)
            ro = eval_with_custom_lr(sp, S_fin, pfn, sp.subs_orig, Gf, Qf, best_lr, ps=(0.0, 0.08, 0.1))
            rx = eval_with_custom_lr(sp, S_fin, pfn, sp.subs_xb, Gf, Qf, best_lr, ps=(0.08, 0.1))

        print(f"\n--- [{name}] GRAND+UPGRADES vs GRAND_STD ---")
        print("\n".join(C.format_diff(sp, go_std, ro, (0.0, 0.08, 0.1), label=f"[{name} vsGrand orig] ")[0]))
        print("\n".join(C.format_diff(sp, gx_std, rx, (0.08, 0.1), label=f"[{name} vsGrand xb  ] ")[0]))
        print(f"--- [{name}] GRAND+UPGRADES vs B135 BASELINE ---")
        print("\n".join(C.format_diff(sp, bo_135, ro, (0.0, 0.08, 0.1), label=f"[{name} vsB135  orig] ")[0]))
        print("\n".join(C.format_diff(sp, bx_135, rx, (0.08, 0.1), label=f"[{name} vsB135  xb  ] ")[0]))
        print(C.format_breakdown(sp, bx_135, rx, p=0.08))


if __name__ == "__main__":
    main()
