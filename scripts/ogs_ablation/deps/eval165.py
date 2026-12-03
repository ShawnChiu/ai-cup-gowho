"""B165 自我檢查 (b) 的替代（CPU、只讀）：本機沒有 common152（Split152 orig／xb 抽法），改用 B135 的 judge 管線
（j126local：一人一題 p=0／重複題 p=0.08、0.1，seed 1）在 v2 big val／test 算同一個大合體配方的分數。
比較：B135（judge135 build 五個全開＋原兩格 Sinkhorn＋原 LR）vs 大合體 std（原 Sinkhorn＋原 LR）vs 大合體完整（B1 Sinkhorn＋LR+CA）。
配方和 make_sub165.py 完全相同（同一個 grand_S）。只描述，不選任何東西。
    python eval165.py [val] [test]
"""
import os
import sys
import time
import types
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = "D:/Project/ai-cup-gowho/"
sys.path.insert(0, R + "runs/final_grand")
import build_grand_submission as G  # noqa: E402

sys.path.insert(0, R + "runs/b116_rerank_enroll")
sys.path.insert(0, R + "runs/b134_oppcomm")
sys.path.insert(0, R + "runs/b135_bundle")
import j126local as J  # noqa: E402
from comm126 import build_graph  # noqa: E402
from comm126b import comm_from_post, heads, post, rank_term_post  # noqa: E402
from judge135 import B80RAW, ENS, MEMBERS, RF, RR131, build  # noqa: E402

from gowho.ensemble import RANK_POINTS, mix_rerank  # noqa: E402
from gowho.matching import colour_prototypes, gallery_hubness, l2_normalize, score_colour_prototypes  # noqa: E402

warnings.filterwarnings("ignore")
CV1 = R + "runs/c1_mfaconformer/out_v1/arcface/enrolled/"
W_C, A_B, W_A, B_PSDA = 0.65, 0.04, 0.14, 0.04
REF135 = {"val": (0.8607, 0.8496, 0.8467), "test": (0.8512, 0.8399, 0.8410)}  # out135.txt／out135b.txt B135 列
KEYS = ("gal_owner", "gal_black", "q_question", "q_black")

_src = open(R + "runs/a1_humansl/eval_plan_a_wccn.py", encoding="utf-8").read()
_g = dict(np=np, l2_normalize=l2_normalize, colour_prototypes=colour_prototypes, gallery_hubness=gallery_hubness,
          score_colour_prototypes=score_colour_prototypes)
_body = _src[_src.index("def wccn_score"):]
_body = _body[: _body.index("\ndef ", 10)]
exec(compile(_body, "wccn_score", "exec"), _g)
wccn_score = _g["wccn_score"]


def same_games(e, e0, name):
    assert (np.asarray(e["qids"]).astype(str) == np.asarray(e0["qids"]).astype(str)).all(), name
    assert (np.asarray(e["cids"]).astype(str) == np.asarray(e0["cids"]).astype(str)).all(), name
    for f in KEYS:
        assert (np.asarray(e[f]) == np.asarray(e0[f])).all(), (name, f)


def gal4v(tag, e0):
    emb = dict(np.load(R + f"runs/a1_humansl/humansl_emb_{tag}.npz", allow_pickle=True))
    same_games(emb, e0, "humansl_emb")
    sp = types.SimpleNamespace(cids=e0["cids"], owner=e0["gal_owner"], qq=e0["q_question"],
                               emb_b63={"gal_black": e0["gal_black"], "q_black": e0["q_black"]})
    parts = [G.zmat(wccn_score(emb[f"gal_{k}"], emb[f"q_{k}"], sp, reg=0.2, mode="snr_wccn"))
             for k in ("delta_surp", "delta_phases", "delta_std", "chosen_mean")]
    return G.zmat(sum(parts) / 4.0)


def grand_S(tag, X, e0, e80, qids, cids, res, sc_gal4):
    """與 make_sub165.py 相同的配方（Sinkhorn／LR 之前）。e0／e80 的題目與候選人順序 = qids／cids。"""
    mfa_enr = G.load_aligned_scores(CV1 + f"scores_{tag}_enr.npz", qids, cids)
    ens_c = G.mix_ens_preserve_scale(X["ens"][(True, True)], mfa_enr, W_C)
    F = J.mix(ens_c, X["rf"], J.A_RR)
    F = J.mix(F, X["rr131"], 0.125)
    F = mix_rerank(F, G.load_aligned_scores(R + f"runs/b160_dualrerank_25k/dualrr_{tag}.npz", qids, cids), A_B)
    r3, c3, _ = G.compute_rank_and_comm(tag, ["b63c", "b80raw", "mfav1"], qids, cids, res)
    S = F + 0.5 * F.std() * r3 + 0.2 * F.std() * c3
    sc_glda6 = G.load_aligned_scores(R + f"runs/a1_humansl/scores_humansl_sup_tr_{tag}.npz", qids, cids, "scores_lda")
    S = S + W_A * S.std() * G.zmat(0.6 * G.zmat(sc_glda6) + 0.4 * G.zmat(sc_gal4))
    ec = dict(np.load(CV1 + f"eval_mfa_{tag}_enr.npz", allow_pickle=True))
    same_games(ec, e0, "planC_enr")
    p1, p2, p3 = (G.psda_col_shrunk_em(dict(x)) for x in (dict(e0), dict(e80), ec))
    psda = (p1 / p1.std() + p2 / p2.std() + 2.0 * p3 / p3.std()) / 4.0
    return mix_rerank(S, psda, B_PSDA), ec


def run_custom(D, S, Gf, Qf, cache, b1, ps=J.PS):
    truth = D["truth"]
    posts, keys = {}, set()
    for p in ps:
        lst = []
        for s in D["subs"][p]:
            if b1:
                P = G.sinkhorn_bucket_two_slot(S[s], D["nq"][s], t=0.03, lam=5.0, iters=300, use_slack=True, bucket_cap=True)[0]
            else:
                P = J.post(S[s], *J.TWO)
            t5 = np.argsort(-P, 1, kind="stable")[:, :5]
            lst.append((t5, np.take_along_axis(P, t5, 1)))
            keys |= {(i, tuple(sorted(c))) for i, c in zip(s, t5)}
        posts[p] = lst
    J.local_sets(dict(D, G=Gf, Q=Qf), keys, cache)
    out = {}
    for p in ps:
        tot, cnt = np.zeros(len(truth)), np.zeros(len(truth))
        for s, (t5, P5) in zip(D["subs"][p], posts[p]):
            g = np.array([[cache[(i, tuple(sorted(c)))][k] for k in c] for i, c in zip(s, t5)])
            order = np.take_along_axis(t5, np.argsort(-(J.z5(P5) + J.A_LR * J.z5(g)), 1, kind="stable"), 1)
            np.add.at(tot, s, ((order == truth[s][:, None]) * RANK_POINTS).sum(1))
            np.add.at(cnt, s, 1)
        out[p] = (tot, cnt)
    return out


def main():
    t0 = time.time()
    meta = pd.read_parquet(R + "data/processed/train/meta.parquet")
    train = J.train_classes(meta)
    onehot = np.eye(J.R)[train["rank_idx"].to_numpy()]
    K, _ = J.kernel_from_heads(meta, train)
    An = build_graph(meta, train)
    W1, W2 = heads()
    res = G.build_opp_resources()
    # Gal4V 重算檢查：pub2 上要和 all8007 檔的 scores_gal4 相同（證明只用 gallery、與 8,007 訓練無關）
    e_p = np.load(R + "runs/b71_pool/emb/eval_b63c_pub2.npz", allow_pickle=True)
    ref = G.load_aligned_scores(R + "runs/a1_humansl/scores_humansl_all8007_pub2.npz", e_p["qids"].astype(str), e_p["cids"].astype(str), "scores_gal4")
    got = gal4v("pub2", e_p)
    print(f"Gal4V 重算 pub2 對 all8007 檔 scores_gal4：最大差 {np.abs(G.zmat(ref) - got).max():.2e}、相關 {np.corrcoef(ref.ravel(), got.ravel())[0, 1]:.6f}", flush=True)
    for split in sys.argv[1:] or ["val", "test"]:
        D = J.load(split)
        e0 = D["emb"]
        e80 = np.load(D["cfg"]["emb"]["b80"], allow_pickle=True)
        e2 = np.load(B80RAW[split], allow_pickle=True)
        for f in ("gal_owner", "gal_black", "gal_hd1", "q_question", "q_black", "q_hd1"):
            assert (e2[f] == e0[f]).all(), (split, f)
        qids, cids = D["qids"], D["cids"]
        n_c, n_q = len(cids), len(qids)
        Pg = (post(e0["opp_gal"], W1) + post(e2["opp_gal"], W2)) / 2
        Pq = (post(e0["opp_q"], W1) + post(e2["opp_q"], W2)) / 2
        al = lambda p: J.aligned(p.format(s=split), qids, cids)  # noqa: E731
        X = dict(ens={k: al(v) for k, v in ENS.items()}, rr10=al(D["cfg"]["rr"]), rf=al(RF), rr131=al(RR131),
                 term1=J.rank_term(e0, K, n_c, n_q, W1, onehot)[0], term2=rank_term_post(Pg, Pq, e0, K, n_c, n_q, onehot),
                 C2=comm_from_post(Pg, Pq, e0["gal_owner"], e0["q_question"], An, n_c, n_q)[0])
        cache = {}
        base = J.run_pipeline(D, build(X, set(MEMBERS)), cache)[0]
        for p, r in zip(J.PS, REF135[split]):
            print(f"   [{split}] 自我檢查 B135 p={p}: {J.val_of(base[p]):.4f}（judge135 為 {r}）", flush=True)
        Sg, ec = grand_S(split, X, e0, e80, qids, cids, res, gal4v(split, e0))
        sup = np.load(R + f"runs/a1_humansl/scores_humansl_sup_tr_{split}.npz", allow_pickle=True)
        assert (sup["question_ids"].astype(str) == qids).all() and (sup["candidate_ids"].astype(str) == cids).all()
        Gca = np.hstack([D["G"], J.l2(ec["fwd_gal"]), J.l2(sup["gal_lda"])])
        Qca = np.hstack([D["Q"], J.l2(ec["fwd_q"]), J.l2(sup["q_lda"])])
        print(f"== {split}（{time.time() - t0:.0f}s）", flush=True)
        variants = [("大合體 std（原 Sinkhorn＋原 LR）", lambda: run_custom(D, Sg, D["G"], D["Q"], cache, False)),
                    ("大合體完整（B1 Sinkhorn＋LR+CA）", lambda: run_custom(D, Sg, Gca, Qca, {}, True))]
        for name, fn in variants:
            cand = fn()
            for p in J.PS:
                d = J.val_of(cand[p]) - J.val_of(base[p])
                sd = J.paired_sd(base[p], cand[p], D["truth"])
                by = "  ".join(f"{k}盤 {J.val_of(cand[p], D['nq'] == k) - J.val_of(base[p], D['nq'] == k):+.4f}" for k in (1, 2, 3, 5))
                print(f"   {split} {name} p={p}: B135 {J.val_of(base[p]):.4f} → {J.val_of(cand[p]):.4f}  差 {d:+.4f}  成對 sd {sd:.4f} | {by}"
                      f"（{time.time() - t0:.0f}s）", flush=True)
    print(f"完成（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
