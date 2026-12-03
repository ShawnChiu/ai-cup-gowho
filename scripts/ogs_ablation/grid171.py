"""B171 S10：大合體權重網格（D6），兩個流程用同一支程式。只描述，不改上傳檔。

和 eval165.grand_S 相同的配方，只是把 W_C、A_RR(a)、A_B、社群 w、W_A、B_PSDA 開成參數：
  ens_c = mix_ens_preserve_scale(ens135, mfa_enr, W_C)
  F = mix(ens_c, rf, a) → mix(F, rr131, 0.125) → mix_rerank(F, dualrr, A_B)
  S = F + 0.5·sd(F)·r3 + w·sd(F)·c3
  S = S + W_A·sd(S)·glda       （glda = z(0.6 z(humansl lda) + 0.4 z(gal4v))）
  S = mix_rerank(S, psda, B_PSDA)
→ B1 Sinkhorn → 前 5 名 LR+CA（eval165.run_custom，b1=True）。
LR 的結果只取決於 (題目, 前 5 名集合) 與 Gca／Qca 特徵，網格內共用快取。

    python grid171.py <out.tsv> <split> [--ps 0.08] [--limit N] [--selfcheck]
無 OGS 版：pathmap.py map runs/b171/map.json runs/b171/grid171.py <out.tsv> <split> …
--selfcheck：預設權重算出的 S 必須和 eval165.grand_S 逐位相同。
"""
import argparse
import itertools
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np  # noqa: E402

sys.path.insert(0, "D:/Project/ai-cup-gowho/runs/b165_grand135")
import eval165 as E  # noqa: E402

G, J = E.G, E.J
GRID = dict(W_C=(0.45, 0.65, 0.85), W_A=(0.0, 0.07, 0.14, 0.21), A_B=(0.0, 0.04, 0.08),
            B_PSDA=(0.0, 0.04, 0.08), a=(0.125, 0.25, 0.5), w=(0.1, 0.2, 0.3))
DEFAULT = dict(W_C=E.W_C, W_A=E.W_A, A_B=E.A_B, B_PSDA=E.B_PSDA, a=J.A_RR, w=0.2)


def components(split):
    D = J.load(split)
    e0 = D["emb"]
    e80 = np.load(D["cfg"]["emb"]["b80"], allow_pickle=True)
    qids, cids = D["qids"], D["cids"]
    al = lambda p: J.aligned(p.format(s=split), qids, cids)  # noqa: E731
    res = G.build_opp_resources()
    C = dict(ens=al(E.ENS[(True, True)]), rf=al(E.RF), rr131=al(E.RR131),
             mfa=G.load_aligned_scores(E.CV1 + f"scores_{split}_enr.npz", qids, cids),
             dualrr=G.load_aligned_scores(E.R + f"runs/b160_dualrerank_25k/dualrr_{split}.npz", qids, cids))
    C["r3"], C["c3"], _ = G.compute_rank_and_comm(split, ["b63c", "b80raw", "mfav1"], qids, cids, res)
    sc_glda6 = G.load_aligned_scores(E.R + f"runs/a1_humansl/scores_humansl_sup_tr_{split}.npz", qids, cids, "scores_lda")
    C["glda"] = G.zmat(0.6 * G.zmat(sc_glda6) + 0.4 * G.zmat(E.gal4v(split, e0)))
    ec = dict(np.load(E.CV1 + f"eval_mfa_{split}_enr.npz", allow_pickle=True))
    E.same_games(ec, e0, "planC_enr")
    p1, p2, p3 = (G.psda_col_shrunk_em(dict(x)) for x in (dict(e0), dict(e80), ec))
    C["psda"] = (p1 / p1.std() + p2 / p2.std() + 2.0 * p3 / p3.std()) / 4.0
    sup = np.load(E.R + f"runs/a1_humansl/scores_humansl_sup_tr_{split}.npz", allow_pickle=True)
    assert (sup["question_ids"].astype(str) == qids).all() and (sup["candidate_ids"].astype(str) == cids).all()
    Gca = np.hstack([D["G"], J.l2(ec["fwd_gal"]), J.l2(sup["gal_lda"])])
    Qca = np.hstack([D["Q"], J.l2(ec["fwd_q"]), J.l2(sup["q_lda"])])
    return D, C, Gca, Qca, (e0, e80, res)


def score_matrix(C, W_C, W_A, A_B, B_PSDA, a, w):
    ens_c = G.mix_ens_preserve_scale(C["ens"], C["mfa"], W_C)
    F = J.mix(ens_c, C["rf"], a)
    F = J.mix(F, C["rr131"], 0.125)
    F = E.mix_rerank(F, C["dualrr"], A_B)
    S = F + 0.5 * F.std() * C["r3"] + w * F.std() * C["c3"]
    S = S + W_A * S.std() * C["glda"]
    return E.mix_rerank(S, C["psda"], B_PSDA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("split")
    ap.add_argument("--ps", type=float, nargs="+", default=[0.08])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    D, C, Gca, Qca, (e0, e80, res) = components(args.split)
    print(f"元件備妥（{time.time() - t0:.0f}s）", flush=True)
    if args.selfcheck:
        X = dict(ens={(True, True): C["ens"]}, rf=C["rf"], rr131=C["rr131"])
        ref, _ = E.grand_S(args.split, X, e0, e80, D["qids"], D["cids"], res, E.gal4v(args.split, e0))
        d = np.abs(score_matrix(C, **DEFAULT) - ref).max()
        print(f"[健全性] 預設權重 S 對 eval165.grand_S 最大差 {d:.2e}", flush=True)
        assert d == 0.0
    keys = list(GRID)
    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = {tuple(line.split("\t")[:len(keys)]) for line in f.read().splitlines()[1:]}
    else:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\t".join(keys + [f"p{p}" for p in args.ps] + ["sec"]) + "\n")
    combos = [dict(DEFAULT)] + [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    cache, n = {}, 0
    for c in combos:
        k = tuple(f"{c[x]:g}" for x in keys)
        if k in done:
            continue
        t1 = time.time()
        out = E.run_custom(D, score_matrix(C, **c), Gca, Qca, cache, True, ps=args.ps)
        vals = [f"{J.val_of(out[p]):.6f}" for p in args.ps]
        with open(args.out, "a", encoding="utf-8") as f:
            f.write("\t".join(list(k) + vals + [f"{time.time() - t1:.1f}"]) + "\n")
        done.add(k)
        n += 1
        print(f"{dict(zip(keys, k))} → {vals}（{time.time() - t1:.1f}s，LR 快取 {len(cache)}）", flush=True)
        if args.limit and n >= args.limit:
            break
    print(f"完成 {n} 組（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
