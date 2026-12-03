"""B171 S15：有 OGS 流程（網格選定點）在 test p=0.08 的分組平均與成功／失敗例子。只描述。

定義（gowho-autopilot state/plan.md S15，算之前寫）：
- 每題分數＝tot／cnt（40 組抽樣裡的平均得分）；cnt=0 的題排除。
- 分組：題目盤數（1／2／3／5）、正解玩家的等級（10 檔）。
- 例子：成功＝分數 1.0、失敗＝分數 0；1 盤與 5 盤兩組各取 question id 字典序最前面的成功、失敗各一題。
- 正解排第幾＝各組 Sinkhorn 後機率（LR 之前、完整 600 人）裡正解的名次，取中位數。
- 第 1 名是誰＝各組最終排序第 1 名出現最多次的候選人（同次數取 index 小的）。
自我檢查：逐題 tot／cnt 和 runs/b171/test/ogs.npz 的 sel_p0.08 完全相同。

    python runs/b171/s15_ogs.py
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, "D:/Project/ai-cup-gowho/runs/b171")
import grid171 as GR  # noqa: E402  （會設 OMP 執行緒與 CUDA_VISIBLE_DEVICES=-1）

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

E, J, G = GR.E, GR.J, GR.G
R = "D:/Project/ai-cup-gowho/"
OUT = R + "runs/b171/s15/"
P = 0.08


def main():
    t0 = time.time()
    ref = np.load(R + "runs/b171/test/ogs.npz")
    sel = json.loads(str(ref["meta"]))["cfgs"]["sel"]
    D, C, Gca, Qca, _ = GR.components("test")
    S = GR.score_matrix(C, **sel)
    truth, nq, qids, cids = D["truth"], D["nq"], D["qids"], D["cids"]
    assert (qids == ref["qids"]).all() and (truth == ref["truth"]).all()
    print(f"元件備妥（{time.time() - t0:.0f}s）", flush=True)

    # 照 eval165.run_custom（b1=True）複製，多記錄正解在 P 的名次與最終第 1 名
    subs = D["subs"][P]
    posts, keys = [], set()
    truth_rank = [[] for _ in truth]
    for s in subs:
        Pm = G.sinkhorn_bucket_two_slot(S[s], nq[s], t=0.03, lam=5.0, iters=300, use_slack=True, bucket_cap=True)[0]
        full = np.argsort(-Pm, 1, kind="stable")
        for row, i in enumerate(s):
            truth_rank[i].append(int(np.where(full[row] == truth[i])[0][0]) + 1)
        t5 = full[:, :5]
        posts.append((t5, np.take_along_axis(Pm, t5, 1)))
        keys |= {(i, tuple(sorted(c))) for i, c in zip(s, t5)}
    cache = {}
    J.local_sets(dict(D, G=Gca, Q=Qca), keys, cache)
    tot, cnt = np.zeros(len(truth)), np.zeros(len(truth))
    top1 = [[] for _ in truth]
    for s, (t5, P5) in zip(subs, posts):
        g = np.array([[cache[(i, tuple(sorted(c)))][k] for k in c] for i, c in zip(s, t5)])
        order = np.take_along_axis(t5, np.argsort(-(J.z5(P5) + J.A_LR * J.z5(g)), 1, kind="stable"), 1)
        np.add.at(tot, s, ((order == truth[s][:, None]) * E.RANK_POINTS).sum(1))
        np.add.at(cnt, s, 1)
        for row, i in enumerate(s):
            top1[i].append(int(order[row, 0]))
    assert (tot == ref[f"sel_p{P:g}_tot"]).all() and (cnt == ref[f"sel_p{P:g}_cnt"]).all()
    print(f"[自我檢查] 逐題 tot／cnt 和 ogs.npz sel_p0.08 完全相同（{time.time() - t0:.0f}s）", flush=True)

    meta = pd.read_parquet(R + "data/processed/train/meta.parquet", columns=["player_id", "rank", "rank_idx"])
    prank = meta.drop_duplicates("player_id").set_index("player_id")
    order_ranks = prank.drop_duplicates("rank_idx").sort_values("rank_idx")["rank"].tolist()
    cand_rank = prank.loc[cids, "rank"].to_numpy()
    q = pd.read_csv(R + "data/interim/v2/eval_v2_big/test/questions.csv").set_index("question_id").loc[qids]

    ok = cnt > 0
    score = np.where(ok, tot / np.maximum(cnt, 1), np.nan)
    df = pd.DataFrame(dict(qid=qids, nq=nq, rank=cand_rank[truth], score=score, cnt=cnt))
    df = df[ok]
    os.makedirs(OUT, exist_ok=True)
    rows = [("盤數", str(k), len(v), v.score.mean()) for k, v in df.groupby("nq")]
    rows += [("等級", r, len(df[df["rank"] == r]), df[df["rank"] == r].score.mean()) for r in order_ranks]
    with open(OUT + "groups.tsv", "w", encoding="utf-8") as f:
        f.write(f"# test p=0.08，有 OGS 流程網格選定點；排除 cnt=0 的題 {int((~ok).sum())} 題；全體平均 {df.score.mean():.4f}（n={len(df)}）\n")
        f.write("group\tvalue\tn\tmean_score\n")
        for g_, v, n, m in rows:
            f.write(f"{g_}\t{v}\t{n}\t{m:.4f}\n")

    lines = []
    for k in (1, 5):
        for kind, target in (("成功", 1.0), ("失敗", 0.0)):
            pick = df[(df.nq == k) & (df.score == target)].sort_values("qid")
            n_pool = len(pick)
            r = pick.iloc[0]
            i = int(np.where(qids == r.qid)[0][0])
            hd = [re.search(r"HD\[(\d+)\]", q.loc[r.qid, f"sgf_{j}"]).group(1) for j in range(1, k + 1)]
            col = [q.loc[r.qid, f"color_{j}"] for j in range(1, k + 1)]
            vals, counts = np.unique(top1[i], return_counts=True)
            best = int(vals[np.argmax(counts)])
            lines.append(
                f"{k} 盤・{kind}（同類 {n_pool} 題，取字典序第一）：{r.qid}；執色 {'/'.join(col)}；讓子 HD {'/'.join(hd)}；"
                f"正解等級 {cand_rank[truth[i]]}；抽到 {int(cnt[i])} 組，平均得分 {score[i]:.4f}；"
                f"正解在 Sinkhorn 後的名次中位數 {np.median(truth_rank[i]):g}（範圍 {min(truth_rank[i])}–{max(truth_rank[i])}）；"
                f"最終第 1 名最常是 index {best}（{counts.max()}／{int(cnt[i])} 組），等級 {cand_rank[best]}，"
                f"{'就是正解' if best == truth[i] else ('和正解同等級' if cand_rank[best] == cand_rank[truth[i]] else '和正解不同等級')}")
    with open(OUT + "examples.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(open(OUT + "groups.tsv", encoding="utf-8").read())
    print("\n".join(lines))
    print(f"完成（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
