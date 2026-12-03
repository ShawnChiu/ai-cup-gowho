"""B135 合併包 5 判讀（CPU、只讀）。規則見 autopilot backlog B135（08:46 寫、08:55 補執行細節，任何計算前，不改）。

base = B126：S = F_r + 0.5·sd(F_r)·term（B63c 頭），F_r = mix(ens10, rr10, 0.25) → 兩格 Sinkhorn → 前 5 名 LR。
B135（五個全開）：
  B112＋B113 → ens = mean(B63c_enr, B80_enr, B90)（prep135；兩個只開一個時用 B112 ens_enr_B104／B90J ens_add）
  B110       → rr10 換成 rf（R1＋R2 融合，B94 ens10 前 20 名格子）
  B131       → F = mix(F_r, rr131, 0.125)
  B134       → S = F + 0.5·sd(F)·term_雙頭 + 0.2·sd(F)·C
重排格子都固定在 B94 ens10 前 20 名（B92／B103 的做法）。

    python judge135.py   → 判讀（val、b93test、test）
"""
import math
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, "D:/Project/ai-cup-gowho/runs/b116_rerank_enroll")
sys.path.insert(0, "D:/Project/ai-cup-gowho/runs/b134_oppcomm")
import j126local as J  # noqa: E402
from comm126 import build_graph  # noqa: E402
from comm126b import comm_from_post, heads, post, rank_term_post  # noqa: E402

warnings.filterwarnings("ignore")
R = J.REPO + "runs/"
W_RANK, W_COMM, A2, MAIN = 0.5, 0.2, 0.125, 0.08
MEMBERS = ("B134", "B131", "B110", "B112", "B113")
B80RAW = {"val": R + "b71_pool/emb/eval_b80raw_val.npz", "test": R + "b71_pool/emb/eval_b80raw_test.npz",
          "b93test": R + "b98_lcls/emb/eval_b80raw_b93test.npz"}
ENS = {(False, False): R + "b94_seqonly/ens10_{s}.npz", (True, False): R + "b112_b63cenr/ens_enr_B104_{s}.npz",
       (False, True): R + "b90_judge/ens_add_{s}.npz", (True, True): R + "b135_bundle/ens135_{s}.npz"}
RF, RR131 = R + "b110_rerank2/rf_{s}.npz", R + "b131_ogsrr/rr131_{s}.npz"
REF126 = {"val": (0.8549, 0.8411, 0.8369), "b93test": (0.8469, 0.8275, 0.8300), "test": (0.8428, 0.8321, 0.8303)}
WIRE_VAL = {"B134": 0.8466, "B131": 0.8417}  # out134 val B134 p=0.08、judge131 val a2=0.125 p=0.08


def need(sd):
    return max(0.005, math.ceil(2 * sd * 1000) / 1000)


def build(X, on):
    ens = X["ens"][("B112" in on, "B113" in on)]
    F = J.mix(ens, X["rf"] if "B110" in on else X["rr10"], J.A_RR)
    if "B131" in on:
        F = J.mix(F, X["rr131"], A2)
    sd = F.std()
    if "B134" in on:
        return F + W_RANK * sd * X["term2"] + W_COMM * sd * X["C2"]
    return F + W_RANK * sd * X["term1"]


def main():
    t0 = time.time()
    for s in ("val", "b93test", "test", "pub2", "priv2"):  # 輸入檢查：只看檔案在不在
        for p in [v.format(s=s) for v in ENS.values()] + [RF.format(s=s), RR131.format(s=s)]:
            assert __import__("os").path.exists(p), p
    meta = pd.read_parquet(J.REPO + "data/processed/train/meta.parquet")
    train = J.train_classes(meta)
    onehot = np.eye(J.R)[train["rank_idx"].to_numpy()]
    K, nk = J.kernel_from_heads(meta, train)
    An = build_graph(meta, train)
    W1, W2 = heads()
    print(f"配對核盤數 {nk}；對戰圖 {An.shape[0]} 人（{time.time() - t0:.0f}s）", flush=True)
    summary = {}
    splits = sys.argv[1:] or ["val", "b93test", "test"]  # 09:13 加：val 已在 out135.txt 跑完時可只跑其他集（計算確定、結果相同）
    for split in splits:
        D = J.load(split)
        e = D["emb"]
        e2 = np.load(B80RAW[split], allow_pickle=True)
        for f in ("gal_owner", "gal_black", "gal_hd1", "q_question", "q_black", "q_hd1"):
            assert (e2[f] == e[f]).all(), (split, f)
        n_c, n_q = len(D["cids"]), len(D["qids"])
        Pg = (post(e["opp_gal"], W1) + post(e2["opp_gal"], W2)) / 2
        Pq = (post(e["opp_q"], W1) + post(e2["opp_q"], W2)) / 2
        al = lambda p: J.aligned(p.format(s=split), D["qids"], D["cids"])  # noqa: E731
        X = dict(ens={k: al(v) for k, v in ENS.items()}, rr10=al(D["cfg"]["rr"]), rf=al(RF), rr131=al(RR131),
                 term1=J.rank_term(e, K, n_c, n_q, W1, onehot)[0], term2=rank_term_post(Pg, Pq, e, K, n_c, n_q, onehot),
                 C2=comm_from_post(Pg, Pq, e["gal_owner"], e["q_question"], An, n_c, n_q)[0])
        assert np.abs(build(X, set()) - (D["Fr"] + W_RANK * D["Fr"].std() * X["term1"])).max() < 1e-9
        cache = {}
        base = J.run_pipeline(D, build(X, set()), cache)[0]
        for p, r in zip(J.PS, REF126[split]):
            got = J.val_of(base[p])
            print(f"   [{split}] 自我檢查 全關 p={p}: {got:.4f}（B126 應 {r}）", flush=True)
            assert abs(got - r) <= 1e-4 + 5e-5, "全關沒有重現 B126 → 停"
        if split == "val":
            for m, r in WIRE_VAL.items():
                got = J.val_of(J.run_pipeline(D, build(X, {m}), cache)[0][MAIN])
                print(f"   [val] 接線檢查 只開 {m} p=0.08: {got:.4f}（應 {r}）", flush=True)
                assert abs(got - r) <= 1e-4 + 5e-5, f"只開 {m} 沒有重現單獨判讀 → 停"
        variants = [("B135", set(MEMBERS))] + [(f"拿掉 {m}（描述）", set(MEMBERS) - {m}) for m in MEMBERS]
        print(f"== {split}（{time.time() - t0:.0f}s）", flush=True)
        for name, on in variants:
            cand = J.run_pipeline(D, build(X, on), cache)[0]
            out = {}
            for p in J.PS:
                d = J.val_of(cand[p]) - J.val_of(base[p])
                sd = J.paired_sd(base[p], cand[p], D["truth"])
                out[p] = (d, sd)
                by = "  ".join(f"{k}盤 {J.val_of(cand[p], D['nq'] == k) - J.val_of(base[p], D['nq'] == k):+.4f}" for k in (1, 2, 3, 5))
                print(f"   {split} {name} p={p}: B126 {J.val_of(base[p]):.4f} → {J.val_of(cand[p]):.4f}  差 {d:+.4f}  成對 sd {sd:.4f}"
                      f"  ±2sd [{d - 2 * sd:+.4f}, {d + 2 * sd:+.4f}] | {by}（{time.time() - t0:.0f}s）", flush=True)
            if name == "B135":
                summary[split] = out
                print(f"   ** {split} B135 p=0.08 差 {out[MAIN][0]:+.4f} 門檻 {need(out[MAIN][1]):+.4f}"
                      f"（p=0 {out[0.0][0]:+.4f}、p=0.1 {out[0.1][0]:+.4f}）", flush=True)
    if not {"val", "b93test"} <= set(summary):
        print(f"只跑了 {splits}，結論要和其他輸出合併判讀（{time.time() - t0:.0f}s）")
        return
    dv, sdv = summary["val"][MAIN]
    dt, sdt = summary["b93test"][MAIN]
    b0, b1 = summary["b93test"][0.0][0], summary["b93test"][0.1][0]
    ok_v = dv >= need(sdv)
    ok_t = dt >= need(sdt) and b0 >= 0 and b1 >= 0
    print(f"val p=0.08 差 {dv:+.4f} 門檻 {need(sdv):+.4f} → {'過' if ok_v else '未過'}；"
          f"b93 p=0.08 差 {dt:+.4f} 門檻 {need(sdt):+.4f}、p=0 {b0:+.4f}、p=0.1 {b1:+.4f} → {'過' if ok_t else '未過'}")
    concl = "通過" if ok_v and ok_t else ("方向為正但未確認" if dv > 0 and dt > 0 else "無差異／無效")
    print(f"結論：{concl}（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
