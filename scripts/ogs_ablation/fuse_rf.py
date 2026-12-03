"""B171 S6 尾端（CPU）：B110 的重排融合檔 rf_<s>.npz ＝ (z(R1) + z(R2)) / 2（照 runs/b110_rerank2/judge110.py:80-86）。
R1＝B78（rerank_b63c）在 B94 ens10 前 20 名的分數（rr10），R2＝B110（rerank_b80）在同一個 ens10 前 20 名的分數。

  python runs/b171/fuse_rf.py --self
      原檔 runs/b94_seqonly/rr10_<s>.npz、runs/rerank_b80/rr_B104_<s>.npz → 必須重現 runs/b110_rerank2/rf_<s>.npz（最大差 < 1e-6）
  python runs/b171/fuse_rf.py --r1 runs/b171/pipe/b94_seqonly/rr10_{s}.npz --r2 runs/b171/rr110/rr_{s}.npz \
      --out runs/b171/pipe/b110_rerank2/rf_{s}.npz
"""
import argparse
from pathlib import Path

import numpy as np

R = Path("D:/Project/ai-cup-gowho")


def z(r):
    m = np.isfinite(r); r = r.astype(np.float64); return np.where(m, (r - r[m].mean()) / r[m].std(), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self", action="store_true")
    ap.add_argument("--r1"); ap.add_argument("--r2"); ap.add_argument("--out")
    a = ap.parse_args()
    if a.self:
        a.r1, a.r2 = "runs/b94_seqonly/rr10_{s}.npz", "runs/rerank_b80/rr_B104_{s}.npz"
    for s in ("val", "test"):
        d1, d2 = np.load(R / a.r1.format(s=s)), np.load(R / a.r2.format(s=s))
        q, c = d1["question_ids"].astype(str), d1["candidate_ids"].astype(str)
        assert (d2["question_ids"].astype(str) == q).all() and (d2["candidate_ids"].astype(str) == c).all(), f"{s}：R1、R2 題目或候選順序不同"
        R1, R2 = d1["scores"], d2["scores"]
        assert (np.isfinite(R1) == np.isfinite(R2)).all(), f"{s}：R1、R2 打分的候選不同"
        F = ((z(R1) + z(R2)) / 2).astype(np.float32)
        if a.self:
            ref = np.load(R / f"runs/b110_rerank2/rf_{s}.npz")
            assert (ref["question_ids"].astype(str) == q).all() and (ref["candidate_ids"].astype(str) == c).all()
            m = np.isfinite(ref["scores"])
            assert (m == np.isfinite(F)).all()
            d = np.abs(F[m] - ref["scores"][m]).max()
            print(f"{s}: 對 runs/b110_rerank2/rf_{s}.npz 最大差 {d:.2e}", flush=True)
            assert d < 1e-6, f"{s}: self check 不符"
        else:
            out = R / a.out.format(s=s)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, scores=F, question_ids=q, candidate_ids=c)
            print(f"{s}: 寫入 {out}", flush=True)


if __name__ == "__main__":
    main()
