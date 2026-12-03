"""B171（autopilot state/plan.md S0 (2)／S6 前置）：由成員分數重建四種序列混合（v2 big val／test）。

都是 combine(CNN 三成員, 序列成員, seq_weight=1.0)（照 runs/b135_bundle/prep135.py 的 local()）：
  b94_seqonly/ens10_<s>        = mean(B63c, B80_enr)
  b112_b63cenr/ens_enr_B104_<s> = mean(B63c_enr, B80_enr)
  b90_judge/ens_add_<s>        = mean(B63c, B80_enr, B90)
  b135_bundle/ens135_<s>       = mean(B63c_enr, B80_enr, B90)
seq_weight=1.0 時 CNN 只決定最後的尺度（std），不進排序；CNN 沒有用 OGS，兩個流程共用同一組 CNN 檔。

用法：
  python runs/b171/seqmix.py --self
      用有 OGS 的原成員重算，四種都必須和原檔最大差 < 1e-5。
  python runs/b171/seqmix.py --out runs/b171/pipe [--only ens10]
      無 OGS 版，成員取 runs/b171/ 底下 chain_1／S7 的輸出（見 NOOGS）；輸出 <out>/<原目錄>/<原檔名>。
      --only ens10：只做 B94 ens10（S6 的 B78'／B110' 打分只需要它，S7 的 B63c_enr 還沒出來時用）。
"""
import argparse
from pathlib import Path

import numpy as np

from gowho.ensemble import Backend, combine, load_member

R = Path("D:/Project/ai-cup-gowho")
CN = ("emb", "emb_ep16", "emb_ep13")
MIXES = {  # 名稱 → (原目錄, 原檔名樣板, 成員)
    "ens10": ("b94_seqonly", "ens10_{s}.npz", ("b63c", "b80_enr")),
    "ens_enr": ("b112_b63cenr", "ens_enr_B104_{s}.npz", ("b63c_enr", "b80_enr")),
    "ens_add": ("b90_judge", "ens_add_{s}.npz", ("b63c", "b80_enr", "b90")),
    "ens135": ("b135_bundle", "ens135_{s}.npz", ("b63c_enr", "b80_enr", "b90")),
}


def orig(s):
    sfx = "scores_v2big.npz" if s == "val" else "scores_v2big_test.npz"
    return {"b63c": f"runs/moveseq_nextmove_arc12/{sfx}", "b80_enr": f"runs/b80_hd1_{s}_s300/{sfx}",
            "b63c_enr": f"runs/b112_b63cenr/scores_{s}.npz", "b90": f"runs/moveseq_b90_wpool/{sfx}"}


def noogs(s, src="runs/b171"):
    return {"b63c": f"{src}/b63c/scores_{s}.npz", "b80_enr": f"{src}/b80_{s}_s300/scores_{s}.npz",
            "b63c_enr": f"{src}/b112_{s}_s300/scores_{s}.npz", "b90": f"{src}/b90/scores_{s}.npz"}


def cnn_paths(s):
    if s == "val":
        return [R / f"runs/seq_proto/emb/{n}_local.npz" for n in CN]
    return [R / f"runs/b2_noise/emb_test/{n}_test.npz" for n in CN]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--only", nargs="*", default=list(MIXES))
    ap.add_argument("--src", default="runs/b171", help="無 OGS 成員的根目錄（試跑用 runs/b171_dry）")
    a = ap.parse_args()
    for s in ("val", "test"):
        first = dict(np.load(cnn_paths(s)[0]))
        qids, cids = first["qids"].astype(str), first["cids"].astype(str)
        L = lambda p: load_member(p, qids, cids, Backend(), layout=first)
        cnn = [(1.0, [L(p) for p in cnn_paths(s)])]
        paths = orig(s) if a.self else noogs(s, a.src)
        need = sorted({m for k in a.only for m in MIXES[k][2]})
        mem = {m: L(R / paths[m]) for m in need}
        for k in a.only:
            d0, tpl, members = MIXES[k]
            E = combine(cnn, [mem[m] for m in members], 1.0)
            if a.self:
                ref = np.load(R / "runs" / d0 / tpl.format(s=s))
                assert (ref["question_ids"].astype(str) == qids).all() and (ref["candidate_ids"].astype(str) == cids).all()
                d = np.abs(E - ref["scores"]).max()
                print(f"{s} {k}: 對 runs/{d0}/{tpl.format(s=s)} 最大差 {d:.2e}", flush=True)
                assert d < 1e-5, f"{s} {k}: self check 不符"
            else:
                out = R / a.out / d0
                out.mkdir(parents=True, exist_ok=True)
                np.savez(out / tpl.format(s=s), scores=E, question_ids=qids, candidate_ids=cids)
                print(f"{s} {k}: 寫入 {out / tpl.format(s=s)}（成員 {', '.join(paths[m] for m in members)}）", flush=True)


if __name__ == "__main__":
    main()
