"""B171 S10：逐段表（只描述）。定義見 state/plan.md S10「逐段表定義」，事先寫死：

四段同一個後處理（B1 Sinkhorn＋前 5 名 LR+CA，和大合體相同），各段只差分數矩陣；a、w 與其他權重用該流程 val 網格的選定點：
  段 1 序列混合     S = ens135
  段 2 ＋重排器     S = mix(mix(ens135, rf, a), rr131, 0.125)
  段 3 ＋段位與社群 S = 段 2 + 0.5·sd·r3 + w·sd·c3   （r3／c3 用 grid171 的版本，配對頭含 mfav1）
  段 4 ＋大合體     S = grid171.score_matrix(選定點)
注意：LR+CA 特徵含 MFA 與 HumanSL embedding，段 1–3 在後處理已間接用到這兩家。
自我檢查：段 4 的 test 必須等於 test171 的 sel（--ref <test171 的 out.npz>）。

    python stages171.py <val網格.tsv> <out.txt> --ref <test171.npz> [--allow-partial] [--splits val test]
無 OGS 版：pathmap.py map runs/b171/map.json runs/b171/stages171.py …
"""
import argparse
import json
import sys
import time

sys.path.insert(0, "D:/Project/ai-cup-gowho/runs/b171")
import grid171 as GR  # noqa: E402
import test171 as T  # noqa: E402

import numpy as np  # noqa: E402

E, J = GR.E, GR.J
PS = {"val": [0.08], "test": [0.0, 0.08, 0.1]}


def stages(C, w):
    s1 = C["ens"]
    s2 = J.mix(J.mix(s1, C["rf"], w["a"]), C["rr131"], 0.125)
    sd = s2.std()
    s3 = s2 + 0.5 * sd * C["r3"] + w["w"] * sd * C["c3"]
    s4 = GR.score_matrix(C, **w)
    return [("段 1 序列混合", s1), ("段 2 ＋重排器", s2), ("段 3 ＋段位與社群", s3), ("段 4 ＋大合體", s4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv")
    ap.add_argument("out")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    sel, sel_val, _ = T.select(args.tsv, args.allow_partial)
    ref = np.load(args.ref, allow_pickle=True)
    ref_sel = json.loads(str(ref["meta"]))["cfgs"]["sel"]
    assert ref_sel == sel, f"選定點和 --ref 不同（網格還在長？）：{sel} vs {ref_sel}"
    lines = [f"網格 {args.tsv} 選定 {sel}（val p=0.08 {sel_val:.6f}）"]
    for split in args.splits:
        D, C, Gca, Qca, _ = GR.components(split)
        cache, prev = {}, None
        for name, S in stages(C, sel):
            out = E.run_custom(D, S, Gca, Qca, cache, True, ps=PS[split])
            vals = {p: J.val_of(out[p]) for p in PS[split]}
            diff = "" if prev is None else "  差 " + "  ".join(f"{vals[p] - prev[p]:+.4f}" for p in PS[split])
            lines.append(f"{split} {name}: " + "  ".join(f"p={p:g} {vals[p]:.4f}" for p in PS[split]) + diff)
            print(lines[-1] + f"（{time.time() - t0:.0f}s）", flush=True)
            prev = vals
        if split == "val":
            got = f"{prev[0.08]:.6f}"
            assert got == f"{sel_val:.6f}", (got, sel_val)
            lines.append(f"[自我檢查] val 段 4 = 網格選定值 {got}")
        if split == "test":
            assert (ref["qids"] == D["qids"]).all()
            for p in PS[split]:
                r = J.val_of((ref[f"sel_p{p:g}_tot"], ref[f"sel_p{p:g}_cnt"]))
                assert abs(r - prev[p]) < 1e-12, (p, r, prev[p])
            lines.append("[自我檢查] test 段 4 = test171 sel（三個 p）")
        print(lines[-1], flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"完成 → {args.out}（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
