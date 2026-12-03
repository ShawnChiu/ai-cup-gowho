"""B171 S10：照「選點規則」從 val 網格選一點，在 test 打分，存逐題結果給成對 bootstrap。只描述，不改上傳檔。

選點規則（plan.md 事先寫死）：只看 val p=0.08，取最大；同分取列舉順序最前面的
（預設點最先，接著 itertools.product 依 W_C、W_A、A_B、B_PSDA、a、w 的順序）。

三組權重（同一支 grid171.score_matrix、同一個 run_custom＝B1 Sinkhorn＋前 5 名 LR+CA）：
  sel   ：網格選定點（主表）
  b165  ：B165 原樣權重（附表）
  sel_wa0：選定點但 W_A=0（HumanSL 消融）
自我檢查：選定點在 val 重算 p=0.08，必須和網格 tsv 的值相同（6 位小數）。

    python test171.py <val網格.tsv> <out.npz> [--split test] [--ps 0 0.08 0.1] [--allow-partial]
無 OGS 版：pathmap.py map runs/b171/map.json runs/b171/test171.py <noogs_val.tsv> <out.npz>
"""
import argparse
import itertools
import json
import os
import sys
import time

sys.path.insert(0, "D:/Project/ai-cup-gowho/runs/b171")
import grid171 as GR  # noqa: E402  （會設 OMP 執行緒與 CUDA_VISIBLE_DEVICES=-1）

import numpy as np  # noqa: E402

E, J = GR.E, GR.J
KEYS = list(GR.GRID)


def order_keys():
    combos = [dict(GR.DEFAULT)] + [dict(zip(KEYS, v)) for v in itertools.product(*GR.GRID.values())]
    order = {}
    for i, c in enumerate(combos):
        order.setdefault(tuple(f"{c[x]:g}" for x in KEYS), i)
    return order


def select(tsv, allow_partial):
    order = order_keys()
    rows = {}
    with open(tsv, encoding="utf-8") as f:
        head = f.readline().rstrip("\n").split("\t")
        col = head.index("p0.08")
        for line in f:
            v = line.rstrip("\n").split("\t")
            k = tuple(v[:len(KEYS)])
            assert k in order, k
            rows[k] = float(v[col])
    n_all = len(order)
    print(f"網格 {tsv}：{len(rows)}／{n_all} 組", flush=True)
    if not allow_partial:
        assert len(rows) == n_all, "網格還沒跑完"
    best = max(rows, key=lambda k: (rows[k], -order[k]))
    ties = [k for k in rows if rows[k] == rows[best]]
    w = {x: float(s) for x, s in zip(KEYS, best)}
    print(f"選定 {w}  val p=0.08 {rows[best]:.6f}（同分 {len(ties)} 組，取列舉順序 {order[best]}）", flush=True)
    return w, rows[best], len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv")
    ap.add_argument("out")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ps", type=float, nargs="+", default=[0.0, 0.08, 0.1])
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--skip-valcheck", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    sel, sel_val, n_rows = select(args.tsv, args.allow_partial)
    if not args.skip_valcheck:
        D, C, Gca, Qca, _ = GR.components("val")
        out = E.run_custom(D, GR.score_matrix(C, **sel), Gca, Qca, {}, True, ps=[0.08])
        got = J.val_of(out[0.08])
        print(f"[自我檢查] 選定點 val p=0.08 重算 {got:.6f}（網格 {sel_val:.6f}）（{time.time() - t0:.0f}s）", flush=True)
        assert f"{got:.6f}" == f"{sel_val:.6f}"
        del D, C, Gca, Qca, out
    D, C, Gca, Qca, _ = GR.components(args.split)
    print(f"{args.split} 元件備妥（{time.time() - t0:.0f}s）", flush=True)
    cfgs = dict(sel=sel, b165=dict(GR.DEFAULT), sel_wa0=dict(sel, W_A=0.0))
    save = dict(truth=D["truth"], qids=D["qids"], nq=D["nq"], ps=np.array(args.ps),
                meta=json.dumps(dict(tsv=args.tsv, n_rows=n_rows, sel_val=sel_val, split=args.split,
                                     cfgs=cfgs), ensure_ascii=False))
    cache = {}
    for name, w in cfgs.items():
        out = E.run_custom(D, GR.score_matrix(C, **w), Gca, Qca, cache, True, ps=args.ps)
        for p in args.ps:
            save[f"{name}_p{p:g}_tot"], save[f"{name}_p{p:g}_cnt"] = out[p]
        vals = "  ".join(f"p={p:g} {J.val_of(out[p]):.4f}" for p in args.ps)
        print(f"{args.split} {name} {w}: {vals}（{time.time() - t0:.0f}s）", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **save)
    print(f"完成 → {args.out}（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
