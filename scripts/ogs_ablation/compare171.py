"""B171 S10：有／無 OGS 兩個流程在 test 的主表、附表與 HumanSL 消融（只描述）。

差值＝有 OGS − 無 OGS；±2sd 用玩家層級成對 bootstrap（j126local.paired_sd，B=2000、seed 123）。
區間含 0 就寫「無差異」。HumanSL 消融＝同一流程內 sel − sel_wa0。

    python compare171.py <ogs.npz> <noogs.npz> > out.txt
"""
import json
import sys

import numpy as np

sys.path.insert(0, "D:/Project/ai-cup-gowho/runs/b116_rerank_enroll")
import j126local as J  # noqa: E402


def tc(z, name, p):
    return z[f"{name}_p{p:g}_tot"], z[f"{name}_p{p:g}_cnt"]


def line(label, a, b, truth):
    d = J.val_of(a) - J.val_of(b)
    sd = J.paired_sd(b, a, truth)
    lo, hi = d - 2 * sd, d + 2 * sd
    verdict = "無差異" if lo <= 0 <= hi else ("有 OGS 較高" if d > 0 else "無 OGS 較高")
    return f"{label}: {J.val_of(a):.4f} vs {J.val_of(b):.4f}  差 {d:+.4f}  sd {sd:.4f}  ±2sd [{lo:+.4f}, {hi:+.4f}]  {verdict}"


def main():
    zo, zn = (np.load(f, allow_pickle=True) for f in sys.argv[1:3])
    assert (zo["qids"] == zn["qids"]).all() and (zo["truth"] == zn["truth"]).all() and (zo["ps"] == zn["ps"]).all()
    truth, ps = zo["truth"], zo["ps"]
    for tag, z in (("有 OGS", zo), ("無 OGS", zn)):
        m = json.loads(str(z["meta"]))
        print(f"{tag}：{m['tsv']}（{m['n_rows']} 組）選定 {m['cfgs']['sel']}，val p=0.08 {m['sel_val']:.6f}")
    for name, title in (("sel", "主表（各自在 val 重調）"), ("b165", "附表（B165 原樣權重）")):
        print(f"== {title}：有 OGS vs 無 OGS（test）")
        for p in ps:
            a, b = tc(zo, name, p), tc(zn, name, p)
            assert (a[1] == b[1]).all()
            print("  " + line(f"p={p:g}", a, b, truth))
    print("== HumanSL 消融（同流程內：選定點 vs W_A=0；計畫只要求報有 OGS 流程）")
    for tag, z in (("有 OGS", zo), ("無 OGS", zn)):
        for p in ps:
            print("  " + line(f"{tag} p={p:g}", tc(z, "sel", p), tc(z, "sel_wa0", p), truth).replace("有 OGS 較高", "W_A 較高").replace("無 OGS 較高", "W_A=0 較高"))


if __name__ == "__main__":
    main()
