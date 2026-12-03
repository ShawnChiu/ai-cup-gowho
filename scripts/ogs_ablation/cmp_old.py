"""B171 S11：兩個提交檔的舊題列（pub_、priv_）比較，只描述。

印出每池第 1 名相同的比例、前 5 名集合相同的比例。不讀任何答案。

    python runs/b171/cmp_old.py <新檔> <對照檔>
"""

import sys

import pandas as pd

a = pd.read_csv(sys.argv[1], dtype=str).set_index("question_id")
b = pd.read_csv(sys.argv[2], dtype=str).set_index("question_id")
cols = list(a.columns)
assert cols == list(b.columns), (cols, list(b.columns))
for pool in ("pub_", "priv_"):
    q = sorted(x for x in a.index if x.startswith(pool))
    assert len(q) == 400 and set(q) <= set(b.index), (pool, len(q))
    top1 = (a.loc[q, cols[0]] == b.loc[q, cols[0]]).mean()
    sets = [set(a.loc[x, cols]) == set(b.loc[x, cols]) for x in q]
    print(f"{pool}：{len(q)} 題，第 1 名相同 {top1:.4f}，前 5 名集合相同 {sum(sets) / len(q):.4f}")
