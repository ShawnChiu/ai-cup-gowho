"""B171：把 eval165 trace 到的每個讀檔，照 map.json 算出改寫後的路徑，列出「改寫／原樣／會報錯」與目標檔是否已存在。
    python runs/b171/check_map.py runs/b171/map.json runs/b171/eval165_paths_val.tsv [...]"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pathmap import Hook

h = Hook("map", sys.argv[1])
bad = 0
seen = set()
for tsv in sys.argv[2:]:
    for line in open(tsv, encoding="utf-8"):
        p, kind, _ = line.rstrip("\n").split("\t")
        if p in seen:
            continue
        seen.add(p)
        try:
            q = h(p, "open:rb" if kind.startswith("open:r") else kind)
        except RuntimeError as e:
            bad += 1
            print("ERR ", p)
            continue
        tag = "MAP " if q != p else "KEEP"
        print(tag, "ok " if os.path.exists(q) else "缺 ", p if q == p else f"{p} -> {q}")
print("報錯", bad)
