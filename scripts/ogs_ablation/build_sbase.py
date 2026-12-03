"""B171 S9b 前置：重建雙流重排器打分用的候選池 sbase_{val,test}.npz（＝B135 混合＋rr10＋段位＋社群，Split152.S_base）。

原檔由 runs/b160_dualrerank/build_cand_pools.py 的 main() 前半產生（ROOT 寫死筆電路徑，這裡改用 GOWHO_ROOT 指到桌機）。
    python runs/b171/build_sbase.py <輸出目錄> [--ref]
        --ref：和 runs/b135_bundle/sbase_<s>.npz 比對最大差（有 OGS 版用原路徑跑時的自我檢查）。
無 OGS 版：python runs/b171/pathmap.py map runs/b171/map.json runs/b171/build_sbase.py runs/b171/pipe/b135_bundle
"""
import os
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
os.environ.setdefault("GOWHO_ROOT", str(PROJ))
sys.path.insert(0, str(PROJ / "scripts/grand_eval"))

import numpy as np  # noqa: E402

from common152 import Split152, build_opponent_graph  # noqa: E402


def main():
    out_dir = Path(sys.argv[1])
    ref = "--ref" in sys.argv[2:]
    out_dir.mkdir(parents=True, exist_ok=True)
    graph = build_opponent_graph()
    for name in ("val", "test"):
        sp = Split152(name, graph=graph)
        S = sp.S_base.astype(np.float32)
        np.savez(out_dir / f"sbase_{name}.npz", scores=S, question_ids=sp.qids, candidate_ids=sp.cids)
        top20 = np.argsort(-sp.ens135, axis=1)[:, :20]
        top30 = np.argsort(-sp.S_base, axis=1)[:, :30]
        inu = np.mean([t in (set(a.tolist()) | set(b.tolist())) for t, a, b in zip(sp.truth, top20, top30)])
        in20 = np.mean([t in a for t, a in zip(sp.truth, top20)])
        print(f"{name}: shape={S.shape} comm_cov={sp.comm_cov:.3f} truth in ens135@20={in20:.4f} in union={inu:.4f}", flush=True)
        if ref:
            r = np.load(PROJ / f"runs/b135_bundle/sbase_{name}.npz")
            assert (r["question_ids"].astype(str) == sp.qids.astype(str)).all()
            assert (r["candidate_ids"].astype(str) == sp.cids.astype(str)).all()
            print(f"[健全性] {name} sbase 對原檔最大差 {np.abs(r['scores'] - S).max():.3g}", flush=True)


if __name__ == "__main__":
    main()
