"""產生提交檔裡第一輪測試題（pub_、priv_）的 800 列。

做法（B82 → B94，2026-11-21 定案，之後的上傳檔都沿用這 800 列）：
1. 兩個序列成員在官方舊題上的分數：B63c（`runs/moveseq_nextmove_arc12`，未微調）與
   B80_enr（`runs/moveseq_nextmove_hd1` 在該池候選人上微調 300 步）。
2. 兩者平均後對整個矩陣做 z 分數，再縮放到固定的標準差 `--scale-<pool>`。
3. 第 1 名用匈牙利法（假設一題對一位候選人），第 2–5 名照 Sinkhorn 平衡後的分數排
   （`scripts/predict_official.py` 的 `hungarian_top5`）。

縮放常數的由來：研究時的程式是 `gowho.ensemble.combine(cnn, seq, seq_weight=1.0)`，CNN 的權重是 0，
只用 CNN 混合分數的標準差當尺度。這個尺度不影響第 1 名，只影響 Sinkhorn 的有效溫度（第 2–5 名）。
預設值就是當時兩池 CNN 混合分數的標準差；有那 7 個 CNN 成員的 embedding 時，可以用 `--cnn-dir` 重算。

新題（pub2_、priv2_）的列從 `--base-csv` 原樣保留。

    python scripts/final_assembly/build_old_questions.py --base-csv <1,600 列的檔> --out <輸出> [--ref <對照檔>]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gowho.ensemble import Backend, global_z, load_member  # noqa: E402

POOLS = ("pub", "priv")
#: 研究時 CNN 混合分數（兩群組各 0.5）的標準差，`--cnn-dir` 可重算。
SCALE = {"pub": 0.08271114871883146, "priv": 0.08271693399235358}
#: 研究時的 CNN 成員（`runs/b82_oldq/emb_off/<名稱>_<pool>.npz`），只用來重算縮放常數。
CNN_GROUPS = (
    ("emb", "emb_ep16", "emb_ep13"),
    ("emb_old_hd18", "emb_old_color2", "emb_old_lp", "emb_old_sqrt"),
)
CNN_BACKEND = Backend(shrinkage=10.0, hubness=0.5, hubness_k=30)


def hungarian_top5():
    spec = importlib.util.spec_from_file_location(
        "predict_official", ROOT / "scripts/predict_official.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.hungarian_top5


def cnn_scale(cnn_dir: Path, pool: str, qids: np.ndarray, cids: np.ndarray) -> float:
    layout = dict(np.load(cnn_dir / f"emb_{pool}.npz"))

    def member(name: str) -> np.ndarray:
        return load_member(cnn_dir / f"{name}_{pool}.npz", qids, cids, CNN_BACKEND, layout=layout)

    groups = [(0.5, [member(n) for n in names]) for names in CNN_GROUPS]
    return float(sum(w * np.mean(members, axis=0) for w, members in groups).std())


def pool_scores(paths: list[Path], scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref = np.load(paths[0])
    qids, cids = ref["question_ids"].astype(str), ref["candidate_ids"].astype(str)
    seq = [load_member(p, qids, cids) for p in paths]
    mixed = global_z(np.mean(seq, axis=0))
    return mixed * (scale / mixed.std()), qids, cids


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--b63c", default="runs/b82_oldq/b63c_{pool}.npz", help="B63c 分數，{pool} 換成 pub／priv"
    )
    ap.add_argument(
        "--b80",
        default="runs/b82_oldq/b80_enr_{pool}.npz",
        help="B80_enr 分數，{pool} 換成 pub／priv",
    )
    ap.add_argument("--scale-pub", type=float, default=SCALE["pub"])
    ap.add_argument("--scale-priv", type=float, default=SCALE["priv"])
    ap.add_argument(
        "--cnn-dir",
        type=Path,
        default=None,
        help="有 CNN embedding 時，從它重算縮放常數（覆蓋 --scale-*）",
    )
    ap.add_argument("--base-csv", type=Path, required=True, help="1,600 列的檔，新題列原樣保留")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--ref", type=Path, default=None, help="和這個檔的舊題列逐格比對，不同就結束碼 1"
    )
    args = ap.parse_args()

    top5 = hungarian_top5()
    sub = pd.read_csv(args.base_csv, dtype=str).set_index("question_id")
    cols = list(sub.columns)
    scales = {"pub": args.scale_pub, "priv": args.scale_priv}
    for pool in POOLS:
        paths = [Path(args.b63c.format(pool=pool)), Path(args.b80.format(pool=pool))]
        if args.cnn_dir is not None:
            ref = np.load(paths[0])
            scales[pool] = cnn_scale(
                args.cnn_dir,
                pool,
                ref["question_ids"].astype(str),
                ref["candidate_ids"].astype(str),
            )
        scores, qids, cids = pool_scores(paths, scales[pool])
        order = cids[top5(scores)]
        if len(set(order[:, 0])) != len(qids):
            raise SystemExit(f"{pool}: 第 1 名不是一對一")
        sub.loc[qids, cols] = order
        print(f"{pool}_：{len(qids)} 題 × {len(cids)} 人，縮放 {scales[pool]!r}")
    if not (sub.nunique(axis=1) == len(cols)).all():
        raise SystemExit("有列的前 5 名重複")
    sub.reset_index().to_csv(args.out, index=False)
    print(f"寫入 {args.out}（{len(sub)} 列）")

    if args.ref is not None:
        ref = pd.read_csv(args.ref, dtype=str).set_index("question_id")
        old = [q for q in sub.index if q.startswith(("pub_", "priv_"))]
        same = (sub.loc[old, cols].to_numpy() == ref.loc[old, cols].to_numpy()).all(axis=1)
        print(f"舊題列和 {args.ref.name} 相同：{same.sum()}／{len(old)}")
        if not same.all():
            sys.exit(1)


if __name__ == "__main__":
    main()
