"""把官方測試題整理成評分集目錄格式，給 moveseq-eval／moveseq-train／出檔程式讀。

輸出：
- `data/interim/official1/{pub,priv}/`：原測試集（題號 `pub_`、`priv_`）
- `data/interim/official2/{pub2,priv2}/`：新增測試集（題號 `pub2_`、`priv2_`）

每個資料夾的 `questions.csv`、`candidates.csv` 是官方檔原樣複製；`answers.csv` 只是佔位
（每題都填排序後的第一位候選人），讓 moveseq-eval 能跑，任何分數都不拿它評。

    python scripts/final_assembly/prep_official.py
    python scripts/final_assembly/prep_official.py --tests <官方測試包的 tests 資料夾>
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

# (輸出子目錄, 題組) -> (官方題目檔, 官方候選人檔)
FILES = {
    ("official1", "pub"): (
        "player_identification_test_public.csv",
        "player_identification_candidates_public.csv",
    ),
    ("official1", "priv"): (
        "player_identification_test_private.csv",
        "player_identification_candidates_private.csv",
    ),
    ("official2", "pub2"): (
        "player_identification_test2_public.csv",
        "player_identification_candidates2_public.csv",
    ),
    ("official2", "priv2"): (
        "player_identification_test2_private.csv",
        "player_identification_candidates2_private.csv",
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tests", type=Path, default=Path("data/raw_tests_20261108_extract/tests"))
    ap.add_argument("--out", type=Path, default=Path("data/interim"))
    args = ap.parse_args()
    for (sub, tag), (questions, candidates) in FILES.items():
        d = args.out / sub / tag
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.tests / questions, d / "questions.csv")
        shutil.copyfile(args.tests / candidates, d / "candidates.csv")
        first = sorted(
            pd.read_csv(d / "candidates.csv", usecols=["player_id"])["player_id"]
            .astype(str)
            .unique()
        )[0]
        qids = pd.read_csv(d / "questions.csv", usecols=["question_id"])["question_id"]
        pd.DataFrame({"question_id": qids, "player_id": first}).to_csv(
            d / "answers.csv", index=False
        )
        print(f"{tag}: {qids.nunique()} 題 → {d}")


if __name__ == "__main__":
    main()
