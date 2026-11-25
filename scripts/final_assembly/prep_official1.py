"""把官方第一輪測試題（pub_、priv_）整理成評分集目錄格式，給 moveseq-eval／moveseq-train 讀。

輸出 `data/interim/official1/{pub,priv}/`：`questions.csv`、`candidates.csv` 是官方檔原樣複製；
`answers.csv` 只是佔位（每題都填排序後的第一位候選人），讓 moveseq-eval 能跑，任何分數都不拿它評。

    python scripts/final_assembly/prep_official1.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

FILES = {
    "pub": ("player_identification_test_public.csv", "player_identification_candidates_public.csv"),
    "priv": (
        "player_identification_test_private.csv",
        "player_identification_candidates_private.csv",
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tests", type=Path, default=Path("data/raw_tests_20261108_extract/tests"))
    ap.add_argument("--out", type=Path, default=Path("data/interim/official1"))
    args = ap.parse_args()
    for tag, (questions, candidates) in FILES.items():
        d = args.out / tag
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
