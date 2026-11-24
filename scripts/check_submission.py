"""Pre-upload check of a submission file (read-only, no answers used).

FAIL checks (any FAIL exits with code 1 -- do not upload):
  1. Columns, 1,600 rows, question ids and their order match the official
     ``sample_submission_player_v2.csv``.
  2. Every row has 5 non-empty, distinct candidate ids.
  3. Every candidate id belongs to the pool of its question (pub / priv / pub2 / priv2),
     and every pool has exactly the questions of its official test file.
  4. The old pools (pub_, priv_) have a one-to-one top-1; with ``--ref`` their rows
     must also equal the reference file row by row.

Descriptive only:
  - pub2_ / priv2_: distinct top-1 count and top-1 collisions within the same
    ``num_games`` group (the official answers are distinct within a group).
  - With ``--ref``: share of new-question top-1 changed (overall and per ``num_games``),
    where the reference top-1 landed in the new top-5, and a warning above 15% change.
  - MD5 of both files.

    python scripts/check_submission.py runs/submissions/<file>.csv --ref <current upload>.csv
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

POOLS = {
    "pub": ("player_identification_test_public.csv", "player_identification_candidates_public.csv"),
    "priv": (
        "player_identification_test_private.csv",
        "player_identification_candidates_private.csv",
    ),
    "pub2": (
        "player_identification_test2_public.csv",
        "player_identification_candidates2_public.csv",
    ),
    "priv2": (
        "player_identification_test2_private.csv",
        "player_identification_candidates2_private.csv",
    ),
}
TOP = ["top_1", "top_2", "top_3", "top_4", "top_5"]
GROUPS = (1, 2, 3, 5)
MAX_CHANGE = 0.15


def pool_of(question_id: str) -> str:
    return question_id.split("_q_")[0]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("submission", type=Path)
    p.add_argument(
        "--ref",
        type=Path,
        help="reference submission (e.g. the last upload); old rows must match it",
    )
    p.add_argument("--tests", type=Path, default=Path("data/raw_tests_20261108_extract/tests"))
    args = p.parse_args()
    fails: list[str] = []

    def check(ok: bool, msg: str) -> None:
        print(("PASS " if ok else "FAIL ") + msg)
        if not ok:
            fails.append(msg)

    print(f"檔案 {args.submission}  MD5 {md5(args.submission)}")
    sample = pd.read_csv(args.tests / "sample_submission_player_v2.csv", dtype=str)
    sub = pd.read_csv(args.submission, dtype=str, keep_default_na=False)
    check(list(sub.columns) == list(sample.columns), f"欄位 {list(sub.columns)}")
    check(len(sub) == len(sample) == 1600, f"列數 {len(sub)}（應為 1600）")
    check(
        sub["question_id"].is_unique and set(sub["question_id"]) == set(sample["question_id"]),
        "題號集合和 sample 相同、沒有重複",
    )
    check(
        len(sub) == len(sample)
        and (sub["question_id"].to_numpy() == sample["question_id"].to_numpy()).all(),
        "題號順序和 sample 相同",
    )
    if fails:
        print("結構不對，停止檢查。")
        return 1

    sub = sub.set_index("question_id")
    top = sub[TOP]
    check(bool((top != "").to_numpy().all()), "沒有空白格")
    bad_rows = int((top.nunique(axis=1) != len(TOP)).sum())
    check(bad_rows == 0, f"每列 5 人互不相同（違反 {bad_rows} 列）")

    num_games: dict[str, pd.Series] = {}
    for pool, (test_csv, cand_csv) in POOLS.items():
        new = pool.endswith("2")
        questions = pd.read_csv(
            args.tests / test_csv,
            usecols=["question_id", *(["num_games"] if new else [])],
            dtype=str,
        )
        cands = set(
            pd.read_csv(args.tests / cand_csv, usecols=["player_id"], dtype=str)["player_id"]
        )
        rows = top.loc[[q for q in sub.index if pool_of(q) == pool]]
        check(
            set(rows.index) == set(questions["question_id"]),
            f"[{pool}] 題號和官方題目檔相同（{len(rows)} 題）",
        )
        outside = int((~rows.isin(cands)).to_numpy().sum())
        check(
            outside == 0,
            f"[{pool}] 候選人都在本池的候選人檔裡（{len(cands)} 人；不在的格數 {outside}）",
        )
        if new:
            num_games[pool] = questions.set_index("question_id")["num_games"].astype(int)
        else:
            check(rows["top_1"].is_unique, f"[{pool}] 舊題 top-1 一對一")

    ref = None
    if args.ref is not None:
        ref = pd.read_csv(args.ref, dtype=str, keep_default_na=False).set_index("question_id")
        print(f"參考檔 {args.ref}  MD5 {md5(args.ref)}")
        for pool in ("pub", "priv"):
            idx = [q for q in sub.index if pool_of(q) == pool]
            same = (top.loc[idx].to_numpy() == ref.loc[idx, TOP].to_numpy()).all(axis=1)
            check(
                bool(same.all()), f"[{pool}] 舊題列和參考檔逐列相同（不同 {int((~same).sum())} 列）"
            )

    for pool in ("pub2", "priv2"):
        idx = [q for q in sub.index if pool_of(q) == pool]
        top1, groups = top.loc[idx, "top_1"], num_games[pool].loc[idx]
        clash = sum(int(top1[groups == g].duplicated(keep=False).sum()) for g in GROUPS)
        print(
            f"描述 [{pool}] top-1 不同人數 {top1.nunique()}／{len(idx)}；同盤數組內 top-1 撞號的題數 {clash}"
        )
        if ref is None:
            continue
        ref1 = ref.loc[idx, "top_1"]
        changed = top1 != ref1
        by_group = "  ".join(f"{g} 盤 {changed[groups == g].mean():.3f}" for g in GROUPS)
        print(
            f"描述 [{pool}] top-1 和參考檔不同 {changed.mean():.3f}（{int(changed.sum())} 題）| {by_group}"
        )
        ranks = []
        for q in idx:
            row = top.loc[q].tolist()
            ranks.append(row.index(ref1[q]) + 1 if ref1[q] in row else 0)
        print(
            f"描述 [{pool}] 參考檔 top-1 在新檔的名次（0 = 不在前 5）：{pd.Series(ranks).value_counts().sort_index().to_dict()}"
        )
        if changed.mean() > MAX_CHANGE:
            print(
                f"警告 [{pool}] top-1 改動超過 {MAX_CHANGE:.0%}，上傳前先確認各成員的題號、候選人順序有對齊"
            )

    print("結論：" + ("全部 PASS" if not fails else f"{len(fails)} 項 FAIL，不要上傳"))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
