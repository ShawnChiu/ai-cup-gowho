"""One-off sanity check of the 2026-11-08 official test package (read-only).

A. Basic stats of the new sets (``candidates2_*`` / ``test2_*``), public and private.
B. Duplicate games, compared on the move sequence only (the HD tag is ignored):
   new sets vs training, new sets vs the original test sets, public vs private.
C. The same stats for the local mock ``data/interim/v2/eval_v2`` (val ~ public, test ~ private),
   if it exists, side by side with A.

    python scripts/check_official.py
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from gowho.sgf import parse_handicap, parse_moves

MAX_Q = 20


def game_key(sgf: str) -> bytes:
    """Identity of a game: a digest of its move sequence, HD tag ignored."""
    return hashlib.blake2b(parse_moves(sgf).tobytes(), digest_size=12).digest()


def query_games(questions: pd.DataFrame) -> pd.DataFrame:
    """Long table (question_id, sgf, color) of every query game."""
    rows = []
    for q in questions.itertuples(index=False):
        d = q._asdict()
        for i in range(1, int(d["num_games"]) + 1):
            rows.append((d["question_id"], d[f"sgf_{i}"], d[f"color_{i}"]))
    return pd.DataFrame(rows, columns=["question_id", "sgf", "color"])


def load_set(cand_csv: Path, q_csv: Path) -> dict:
    cands = pd.read_csv(cand_csv, dtype=str, keep_default_na=False)
    questions = pd.read_csv(q_csv, dtype=str, keep_default_na=False)
    questions["num_games"] = questions["num_games"].astype(int)
    queries = query_games(questions)
    return {"cands": cands, "questions": questions, "queries": queries}


def dist(counter: Counter, keys=None) -> str:
    keys = sorted(counter) if keys is None else keys
    return ", ".join(f"{k}:{counter.get(k, 0)}" for k in keys)


def hd_label(sgf: str) -> str:
    hd = parse_handicap(sgf)
    return "無" if hd is None else str(hd)


def stats(s: dict) -> dict[str, str]:
    cands, questions, queries = s["cands"], s["questions"], s["queries"]
    per_player = cands.groupby("player_id").size()
    black = cands[cands["color"] == "B"].groupby("player_id").size()
    black = black.reindex(per_player.index, fill_value=0)
    cand_len = np.array([len(parse_moves(x)) for x in cands["sgf_content"]])
    q_len = np.array([len(parse_moves(x)) for x in queries["sgf"]])
    q_per_player = (
        Counter(Counter(s.get("answers", {}).values()).values()) if "answers" in s else None
    )
    out = {
        "候選人數": str(per_player.size),
        "候選棋譜總數": str(len(cands)),
        "每人盤數分布": dist(Counter(per_player.tolist())),
        "每人黑棋盤數分布 (0~10)": dist(Counter(black.tolist()), range(11)),
        "候選棋譜 黑/白": f"{(cands['color'] == 'B').sum()} / {(cands['color'] == 'W').sum()}",
        "題目數": str(len(questions)),
        "每題盤數分布": dist(Counter(questions["num_games"].tolist())),
        "題目棋譜總數": str(len(queries)),
        "題目棋譜 黑/白": f"{(queries['color'] == 'B').sum()} / {(queries['color'] == 'W').sum()}",
        "HD 分布（候選）": dist(Counter(hd_label(x) for x in cands["sgf_content"])),
        "HD 分布（題目）": dist(Counter(hd_label(x) for x in queries["sgf"])),
        "手數 min/中位/max（候選）": f"{cand_len.min()} / {int(np.median(cand_len))} / {cand_len.max()}",
        "手數 min/中位/max（題目）": f"{q_len.min()} / {int(np.median(q_len))} / {q_len.max()}",
    }
    if q_per_player is not None:
        out["被問到的候選人數"] = str(len(set(s["answers"].values())))
        out["每位正解玩家對應題數"] = dist(q_per_player)
    return out


def keys_of(s: dict) -> list[bytes]:
    return [game_key(x) for x in s["cands"]["sgf_content"]] + [
        game_key(x) for x in s["queries"]["sgf"]
    ]


def print_table(title: str, columns: dict[str, dict[str, str]]) -> None:
    print(f"\n### {title}\n")
    names = list(columns)
    print("| 項目 | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    rows = list(dict.fromkeys(k for c in columns.values() for k in c))
    for r in rows:
        print(f"| {r} | " + " | ".join(columns[n].get(r, "—") for n in names) + " |")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tests", type=Path, default=Path("data/raw_tests_20261108_extract/tests"))
    p.add_argument("--train", type=Path, default=Path("data/raw_v1.1/training"))
    p.add_argument("--local", type=Path, default=Path("data/interim/v2/eval_v2"))
    p.add_argument("--chunksize", type=int, default=50_000)
    args = p.parse_args()
    t = args.tests

    sets = {
        "pub2": load_set(
            t / "player_identification_candidates2_public.csv",
            t / "player_identification_test2_public.csv",
        ),
        "priv2": load_set(
            t / "player_identification_candidates2_private.csv",
            t / "player_identification_test2_private.csv",
        ),
    }
    orig = {
        "pub": load_set(
            t / "player_identification_candidates_public.csv",
            t / "player_identification_test_public.csv",
        ),
        "priv": load_set(
            t / "player_identification_candidates_private.csv",
            t / "player_identification_test_private.csv",
        ),
    }

    # ---- A / C ---------------------------------------------------------------
    columns = {name: stats(s) for name, s in sets.items()}
    local_note = None
    for split in ("val", "test"):
        d = args.local / split
        if (d / "candidates.csv").exists():
            s = load_set(d / "candidates.csv", d / "questions.csv")
            ans = pd.read_csv(d / "answers.csv", dtype=str)
            s["answers"] = dict(zip(ans["question_id"], ans["player_id"]))
            columns[f"local_v2 {split}"] = stats(s)
        else:
            local_note = f"{args.local} 不存在（或缺 {split}/），略過 C。"
    print_table("A / C：基本統計", columns)
    if local_note:
        print(f"\n> {local_note}")

    # ---- B -------------------------------------------------------------------
    new_keys = {name: keys_of(s) for name, s in sets.items()}
    orig_keys = set().union(*(keys_of(s) for s in orig.values()))
    new_all = set().union(*map(set, new_keys.values()))

    train_hits: set[bytes] = set()
    n_train = 0
    for csv in sorted(args.train.glob("train_*.csv")):
        for chunk in pd.read_csv(csv, usecols=["sgf_content"], dtype=str, chunksize=args.chunksize):
            for sgf in chunk["sgf_content"]:
                k = game_key(sgf)
                n_train += 1
                if k in new_all:
                    train_hits.add(k)

    dup = {}
    for name, ks in new_keys.items():
        s = sets[name]
        n_c = len(s["cands"])
        c_keys, q_keys = ks[:n_c], ks[n_c:]
        dup[name] = {
            "棋譜總數（候選+題目）": str(len(ks)),
            "不重複著手序列數": str(len(set(ks))),
            "集內 候選∩題目": str(len(set(c_keys) & set(q_keys))),
            f"出現在訓練集（{n_train:,} 盤）": f"{sum(k in train_hits for k in ks)}"
            f"（候選 {sum(k in train_hits for k in c_keys)}／題目 {sum(k in train_hits for k in q_keys)}）",
            "出現在原測試集": f"{sum(k in orig_keys for k in ks)}"
            f"（候選 {sum(k in orig_keys for k in c_keys)}／題目 {sum(k in orig_keys for k in q_keys)}）",
        }
    print_table("B：重複棋譜（只比著手序列）", dup)

    pub2, priv2 = set(new_keys["pub2"]), set(new_keys["priv2"])
    pub1, priv1 = set(keys_of(orig["pub"])), set(keys_of(orig["priv"]))
    print("\n### B：public ∩ private（不重複著手序列數）\n")
    print("| 比較 | 重複數 |")
    print("|---|---|")
    print(f"| pub2 ∩ priv2 | {len(pub2 & priv2)} |")
    print(f"| pub ∩ priv（原測試集） | {len(pub1 & priv1)} |")
    print(f"| pub2 ∩ priv（交叉） | {len(pub2 & priv1)} |")
    print(f"| priv2 ∩ pub（交叉） | {len(priv2 & pub1)} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
