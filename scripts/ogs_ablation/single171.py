"""B171 單模型表（plan.md「單模型表」，只描述）：B63c、B80、B90 有／無 OGS 在 v2 big val／test 的全集 greedy Score 與 top-1。

六個模型都用同一支程式（gowho.ensemble.official_points）從 scores npz 算，題目與答案同一份。
自我檢查：無 OGS 三個模型的 Score 必須等於 chain_1 log 裡 moveseq-eval 印的數字（4 位小數）。
用法：python runs/b171/single171.py > runs/b171/single171.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd

from gowho.ensemble import official_points

ROOT = Path("D:/Project/ai-cup-gowho")
MODELS = {  # 名稱: (有 OGS 原版的 val／test 分數檔, 無 OGS 版的目錄)
    "B63c": ("runs/moveseq_nextmove_arc12/scores_v2big{t}.npz", "runs/b171/b63c"),
    "B80": ("runs/moveseq_nextmove_hd1/scores_v2big{t}.npz", "runs/b171/b80"),
    "B90": ("runs/moveseq_b90_wpool/scores_v2big{t}.npz", "runs/b171/b90"),
}
# chain_1 log（jobs/b171-s1-s5/log.txt）moveseq-eval 印的 Score
LOGGED = {
    ("B63c", "val"): 0.7538, ("B63c", "test"): 0.7454,
    ("B80", "val"): 0.7294, ("B80", "test"): 0.7274,
    ("B90", "val"): 0.7598, ("B90", "test"): 0.7548,
}


def load(path, split):
    z = np.load(ROOT / path)
    ans = pd.read_csv(ROOT / f"data/interim/v2/eval_v2_big/{split}/answers.csv")
    ans = ans.set_index("question_id").loc[z["question_ids"].astype(str), "player_id"].to_numpy()
    cids = list(z["candidate_ids"].astype(str))
    truth = np.array([cids.index(a) for a in ans])
    return z["scores"].astype(np.float64), truth, tuple(z["question_ids"].astype(str)), tuple(cids)


def main():
    print("model\tsplit\tScore_ogs\tScore_noogs\tdiff\ttop1_ogs\ttop1_noogs")
    for name, (orig, mine) in MODELS.items():
        for split in ("val", "test"):
            s_o, t_o, q_o, c_o = load(orig.format(t="" if split == "val" else "_test"), split)
            s_n, t_n, q_n, c_n = load(f"{mine}/scores_{split}.npz", split)
            assert q_o == q_n and c_o == c_n, f"{name} {split}: 題目或候選人順序不同"
            p_o, p_n = official_points(s_o, t_o), official_points(s_n, t_n)
            top1_o = float((s_o.argmax(1) == t_o).mean())
            top1_n = float((s_n.argmax(1) == t_n).mean())
            assert abs(p_n.mean() - LOGGED[name, split]) < 5e-5, (name, split, p_n.mean())
            print(f"{name}\t{split}\t{p_o.mean():.4f}\t{p_n.mean():.4f}\t{p_o.mean() - p_n.mean():+.4f}"
                  f"\t{top1_o:.4f}\t{top1_n:.4f}")
    print("[健全性] 無 OGS 六個 Score 和 chain_1 log 的 moveseq-eval 數字一致（差 < 5e-5）")


if __name__ == "__main__":
    main()
