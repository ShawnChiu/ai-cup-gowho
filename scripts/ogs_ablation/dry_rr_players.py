# chain_2 試跑用：從 splits_v2 的 train 玩家取 40 位（seed 0），給 DRY 的重排器用
import numpy as np, pandas as pd
s = pd.read_csv("data/interim/splits_v2.csv")
p = np.sort(s.loc[s["split"] == "train", "player_idx"].to_numpy())
pick = np.sort(np.random.default_rng(0).choice(p, 40, replace=False)).astype(np.int64)
np.save("runs/b171_dry/rr_players.npy", pick)
print(len(p), pick[:5])
