import numpy as np
import pandas as pd

from gowho.splits import build_splits


class FakeStore:
    def __init__(self, meta):
        self.meta = meta
        self.n_players = int(meta["player_idx"].max()) + 1


def fake_store(n_players=30):
    return FakeStore(
        pd.DataFrame(
            {
                "player_idx": np.arange(n_players),
                "color": ["B"] * n_players,
            }
        )
    )


def test_return_fill_to_train_preserves_candidate_isolation(tmp_path):
    default = build_splits(
        fake_store(),
        tmp_path / "default.csv",
        n_candidates=2,
        min_candidate_games=1,
        seed=0,
    )
    returned = build_splits(
        fake_store(),
        tmp_path / "returned.csv",
        n_candidates=2,
        min_candidate_games=1,
        seed=0,
        return_fill_to_train=True,
    )

    assert len(default[default["split"].isin(["val", "test"])]) == 6
    assert len(returned[returned["split"].isin(["val", "test"])]) == 4
    assert set(returned.loc[returned["split"] == "train", "player_idx"]).isdisjoint(
        returned.loc[returned["is_candidate"], "player_idx"]
    )
    assert len(returned) == 30
    assert set(returned["split"]) == {"train", "val", "test"}
