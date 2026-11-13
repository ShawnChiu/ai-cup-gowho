import numpy as np
import pandas as pd

from gowho.splits import build_splits, players_in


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


def two_tier_store():
    """Players 0-5 heavy (12 black + 3 white), 6-29 general (4 black + 4 white),
    30-33 black-only with 8 games, 34-39 too few games (2 black + 1 white)."""
    rows = []
    for p in range(40):
        if p < 6:
            black, white = 12, 3
        elif p < 30:
            black, white = 4, 4
        elif p < 34:
            black, white = 8, 0
        else:
            black, white = 2, 1
        rows += [(p, "B")] * black + [(p, "W")] * white
    return FakeStore(pd.DataFrame(rows, columns=["player_idx", "color"]))


def build_two_tier(tmp_path, **overrides):
    kwargs = {
        "n_candidates": 8,
        "min_candidate_games": 5,
        "n_heavy": 2,
        "min_heavy_black_games": 10,
        "return_fill_to_train": True,
        "seed": 0,
    } | overrides
    return build_splits(two_tier_store(), tmp_path / "splits.csv", **kwargs)


def test_two_tier_draws_heavy_and_general_candidates(tmp_path):
    frame = build_two_tier(tmp_path)
    store = two_tier_store()
    games = store.meta.groupby("player_idx").size()
    black = store.meta[store.meta["color"] == "B"].groupby("player_idx").size()
    white = games - black.reindex(games.index, fill_value=0)

    for name in ("val", "test"):
        rows = frame[frame["split"] == name]
        assert len(rows) == 8 and rows["is_candidate"].all()
        assert rows["is_heavy"].sum() == 2
        heavy = rows.loc[rows["is_heavy"], "player_idx"]
        general = rows.loc[~rows["is_heavy"], "player_idx"]
        assert (black[heavy] >= 10).all()
        assert (games[general] >= 5).all()
        assert (white.reindex(general, fill_value=0) > 0).all()  # both colours
        assert (black.reindex(general, fill_value=0) < 10).all()  # heavy kept out

    # The two heavy players left over go to train with everyone else.
    train = frame[frame["split"] == "train"]
    assert len(train) == 40 - 16
    assert not train["is_candidate"].any() and not train["is_heavy"].any()
    assert set(players_in(frame, "val", heavy_only=True)) <= set(range(6))


def test_two_tier_can_admit_single_colour_players(tmp_path):
    frame = build_two_tier(tmp_path, n_candidates=14, n_heavy=0, require_both_colors=False)
    # 24 two-colour + 4 black-only players fill exactly 2 x 14 slots.
    assert set(range(30, 34)) <= set(frame.loc[frame["is_candidate"], "player_idx"])

    try:
        build_two_tier(tmp_path, n_candidates=14, n_heavy=0)
    except ValueError as err:
        assert "general candidates" in str(err)
    else:
        raise AssertionError("24 two-colour players cannot fill 2 x 14 slots")


def test_two_tier_rejects_too_few_heavy_players(tmp_path):
    try:
        build_two_tier(tmp_path, n_heavy=4)
    except ValueError as err:
        assert "heavy" in str(err)
    else:
        raise AssertionError("6 heavy players cannot fill 2 x 4 slots")


def test_single_tier_split_has_no_heavy_column(tmp_path):
    frame = build_splits(fake_store(), tmp_path / "s.csv", n_candidates=2, min_candidate_games=1)
    assert "is_heavy" not in frame.columns
    try:
        players_in(frame, "val", heavy_only=True)
    except SystemExit:
        pass
    else:
        raise AssertionError("heavy_only needs a two-tier split file")
