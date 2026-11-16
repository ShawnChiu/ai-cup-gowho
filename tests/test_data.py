import re

import numpy as np
import pandas as pd

from gowho.data import build_store
from gowho.localeval import LocalEvalSet, build_local_eval
from gowho.sgf import moves_to_sgf, parse_handicap

N_PLAYERS = 4
GAMES_PER_PLAYER = 8
_HD_TAG = re.compile(r"HD\[\d+\]")


def _write_raw(raw_dir, *, with_hd=True):
    """Two rank files of black games; HD cycles 0, 1, 2, ... per game."""
    rng = np.random.default_rng(0)
    raw_dir.mkdir()
    expected_hd = []
    for rank, offset in (("1D", 0), ("2D", N_PLAYERS)):
        rows = []
        for p in range(N_PLAYERS):
            for g in range(GAMES_PER_PLAYER):
                moves = rng.choice(361, size=10 + g, replace=False)
                hd = (p + g) % 3
                rows.append(
                    {
                        "player_id": f"p{p + offset:02d}",
                        "game_id": f"g_{len(expected_hd):07d}",
                        "rank": rank,
                        "color": "B",
                        "sgf_content": moves_to_sgf(moves, handicap=hd if with_hd else None),
                    }
                )
                expected_hd.append(hd if with_hd else -1)
        pd.DataFrame(rows).to_csv(raw_dir / f"train_{rank}.csv", index=False)
    return sorted(raw_dir.glob("train_*.csv")), np.array(expected_hd)


def test_store_keeps_the_hd_tag(tmp_path):
    paths, expected = _write_raw(tmp_path / "raw")
    store = build_store(paths, tmp_path / "store", chunk_size=7)
    assert store.meta["hd"].dtype == np.int8
    np.testing.assert_array_equal(store.meta["hd"].to_numpy(), expected)


def test_store_marks_missing_hd_as_minus_one(tmp_path):
    paths, _ = _write_raw(tmp_path / "raw", with_hd=False)
    store = build_store(paths, tmp_path / "store", limit_per_file=5)
    assert len(store) == 10
    assert (store.meta["hd"] == -1).all()


def _mock(store, out_dir):
    return build_local_eval(
        store,
        out_dir,
        np.arange(store.n_players),
        gallery_size=4,
        query_sizes=(2, 3),
        questions_per_size=5,
        seed=1,
    )


def _read(paths: LocalEvalSet):
    return (
        pd.read_csv(paths.candidates_csv).fillna(""),
        pd.read_csv(paths.questions_csv).fillna(""),
        pd.read_csv(paths.answers_csv),
    )


def test_mock_set_carries_hd_and_matches_the_tagless_set(tmp_path):
    paths, _ = _write_raw(tmp_path / "raw")
    store = build_store(paths, tmp_path / "store")
    cand, ques, ans = _read(_mock(store, tmp_path / "hd"))

    by_game = store.meta.set_index("game_id")["hd"]
    for game_id, sgf in zip(cand["game_id"], cand["sgf_content"]):
        assert parse_handicap(sgf) == by_game[game_id]
    sgf_cols = [c for c in ques.columns if c.startswith("sgf_")]
    filled = [s for s in ques[sgf_cols].to_numpy().ravel() if s]
    assert filled and all(parse_handicap(s) is not None for s in filled)

    # A store without the column is what every pre-HD store looks like: the
    # output must be the old tag-less set, game for game.
    store.meta = store.meta.drop(columns="hd")
    old_cand, old_ques, old_ans = _read(_mock(store, tmp_path / "nohd"))
    assert not old_cand["sgf_content"].str.contains("HD").any()

    cand["sgf_content"] = cand["sgf_content"].str.replace(_HD_TAG, "", regex=True)
    ques[sgf_cols] = ques[sgf_cols].replace(_HD_TAG, "", regex=True)
    pd.testing.assert_frame_equal(cand, old_cand)
    pd.testing.assert_frame_equal(ques, old_ques)
    pd.testing.assert_frame_equal(ans, old_ans)


def test_mock_set_can_leave_out_handicap_games(tmp_path):
    paths, _ = _write_raw(tmp_path / "raw")
    store = build_store(paths, tmp_path / "store")
    built = build_local_eval(
        store,
        tmp_path / "even",
        np.arange(store.n_players),
        gallery_size=2,
        query_sizes=(1, 2),
        questions_per_size=4,
        seed=1,
        max_handicap=1,
    )
    cand, ques, _ = _read(built)
    sgf_cols = [c for c in ques.columns if c.startswith("sgf_")]
    games = list(cand["sgf_content"]) + [s for s in ques[sgf_cols].to_numpy().ravel() if s]
    assert games and all(parse_handicap(s) <= 1 for s in games)


def test_candidates_short_of_even_games_are_dropped_not_fatal(tmp_path, caplog):
    paths, _ = _write_raw(tmp_path / "raw")
    store = build_store(paths, tmp_path / "store")
    # Each player keeps 5 or 6 of their 8 games once HD[2] is gone, so a
    # 6-game requirement leaves only some of them in the pool.
    kept = store.meta[store.meta["hd"] <= 1].groupby("player_idx").size()
    built = build_local_eval(
        store,
        tmp_path / "even",
        np.arange(store.n_players),
        gallery_size=4,
        query_sizes=(2,),
        questions_per_size=3,
        seed=1,
        max_handicap=1,
    )
    cand, _, ans = _read(built)
    survivors = set(
        store.meta.loc[store.meta["player_idx"].isin(kept[kept >= 6].index), "player_id"]
    )
    assert set(cand["player_id"]) == survivors
    assert set(ans["player_id"]) <= survivors
    assert "dropped" in caplog.text


def test_max_handicap_needs_the_store_hd_column(tmp_path):
    import pytest

    paths, _ = _write_raw(tmp_path / "raw", with_hd=False)
    store = build_store(paths, tmp_path / "store")
    store.meta = store.meta.drop(columns="hd")
    with pytest.raises(ValueError, match="hd column"):
        build_local_eval(store, tmp_path / "x", np.arange(store.n_players), max_handicap=1)
