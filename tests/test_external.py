"""Fox SGF parsing and the external store's overlap rules."""

import json
import shutil
import subprocess
import tarfile

import numpy as np
import pandas as pd
import pytest
import yaml

from gowho.cli import main
from gowho.data import GameStore, build_store
from gowho.external import (
    _split_games,
    build_external_store,
    game_key,
    iter_games,
    name_is_usable,
    parse_fox_sgf,
    rank_level,
)
from gowho.sgf import moves_to_sgf


def _coord(point: int) -> str:
    row, col = divmod(int(point), 19)
    return chr(ord("a") + col) + chr(ord("a") + row)


def fox_sgf(black, white, moves, *, ha=0, br="3段", wr="4段", dt="2018-01-02", tail=""):
    """A Fox-style record: header node, then one flat ';B[..];W[..]' main line."""
    body = "".join(f";{'BW'[t % 2]}[{_coord(p)}]" for t, p in enumerate(moves))
    header = (
        f"(;GM[1]FF[4]  SZ[19]  GN[]  DT[{dt}]  PB[{black}]  PW[{white}]  BR[{br}]  WR[{wr}]"
        f"  KM[0]HA[{ha}]RU[Japanese]AP[GNU Go:3.8]RE[B+R]TM[60]TC[3]TT[15]  "
    )
    return (header + body + tail + ")").encode()


def test_parse_reads_header_and_moves():
    game = parse_fox_sgf(fox_sgf("alice", "bob", [60, 300, 72], ha=1, dt="2017-09-24"))
    assert (game.black, game.white, game.black_rank, game.white_rank) == (
        "alice",
        "bob",
        "3段",
        "4段",
    )
    assert game.handicap == 1 and game.date == 20170924 and game.size == 19
    assert game.moves.tolist() == [60, 300, 72]
    assert game.usable


def test_parse_follows_the_main_line_only():
    # The variation-chain layout of the Pro archive, markup that ends in B/W,
    # a comment holding ')' and a real side branch.
    data = (
        b"(;GM[1]FF[4]SZ[19]PB[a(b)]PW[c]HA[0]  ;B[pd]  (;W[dp]C[nice :)]TB[aa][bb]"
        b"  (;B[qp];W[dd](;B[cc])(;B[ee]))))"
    )
    game = parse_fox_sgf(data)
    assert game.black == "a(b)"
    expected = [3 * 19 + 15, 15 * 19 + 3, 15 * 19 + 16, 3 * 19 + 3, 2 * 19 + 2]
    assert game.moves.tolist() == expected
    assert game.alternates


@pytest.mark.parametrize("pass_move", ["B[]", "B[tt]"])
def test_a_pass_ends_the_game(pass_move):
    data = f"(;GM[1]SZ[19]PB[a]PW[b]HA[0];B[aa];W[bb];{pass_move};W[cc])".encode()
    assert parse_fox_sgf(data).moves.tolist() == [0, 20]


def test_handicap_games_are_not_usable():
    stones = b"(;GM[1]SZ[19]PB[a]PW[b]HA[2];AB[pd][dp];W[qp];B[cd])"
    game = parse_fox_sgf(stones)
    assert game.setup and not game.alternates and not game.usable
    assert game.moves.tolist() == [15 * 19 + 16, 3 * 19 + 2]
    unrecorded = parse_fox_sgf(b"(;GM[1]SZ[19]PB[a]PW[b]HA[2];W[qp];B[cd])")
    assert not unrecorded.usable


def test_name_rules():
    assert name_is_usable("genius11") and name_is_usable("家")
    assert not name_is_usable("")
    assert name_is_usable("�?�轩豪", 2)
    assert not name_is_usable("�?�家", 2)
    assert not name_is_usable("??", 2)


def test_split_games_cuts_at_every_record():
    games = [fox_sgf("a", "b", [1, 2]), fox_sgf("c", "d", [3]), fox_sgf("e", "f", [4, 5, 6])]
    stream = b"junk" + b"".join(games)
    chunks = [stream[i : i + 7] for i in range(0, len(stream), 7)]
    assert list(_split_games(iter(chunks))) == games


# ---- the store ---------------------------------------------------------------

MIN_GAMES = 6


@pytest.fixture
def world(tmp_path):
    """Fox games of named players, a competition store and an official test file.

    * alice, bob, yan, zed: MIN_GAMES + 2 games each against one-off opponents;
    * carol: one game is a val-split competition game, played against zed;
    * dave: one game is a train-split competition game (dave holds black), vs yan;
    * erin: one game is in the official test file;
    * frank: too few games; "??" too garbled.
    """
    rng = np.random.default_rng(0)
    used = set()

    def new_game(n=30):
        while True:
            moves = rng.choice(361, size=n, replace=False)
            if tuple(moves[:8]) not in used:
                used.add(tuple(moves[:8]))
                return moves

    fox, opponent = [], iter(range(10_000))
    for name in ("alice", "bob", "yan", "zed", "carol", "dave", "erin", "??"):
        for _ in range(MIN_GAMES + 2):
            fox.append((name, f"opp{next(opponent)}", new_game()))
    for _ in range(MIN_GAMES - 2):
        fox.append((f"opp{next(opponent)}", "frank", new_game()))
    val_game, train_game, test_game = new_game(), new_game(), new_game()
    fox += [("zed", "carol", val_game), ("dave", "yan", train_game), ("erin", "opp_t", test_game)]
    fox.append(("alice", "opp_short", new_game(5)))
    fox.append(("alice", "opp_hd", new_game()))
    hd_index = len(fox) - 1

    sgf_dir = tmp_path / "fox"
    (sgf_dir / "1d").mkdir(parents=True)
    for i, (black, white, moves) in enumerate(fox):
        ha = 2 if i == hd_index else i % 2
        (sgf_dir / "1d" / f"{i:05d}.sgf").write_bytes(fox_sgf(black, white, moves, ha=ha))
    # The same game listed under a second rank folder.
    (sgf_dir / "2d").mkdir()
    shutil.copy(sgf_dir / "1d" / "00000.sgf", sgf_dir / "2d" / "copy.sgf")

    raw = tmp_path / "raw"
    raw.mkdir()
    rows = [
        ("p_train", "B", train_game),
        ("p_val", "W", val_game),
        ("p_train", "B", new_game()),
        ("p_val", "B", new_game()),
    ]
    pd.DataFrame(
        {
            "player_id": [r[0] for r in rows],
            "game_id": [f"g{i}" for i in range(len(rows))],
            "rank": "1D",
            "color": [r[1] for r in rows],
            "sgf_content": [moves_to_sgf(r[2], handicap=0) for r in rows],
        }
    ).to_csv(raw / "train_1D.csv", index=False)
    store = build_store([raw / "train_1D.csv"], tmp_path / "store")
    idx = dict(zip(store.meta["player_id"], store.meta["player_idx"]))
    splits = pd.DataFrame({"player_idx": [idx["p_train"], idx["p_val"]], "split": ["train", "val"]})

    tests = tmp_path / "tests"
    tests.mkdir()
    pd.DataFrame(
        {
            "question_id": ["q1"],
            "num_games": [1],
            "sgf_1": [moves_to_sgf(test_game, handicap=0)],
            "color_1": ["B"],
        }
    ).to_csv(tests / "player_identification_test2_public.csv", index=False)
    return {
        "sources": [sgf_dir],
        "competition": store,
        "splits": splits,
        "tests_dir": tests,
        "fox": fox,
        "train_idx": idx["p_train"],
    }


def _build(world, out, **kwargs):
    settings = {"min_moves": 10, "min_games": MIN_GAMES, "match_moves": 20, **kwargs}
    return build_external_store(
        world["sources"],
        out,
        competition=world["competition"],
        splits=world["splits"],
        tests_dir=world["tests_dir"],
        **settings,
    )


def test_store_keeps_only_clean_players(world, tmp_path):
    report = _build(world, tmp_path / "ext", max_games_per_player=None)
    store = GameStore.open(tmp_path / "ext")
    players = sorted(store.meta["player_id"].unique())
    # carol and zed share a val-split game, erin is in the official file, dave
    # is a train-split player; yan, dave's opponent, stays.
    assert players == ["fox:alice", "fox:bob", "fox:yan"]
    assert store.n_players == 3
    counts = store.meta["player_id"].value_counts()
    # alice: 8 games, the copy in 2d counted once, the short and the HA[2] game out.
    assert counts["fox:alice"] == MIN_GAMES + 2
    assert counts["fox:yan"] == MIN_GAMES + 3
    assert report["repeated_games"] == 1
    assert report["skipped"] == {"short": 1, "handicap_or_setup": 1}
    assert report["matches"] == {
        "official_test_games": 1,
        "competition_games": 2,
        "val_test_split_games": 1,
        "train_split_games": 1,
    }
    assert report["names_dropped"] == {"train_split": 1, "val_test_split": 2, "official_test": 2}
    assert report["hd_vs_ha"] == {"0": {"0": 1, "1": 1}}

    matched = pd.read_csv(tmp_path / "ext" / "matched_names.csv").set_index("name")
    assert matched.loc["dave", "reason"] == "train_split"
    assert matched.loc["dave", "player_idx"] == world["train_idx"]
    assert matched.loc["carol", "reason"] == matched.loc["zed", "reason"] == "val_test_split"
    assert matched.loc["erin", "reason"] == matched.loc["opp_t", "reason"] == "official_test"
    assert json.loads((tmp_path / "ext" / "report.json").read_text())["players"] == 3


def test_records_match_the_fox_games(world, tmp_path):
    _build(world, tmp_path / "ext", max_games_per_player=None)
    store = GameStore.open(tmp_path / "ext")
    by_key = {game_key(m, 30): (b, w, i) for i, (b, w, m) in enumerate(world["fox"])}
    for row, record in enumerate(store.meta.itertuples()):
        black, white, index = by_key[game_key(store.moves(row), 30)]
        name = record.player_id.removeprefix("fox:")
        assert name == (black if record.color == "B" else white)
        assert record.hd == index % 2
        assert record.rank == ("3段" if record.color == "B" else "4段")
        assert record.n_moves == 30 and record.date == 20180102
    # player_idx follows the sorted player ids and records are grouped by player.
    assert store.meta["player_idx"].is_monotonic_increasing


def test_caps_on_games_and_players(world, tmp_path):
    _build(world, tmp_path / "capped", max_games_per_player=MIN_GAMES, max_players=2, seed=3)
    store = GameStore.open(tmp_path / "capped")
    assert store.n_players == 2
    assert (store.meta["player_idx"].value_counts() == MIN_GAMES).all()


@pytest.mark.skipif(shutil.which("7z") is None, reason="needs the 7z executable")
def test_archives_give_the_same_games_as_loose_files(world, tmp_path):
    archive = tmp_path / "1d.7z"
    subprocess.run(
        ["7z", "a", "-v1k", str(archive), str(world["sources"][0] / "1d")],
        check=True,
        capture_output=True,
    )
    volumes = sorted(tmp_path.glob("1d.7z.*"))
    assert len(volumes) > 1
    loose = sorted(g for _, g in iter_games([world["sources"][0] / "1d"]))
    packed = sorted(g for _, g in iter_games([volumes[0]]))
    assert packed == loose


def test_cli_builds_the_store_and_insists_on_the_test_files(world, tmp_path):
    splits = tmp_path / "splits.csv"
    world["splits"].to_csv(splits, index=False)
    config = tmp_path / "fox.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "data": {"store_dir": str(world["competition"].root)},
                "split": {"path": str(splits)},
                "external": {
                    "sources": [str(s) for s in world["sources"]],
                    "out_dir": str(tmp_path / "ext"),
                    "tests_dir": str(world["tests_dir"]),
                    "min_moves": 10,
                    "min_games": MIN_GAMES,
                    "match_moves": 20,
                },
            }
        )
    )
    assert main(["build-external", "--config", str(config)]) == 0
    assert GameStore.open(tmp_path / "ext").n_players == 3

    with pytest.raises(SystemExit, match="official test CSVs"):
        main(["build-external", "--config", str(config), "--set", "external.tests_dir=nowhere"])


def test_rank_level():
    assert rank_level("5k") == -5
    assert rank_level("1d") == 1
    assert rank_level("3段") == 3
    assert rank_level("12级") == -12
    assert rank_level("2p") == 10
    assert np.isnan(rank_level("?"))


def test_tar_archives_give_the_same_games_as_loose_files(world, tmp_path):
    # OGS layout: sgfs-by-date/<year>/<month>/<day>/<id>-<black>-<white>.sgf
    archive = tmp_path / "sgfs-by-date.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted((world["sources"][0] / "1d").glob("*.sgf")):
            tar.add(path, arcname=f"sgfs-by-date/2020/01/02/{path.name}")
    loose = sorted(g for _, g in iter_games([world["sources"][0] / "1d"]))
    packed = list(iter_games([archive]))
    assert {label for label, _ in packed} == {"2020"}
    assert sorted(g for _, g in packed) == loose


def test_tar_stream_does_not_keep_every_header(world, tmp_path, monkeypatch):
    # The real archive holds tens of millions of files; caching their headers
    # ran a full build out of memory.
    archive = tmp_path / "sgfs-by-date.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted((world["sources"][0] / "1d").glob("*.sgf")):
            tar.add(path, arcname=f"sgfs-by-date/2020/01/02/{path.name}")
    opened, real_open = [], tarfile.open
    monkeypatch.setattr(
        tarfile, "open", lambda *a, **k: opened.append(real_open(*a, **k)) or opened[-1]
    )
    assert len(list(iter_games([archive]))) > 1
    assert len(opened[0].members) <= 1


def test_prefix_name_filter_and_rank_floor(world, tmp_path):
    _build(
        world, tmp_path / "ogs", max_games_per_player=None, id_prefix="ogs", exclude_names="^ALI"
    )
    players = sorted(GameStore.open(tmp_path / "ogs").meta["player_id"].unique())
    assert players == ["ogs:bob", "ogs:yan"]
    # Every name plays black (3段) in most of its games: a 3-dan floor keeps
    # them all, a 4-dan floor none.
    _build(world, tmp_path / "r3", max_games_per_player=None, min_rank=3)
    assert GameStore.open(tmp_path / "r3").n_players == 3
    report = _build(world, tmp_path / "r4", max_games_per_player=None, min_rank=4)
    assert report["players"] == 0
    assert report["names_below_rank"] > 0
