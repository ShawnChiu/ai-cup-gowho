"""KataGo speed test: coordinates, queries, and the protocol loop against a fake engine."""

from __future__ import annotations

import importlib.util
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("katago_speed", ROOT / "scripts" / "katago_speed.py")
katago_speed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(katago_speed)


def test_coordinates_skip_i_and_count_rows_from_the_bottom():
    # SGF "pd" is col p (15), row d (3): GTP Q16.
    assert katago_speed.point_to_gtp(3 * 19 + 15) == "Q16"
    assert katago_speed.point_to_gtp(0) == "A19"
    assert katago_speed.point_to_gtp(18 * 19 + 18) == "T1"
    assert katago_speed.point_to_gtp(8) == "J19"  # column 8 is J, not I
    for pos in range(361):
        assert katago_speed.gtp_to_point(katago_speed.point_to_gtp(pos)) == pos


def test_query_alternates_colours_and_sets_komi_by_handicap():
    q = katago_speed.build_query("g", np.array([72, 288]), hd=0, turns=[0, 1])
    assert q["moves"] == [["B", "Q16"], ["W", "D4"]]
    assert q["komi"] == 6.5 and q["maxVisits"] == 1 and q["includePolicy"]
    assert katago_speed.build_query("g", np.array([72]), hd=1, turns=[0])["komi"] == 0.5


def test_turns_are_sorted_distinct_and_followed_by_a_move():
    rng = np.random.default_rng(0)
    turns = katago_speed.pick_turns(100, 32, rng)
    assert turns == sorted(set(turns)) and len(turns) == 32 and max(turns) < 100
    assert katago_speed.pick_turns(10, 32, rng) == list(range(10))


def test_protocol_loop_with_a_fake_engine():
    moves = {"a": np.array([0, 5, 10]), "b": np.array([7, 0])}
    queries = [
        katago_speed.build_query("a", moves["a"], 0, [0, 1, 2]),
        katago_speed.build_query("b", moves["b"], 0, [0, 1]),
    ]
    elapsed, n, rows = katago_speed.run(
        [sys.executable, str(ROOT / "tests" / "fake_katago.py")], queries, moves
    )
    assert n == 5 and len(rows) == 5 and elapsed >= 0
    by_key = {(g, t): (p, r) for g, t, p, r in rows}
    assert by_key[("a", 0)] == (0.5, 0)  # A19 played and favoured
    assert by_key[("a", 1)][1] == 1  # anything else ranks behind A19


def test_many_queries_do_not_deadlock_the_pipes():
    # Replies (~3 KB each) overflow the pipes long before all queries are sent.
    rng = np.random.default_rng(0)
    moves = {f"g{i}": rng.integers(0, 361, size=200) for i in range(40)}
    queries = [katago_speed.build_query(g, m, 0, list(range(len(m)))) for g, m in moves.items()]
    engine = [sys.executable, str(ROOT / "tests" / "fake_katago.py")]
    done = {}
    worker = threading.Thread(
        target=lambda: done.update(out=katago_speed.run(engine, queries, moves)), daemon=True
    )
    worker.start()
    worker.join(timeout=120)
    assert "out" in done, "run() hung"
    assert done["out"][1] == 8000 and len(done["out"][2]) == 8000
