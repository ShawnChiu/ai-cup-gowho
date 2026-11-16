"""Time KataGo's policy net on our games before committing to KataGo features.

The idea under test: KataGo's raw policy (one network evaluation, no search)
says how "normal" each move is, and per-player statistics of that -- how often
they play the top move, the log-probability of their moves by game phase --
could become extra input planes or a second matcher. Whether that is feasible
on an i5 CPU depends on one number, positions per second, so measure it first:

    python scripts/katago_speed.py --katago C:/katago/katago.exe \\
        --model C:/katago/b18c384nbt.bin.gz --games 20 --plies 32

It sends each game to KataGo's JSON analysis engine with ``maxVisits=1`` and
``includePolicy`` (policy only, no tree search), times the replies, and
prints positions/s plus the estimated hours for the training set, the mock
eval set and the official tests. ``--out`` also saves, per analysed ply, the
policy probability and rank of the move actually played -- the features the
idea would use.

Get the Eigen (CPU) or OpenCL build from
https://github.com/lightvector/KataGo/releases and a network from
https://katagotraining.org/networks/ (a small b10/b15 net is far faster on a
CPU than the b18/b28 nets). Handicap games with HD >= 2 are skipped: their
records lack the handicap stones, so KataGo would see an illegal position.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from gowho.data import GameStore
from gowho.sgf import BOARD_SIZE

GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"  # GTP skips I

# Rough game counts to extrapolate to (from the 2026-11-08 package and splits_v2).
WORKLOADS = {
    "training set (869,851 games)": 869_851,
    "official tests, both sets (~ 104,000 games)": 104_000,
    "mock eval_v2_big val (~ 16,000 games)": 16_000,
}

CONFIG = """\
logToStderr = false
logAllRequests = false
logAllResponses = false
reportAnalysisWinratesAs = BLACK
maxVisits = 1
numAnalysisThreads = {threads}
numSearchThreadsPerAnalysisThread = 1
nnMaxBatchSize = {batch}
nnCacheSizePowerOfTwo = 18
nnMutexPoolSizePowerOfTwo = 14
numNNServerThreadsPerModel = 1
"""


def point_to_gtp(pos: int) -> str:
    """Store index ``row * 19 + col`` (SGF ``(col, row)``, row 0 at the top) -> ``Q16``."""
    row, col = divmod(int(pos), BOARD_SIZE)
    if not 0 <= row < BOARD_SIZE:
        raise ValueError(f"not a board point: {pos}")
    return f"{GTP_COLUMNS[col]}{BOARD_SIZE - row}"


def gtp_to_point(move: str) -> int:
    col = GTP_COLUMNS.index(move[0].upper())
    row = BOARD_SIZE - int(move[1:])
    return row * BOARD_SIZE + col


def policy_index(pos: int) -> int:
    """KataGo's policy array is row-major from the top-left, like the store."""
    return int(pos)


def build_query(game_id: str, moves: np.ndarray, hd: int, turns: list[int]) -> dict:
    """One analysis-engine request that evaluates the positions *before* ``turns``."""
    return {
        "id": game_id,
        "moves": [["B" if t % 2 == 0 else "W", point_to_gtp(p)] for t, p in enumerate(moves)],
        "rules": "chinese",
        "komi": 0.5 if hd == 1 else 6.5,
        "boardXSize": BOARD_SIZE,
        "boardYSize": BOARD_SIZE,
        "analyzeTurns": turns,
        "maxVisits": 1,
        "includePolicy": True,
    }


def pick_turns(n_moves: int, plies: int, rng: np.random.Generator) -> list[int]:
    """``plies`` sorted turn numbers (0 = empty board), each followed by a real move."""
    if plies <= 0 or plies >= n_moves:
        return list(range(n_moves))
    return sorted(rng.choice(n_moves, size=plies, replace=False).tolist())


def played_move_stats(policy: list[float], move: int) -> tuple[float, int]:
    """Probability KataGo gave the move actually played, and its rank (0 = top)."""
    probs = np.asarray(policy[: BOARD_SIZE * BOARD_SIZE], dtype=np.float64)
    p = probs[policy_index(move)]
    return float(p), int((probs > p).sum())


def run(
    engine_cmd: list[str],
    queries: list[dict],
    moves: dict[str, np.ndarray],
    progress: int = 0,
) -> tuple:
    """Send every query, collect replies; returns (seconds, n_positions, feature rows)."""
    proc = subprocess.Popen(
        engine_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    expected = sum(len(q["analyzeTurns"]) for q in queries)
    rows = []
    try:
        # One warm-up position so model loading is not timed.
        warm = dict(queries[0], id="warmup", analyzeTurns=[0])
        proc.stdin.write(json.dumps(warm) + "\n")
        proc.stdin.flush()
        _read_reply(proc)
        started = time.perf_counter()
        # Send from a thread: the engine answers while we are still sending, and
        # writing everything before reading deadlocks once both pipe buffers fill.
        writer = threading.Thread(target=_send_all, args=(proc, queries), daemon=True)
        writer.start()
        for i in range(expected):
            reply = _read_reply(proc)
            turn = int(reply["turnNumber"])
            game_moves = moves[reply["id"]]
            p, rank = played_move_stats(reply["policy"], game_moves[turn])
            rows.append((reply["id"], turn, p, rank))
            if progress and (i + 1) % progress == 0:
                rate = (i + 1) / (time.perf_counter() - started)
                print(f"  {i + 1}/{expected} positions, {rate:.1f}/s", flush=True)
        elapsed = time.perf_counter() - started
        writer.join()
    finally:
        proc.stdin.close()
        proc.terminate()
        proc.wait(timeout=10)
    return elapsed, expected, rows


def _send_all(proc, queries: list[dict]) -> None:
    for query in queries:
        proc.stdin.write(json.dumps(query) + "\n")
    proc.stdin.flush()


def _read_reply(proc) -> dict:
    line = proc.stdout.readline()
    if not line:
        raise SystemExit("KataGo exited; run its command by hand to see why")
    reply = json.loads(line)
    if "error" in reply:
        raise SystemExit(f"KataGo error: {reply['error']}")
    if "warning" in reply and "turnNumber" not in reply:
        return _read_reply(proc)
    return reply


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--katago", required=True, help="katago executable")
    parser.add_argument("--model", required=True, help="network .bin.gz")
    parser.add_argument(
        "--config", type=Path, default=None, help="analysis config (default: generated)"
    )
    parser.add_argument("--store", type=Path, default=Path("data/processed/train"))
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--plies", type=int, default=32, help="positions per game; 0 = all")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="CSV of played-move policy stats")
    parser.add_argument("--progress", type=int, default=2000, help="print every N replies; 0 = off")
    parser.add_argument(
        "--engine-cmd", nargs="+", default=None, help=argparse.SUPPRESS
    )  # tests swap in a fake engine
    args = parser.parse_args()

    store = GameStore.open(args.store)
    rng = np.random.default_rng(args.seed)
    usable = np.flatnonzero((store.meta["hd"].to_numpy() <= 1) & (store.meta["n_moves"] > 1))
    rows = rng.choice(usable, size=min(args.games, len(usable)), replace=False)
    queries, moves = [], {}
    for r in rows:
        game_id = str(store.meta["game_id"].iat[r])
        game = np.asarray(store.moves(int(r)))
        moves[game_id] = game
        turns = pick_turns(len(game), args.plies, rng)
        queries.append(build_query(game_id, game, int(store.meta["hd"].iat[r]), turns))

    with tempfile.TemporaryDirectory() as tmp:
        config = args.config
        if config is None:
            config = Path(tmp) / "analysis.cfg"
            config.write_text(CONFIG.format(threads=args.threads, batch=args.batch))
        cmd = args.engine_cmd or [
            args.katago,
            "analysis",
            "-config",
            str(config),
            "-model",
            args.model,
        ]
        elapsed, n_positions, stats = run(cmd, queries, moves, progress=args.progress)

    rate = n_positions / max(elapsed, 1e-9)
    print(
        f"{n_positions} positions from {len(queries)} games in {elapsed:.1f} s: {rate:.1f} positions/s"
    )
    plies = args.plies if args.plies > 0 else int(store.meta["n_moves"].mean())
    for name, games in WORKLOADS.items():
        hours = games * plies / rate / 3600
        print(f"  {name} at {plies} positions/game: ~{hours:,.1f} h")
    probs = np.array([s[2] for s in stats])
    ranks = np.array([s[3] for s in stats])
    print(
        f"played move: mean policy p {probs.mean():.3f}, top-1 {np.mean(ranks == 0):.1%}, "
        f"top-5 {np.mean(ranks < 5):.1%}"
    )
    if args.out:
        import pandas as pd

        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(stats, columns=["game_id", "turn", "policy_p", "policy_rank"]).to_csv(
            args.out, index=False
        )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
