"""Command line entry point.

All real work is reachable as ``python -m gowho.cli <command> --config <yaml>``
so every machine runs exactly the same commands regardless of platform;
the Makefile is only a local convenience wrapper.

The ``if __name__ == "__main__"`` guard at the bottom is load-bearing: Windows
spawns DataLoader workers rather than forking, and every worker re-imports the
entry module.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import META_FILE, RANKS, GameStore, build_store
from .evaluate import accuracy_by_group, top_k_accuracy
from .localeval import LocalEvalSet, build_local_eval, load_questions
from .splits import build_splits, load_splits, players_in
from .utils.config import load_config
from .utils.logging import setup_logging
from .utils.seed import seed_everything


def cmd_build_dataset(cfg) -> None:
    """Pack the raw CSVs into the memmap store."""
    raw_dir = cfg.get_path("data.raw_dir")
    csv_paths = sorted(raw_dir.glob("train_*.csv"))
    if not csv_paths:
        raise SystemExit(f"no train_*.csv under {raw_dir}; run scripts/prepare_data.sh first")

    store = build_store(
        csv_paths,
        out_dir=cfg.get_path("data.store_dir"),
        chunk_size=cfg.dotted("data.chunk_size", 20_000),
        limit_per_file=cfg.dotted("data.limit_per_file", None),
    )
    log = setup_logging()
    # meta["rank"], not meta.rank -- the latter is DataFrame.rank.
    log.info(
        "games=%d players=%d ranks=%d",
        len(store),
        store.n_players,
        store.meta["rank"].nunique(),
    )


def cmd_make_splits(cfg) -> None:
    """Assign every player to train/val/test (8:1:1, stratified on eligibility)."""
    store = GameStore.open(cfg.get_path("data.store_dir"))
    build_splits(
        store,
        out_path=cfg.get_path("split.path"),
        ratios=tuple(cfg.dotted("split.ratios", [8, 1, 1])),
        n_candidates=cfg.dotted("eval.n_candidates", 400),
        min_candidate_games=(
            cfg.dotted("eval.gallery_size", 100) + max(cfg.dotted("eval.query_sizes", [20]))
        ),
        black_only=cfg.dotted("eval.black_only", True),
        seed=cfg.dotted("split.seed", 0),
    )


def cmd_make_eval(cfg) -> None:
    """Build the mock candidate pools and questions for val and test."""
    store = GameStore.open(cfg.get_path("data.store_dir"))
    splits = load_splits(cfg.get_path("split.path"))

    for split in ("val", "test"):
        build_local_eval(
            store,
            out_dir=cfg.get_path("eval.out_dir"),
            candidate_players=players_in(splits, split, candidates_only=True),
            split=split,
            gallery_size=cfg.dotted("eval.gallery_size"),
            query_sizes=tuple(cfg.dotted("eval.query_sizes")),
            questions_per_size=cfg.dotted("eval.questions_per_size"),
            black_only=cfg.dotted("eval.black_only", True),
            unique_answers=cfg.dotted("eval.unique_answers", False),
            seed=cfg.dotted("eval.seed", 0) + (0 if split == "val" else 1),
        )


def _run_ngram(cfg, log) -> tuple[object, np.ndarray, np.ndarray, np.ndarray, str]:
    """Fit the n-gram baseline on the local eval set and score its questions.

    Shared by :func:`cmd_ngram` and :func:`cmd_rank_eval` so the two commands
    cannot drift apart; both report the same all-ranks headline.

    Returns the fitted matcher, the score matrix, the true ``player_id`` per
    question, the per-question query size, and the split that was used.
    """
    from .baselines.ngram import OpeningNgramMatcher

    split = cfg.dotted("eval.run_on", "val")
    paths = LocalEvalSet.at(cfg.get_path("eval.out_dir"), split)
    if not paths.candidates_csv.exists():
        raise SystemExit(f"{paths.candidates_csv} missing; run `make eval-split` first")

    candidates = pd.read_csv(paths.candidates_csv)
    by_player = {
        pid: group["sgf_content"].tolist()
        for pid, group in candidates.groupby("player_id", sort=True)
    }
    log.info("fitting on %d candidates", len(by_player))

    matcher = OpeningNgramMatcher(
        n_opening=cfg.dotted("ngram.n_opening", 30),
        orders=tuple(cfg.dotted("ngram.orders", [1, 2, 3])),
        min_df=cfg.dotted("ngram.min_df", 2),
        sublinear_tf=cfg.dotted("ngram.sublinear_tf", True),
    ).fit(by_player)

    meta, question_sgfs = load_questions(paths.questions_csv)
    scores = matcher.score(question_sgfs)

    answers = pd.read_csv(paths.answers_csv)
    truth = answers.set_index("question_id").loc[meta["question_id"], "player_id"].to_numpy()
    return matcher, scores, truth, meta["num_games"].to_numpy(), split


def cmd_ngram(cfg) -> None:
    """Run the opening-ngram baseline against the local eval set."""
    log = setup_logging()
    matcher, scores, truth, query_sizes, split = _run_ngram(cfg, log)

    result = top_k_accuracy(scores, matcher.candidate_ids, truth, query_sizes=query_sizes)
    log.info("opening n-gram baseline [%s split]\n%s", split, result)


def _ranks_of(player_rank: pd.Series, player_ids, what: str) -> np.ndarray:
    """Look up each player's rank, naming the mismatch when the store is stale."""
    missing = [pid for pid in player_ids if pid not in player_rank.index]
    if missing:
        raise SystemExit(
            f"{len(missing)} {what} are absent from the game store "
            f"(first: {missing[0]}); data.store_dir and eval.out_dir are out of "
            "sync -- rebuild the eval set with `make eval-split`"
        )
    return np.asarray([player_rank[pid] for pid in player_ids])


def cmd_rank_eval(cfg) -> None:
    """Measure identification among players of the same rank."""
    log = setup_logging()
    # ranks live in the store, so check both inputs before the six-second fit
    store_dir = cfg.get_path("data.store_dir")
    if not (store_dir / META_FILE).exists():
        raise SystemExit(f"{store_dir / META_FILE} missing; run `make dataset` first")

    matcher, scores, truth, query_sizes, split = _run_ngram(cfg, log)

    store = GameStore.open(store_dir)
    player_rank = store.meta.drop_duplicates("player_id").set_index("player_id")["rank"]
    candidate_ranks = _ranks_of(player_rank, matcher.candidate_ids, "candidates")
    truth_ranks = _ranks_of(player_rank, truth, "answers")

    all_result = top_k_accuracy(scores, matcher.candidate_ids, truth, query_sizes=query_sizes)
    log.info("opening n-gram baseline [%s split, all ranks]\n%s", split, all_result)

    grouped = accuracy_by_group(
        scores,
        matcher.candidate_ids,
        truth,
        candidate_ranks,
        truth_ranks,
        query_sizes=query_sizes,
    )
    for rank in RANKS:
        if rank in grouped:
            log.info("same-rank players [%s]\n%s", rank, grouped[rank])
        else:
            log.info("same-rank players [%s]: no questions or candidates", rank)


def cmd_train(cfg) -> None:
    raise SystemExit(
        "training is not implemented yet -- that is the W2-W3 milestone.\n"
        "See docs/ROADMAP.md. The data pipeline, local eval protocol and the\n"
        "n-gram floor baseline (W1) are done and runnable today."
    )


COMMANDS = {
    "build-dataset": cmd_build_dataset,
    "make-splits": cmd_make_splits,
    "make-eval": cmd_make_eval,
    "ngram": cmd_ngram,
    "rank-eval": cmd_rank_eval,
    "train": cmd_train,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gowho", description=__doc__)
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set eval.gallery_size=40",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    setup_logging(args.log_level)
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.dotted("seed", 0))

    COMMANDS[args.command](cfg)
    return 0


if __name__ == "__main__":  # required on Windows (spawn), harmless elsewhere
    sys.exit(main())
