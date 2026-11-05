"""Predict the official test sets and write one submission CSV.

Runs the CNN prototype matcher, optionally fused with the opening n-gram, on
each (questions, candidates) pair -- Public and Private -- and concatenates the
Top-5 rankings into the single file AIdea accepts.

The official SGFs carry an ``HD[n]`` tag (``(;SZ[19]HD[0];B[..]...``), which the
parser accepts. ``--hd-prior-weight`` adds each candidate's smoothed handicap
rate as a soft bonus after the n-gram fusion, as ``cnn-eval`` does.

``--hungarian`` assumes each candidate answers exactly one question (true of
Public, which scored 1.0 that way): top_1 comes from the assignment that
maximises the summed final scores, and top_2..top_5 are the remaining
candidates ranked by the Sinkhorn-balanced scores (``gowho.matching.sinkhorn``
defaults), so a candidate another question clearly owns sinks down the list.

    python scripts/predict_official.py \
        --checkpoint runs/handicap_ep20/checkpoints/step_00482000.pt \
        --tests-dir data/raw_tests_20261030_extract/tests \
        --ngram-weight 0.2 --hd-prior-weight 0.05 --hungarian \
        --out runs/submissions/submission.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from gowho.baselines.ngram import OpeningNgramMatcher
from gowho.localeval import load_questions
from gowho.matching import (
    apply_handicap_prior,
    fuse_scores,
    handicap_log_likelihood,
    sinkhorn,
)
from gowho.models.inference import encode_sgfs, group_means, load_checkpoint, normalize
from gowho.sgf import parse_handicap
from gowho.utils.device import resolve_device
from gowho.utils.logging import get_logger, setup_logging

SETS = {
    "pub": ("player_identification_test_public.csv", "player_identification_candidates_public.csv"),
    "priv": (
        "player_identification_test_private.csv",
        "player_identification_candidates_private.csv",
    ),
}


def handicaps(sgfs: list[str], label: str) -> list[int]:
    values = [parse_handicap(sgf) for sgf in sgfs]
    if any(value is None for value in values):
        raise SystemExit(f"{label}: an SGF has no HD tag")
    return values


def hungarian_top5(scores: np.ndarray) -> np.ndarray:
    """Top-5 column indices: top_1 from a one-to-one assignment, the rest by Sinkhorn."""
    if scores.shape[0] != scores.shape[1]:
        raise SystemExit(f"--hungarian needs a square score matrix, got {scores.shape}")
    rows, cols = linear_sum_assignment(scores, maximize=True)
    assigned = np.empty(len(scores), dtype=np.int64)
    assigned[rows] = cols
    ranked = np.argsort(-sinkhorn(scores), axis=1)
    order = np.empty((len(scores), 5), dtype=np.int64)
    for i, row in enumerate(ranked):
        order[i, 0] = assigned[i]
        order[i, 1:] = row[row != assigned[i]][:4]
    return order


def predict_set(model, spec, device, questions_csv: Path, candidates_csv: Path, args, log):
    candidates = pd.read_csv(candidates_csv)
    galleries = list(candidates.groupby("player_id", sort=True))
    candidate_ids = np.array([pid for pid, _ in galleries])
    gallery_sgfs = [g["sgf_content"].tolist() for _, g in galleries]
    gallery_colors = [g["color"].tolist() for _, g in galleries]

    meta, question_sgfs, question_colors = load_questions(questions_csv)
    counts = [len(games) for games in question_sgfs]
    log.info(
        "%s: %d questions (%d games), %d candidates (%d games)",
        questions_csv.name,
        len(meta),
        sum(counts),
        len(candidate_ids),
        len(candidates),
    )

    kwargs = {
        "spec": spec,
        "device": device,
        "batch_size": args.batch_size,
        "samples": args.ply_samples,
        "seed": args.seed,
    }
    flat = [s for games in gallery_sgfs for s in games]
    flat_colors = [c for games in gallery_colors for c in games]
    prototypes = group_means(
        encode_sgfs(model, flat, colors=flat_colors, **kwargs), [len(g) for g in gallery_sgfs]
    )
    flat = [s for games in question_sgfs for s in games]
    flat_colors = [c for games in question_colors for c in games]
    queries = group_means(
        normalize(encode_sgfs(model, flat, colors=flat_colors, raw=True, **kwargs)), counts
    )
    scores = cnn = queries @ prototypes.T

    if args.ngram_weight > 0:
        matcher = OpeningNgramMatcher(
            n_opening=30, orders=(1, 2, 3), min_df=2, sublinear_tf=True
        ).fit(dict(zip(candidate_ids, gallery_sgfs)))
        if not np.array_equal(
            np.asarray(matcher.candidate_ids, dtype=str), candidate_ids.astype(str)
        ):
            raise SystemExit("n-gram candidates are not in the CNN's order")
        ngram = matcher.score(question_sgfs, query_aggregation="mean")
        scores = fuse_scores(
            ngram, cnn, ngram_weight=args.ngram_weight, cnn_weight=1 - args.ngram_weight
        )
        agree = (ngram.argmax(1) == cnn.argmax(1)).mean()
        log.info("  n-gram vs CNN Top-1 agreement %.1f%%", agree * 100)

    if args.hd_prior_weight > 0:
        loglik = handicap_log_likelihood(
            [handicaps(games, "questions") for games in question_sgfs],
            [handicaps(games, "candidates") for games in gallery_sgfs],
            prior_strength=args.hd_prior_strength,
        )
        before = scores.argmax(1)
        scores = apply_handicap_prior(scores, loglik, args.hd_prior_weight)
        log.info(
            "  HD prior changed Top-1 on %.1f%% of questions",
            (scores.argmax(1) != before).mean() * 100,
        )

    order = np.argsort(-scores, axis=1)[:, :5]
    if args.hungarian:
        greedy_top1 = order[:, 0]
        order = hungarian_top5(scores)
        log.info(
            "  Hungarian changed Top-1 on %d questions (greedy Top-1 had %d distinct candidates)",
            int((order[:, 0] != greedy_top1).sum()),
            len(np.unique(greedy_top1)),
        )
    table = pd.DataFrame(candidate_ids[order], columns=[f"top_{i}" for i in range(1, 6)])
    table.insert(0, "question_id", meta["question_id"].to_numpy())
    top1_changed = (scores.argmax(1) != cnn.argmax(1)).mean()
    log.info("  fusion changed Top-1 on %.1f%% of questions", top1_changed * 100)
    return table, cnn, scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tests-dir", type=Path, required=True)
    parser.add_argument("--ngram-weight", type=float, default=0.15)
    parser.add_argument("--hd-prior-weight", type=float, default=0.0)
    parser.add_argument("--hd-prior-strength", type=float, default=2.0)
    parser.add_argument(
        "--hungarian", action="store_true", help="one question per candidate for top_1"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ply-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    setup_logging("INFO")
    log = get_logger()
    started = time.time()
    device = resolve_device("auto")
    model, spec = load_checkpoint(args.checkpoint, device)
    log.info("checkpoint %s, spec %s", args.checkpoint, spec)

    tables = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for prefix, (questions, candidates) in SETS.items():
        table, cnn, fused = predict_set(
            model, spec, device, args.tests_dir / questions, args.tests_dir / candidates, args, log
        )
        np.savez(args.out.with_name(f"{args.out.stem}_{prefix}_scores.npz"), cnn=cnn, fused=fused)
        bad = ~table["question_id"].str.startswith(f"{prefix}_q_") | ~table.iloc[:, 1:].apply(
            lambda col: col.str.startswith(f"{prefix}_p_")
        ).all(axis=1)
        if bad.any():
            raise SystemExit(f"{prefix}: {int(bad.sum())} rows have mismatched prefixes")
        tables.append(table)

    submission = pd.concat(tables, ignore_index=True)
    sample = pd.read_csv(args.tests_dir / "sample_submission_player.csv")
    if list(submission.columns) != list(sample.columns):
        raise SystemExit(f"columns {list(submission.columns)} != sample {list(sample.columns)}")
    if set(submission["question_id"]) != set(sample["question_id"]) or len(submission) != len(
        sample
    ):
        raise SystemExit("question ids do not match the sample submission")
    if (submission.iloc[:, 1:].nunique(axis=1) != 5).any():
        raise SystemExit("some rows have duplicate candidates")
    submission = submission.set_index("question_id").loc[sample["question_id"]].reset_index()
    submission.to_csv(args.out, index=False)
    log.info(
        "wrote %d rows to %s in %.1f min", len(submission), args.out, (time.time() - started) / 60
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
