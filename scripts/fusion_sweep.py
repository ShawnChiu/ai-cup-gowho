"""Sweep n-gram/CNN fusion weights across the local eval sets.

`cnn-eval --set ensemble.ngram_scores_path=...` scores one weight on one eval
set per run, re-encoding the whole gallery each time. The fused ranking only
depends on the two score matrices, so this script builds each matrix once and
re-weights them in memory (the handicap prior, `--hd-weights`, is added on top
of the fused z-scores exactly as `cnn-eval --set eval.hd_prior_weight=...` does):

    eval set (gallery size)  x  ngram_weight  x  hd_weight  x  query games {5, 10, 15, 20}  x  Top-{1,5}

`cnn_weight` is always ``1 - ngram_weight``. Scores are fused by
`gowho.matching.fuse_scores` with row-wise z-scores, exactly as `cnn-eval` does.
The two endpoints are the single models: ``ngram_weight=0`` must reproduce the
CNN column of docs/results.md and ``ngram_weight=1`` the n-gram one.

With any non-zero ``--hd-weights``, rows with ``scorer=hd_only`` rank by the
handicap log-likelihood alone (ties broken at random), as a measure of how much
signal the HD tags carry by themselves.

The CNN side follows `epoch_sweep.py`: one encode of the largest gallery, every
smaller gallery sliced from it. The n-gram side goes through the same code path
as the `ngram` command, so it cannot drift from the baseline numbers.

    python scripts/fusion_sweep.py
    python scripts/fusion_sweep.py --checkpoint runs/cnn_10ep/checkpoints/step_00167000.pt \
        --eval-dirs data/interim/local_eval_g30_big data/interim/local_eval_g10_big \
        --weights 0 0.1 0.2 0.3 --hd-weights 0 0.05 0.1
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from epoch_sweep import load_galleries, load_query, shared_source

from gowho.cli import _run_ngram
from gowho.evaluate import top_k_accuracy
from gowho.matching import apply_handicap_prior, fuse_scores, handicap_log_likelihood
from gowho.models.inference import encode_sgfs, group_means, load_checkpoint, normalize
from gowho.sgf import parse_handicap
from gowho.utils.config import load_config
from gowho.utils.device import resolve_device
from gowho.utils.logging import get_logger, setup_logging

DEFAULT_EVAL_DIRS = [
    Path("data/interim") / name
    for name in (
        "local_eval",
        "local_eval_g30",
        "local_eval_g10",
        "local_eval_g7",
        "local_eval_g5",
        "local_eval_g1",
        "local_eval_g100_big",
        "local_eval_g30_big",
        "local_eval_g10_big",
        "local_eval_g5_big",
    )
]
# The CNN leads everywhere, so the grid is densest where n-gram is a light correction.
DEFAULT_WEIGHTS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]


def handicaps(sgfs: list[str], label: str) -> np.ndarray:
    values = [parse_handicap(sgf) for sgf in sgfs]
    if any(value is None for value in values):
        raise SystemExit(f"{label}: an SGF has no HD tag; rebuild it from an HD-aware store")
    return np.array(values, dtype=np.int64)


def breakdown_rows(result, **fields) -> list[dict]:
    """One CSV row per query size of ``result``, each prefixed with ``fields``."""
    return [
        {
            **fields,
            "query_games": query_size,
            "top1": cell["top1"],
            "top5": cell["top5"],
            "score": cell["score"],
            "n": int(cell["n"]),
        }
        for query_size, cell in sorted(result.by_query_size.items())
    ]


def ngram_scores(
    config: Path, eval_dir: Path, split: str, candidate_ids: np.ndarray, meta: pd.DataFrame, log
):
    """The `ngram` command's score matrix, checked against the CNN's row and column order."""
    cfg = load_config(
        config, overrides=[f"eval.out_dir={eval_dir.as_posix()}", f"eval.run_on={split}"]
    )
    matcher, scores, truth, _, _ = _run_ngram(cfg, log)
    if not np.array_equal(np.asarray(matcher.candidate_ids, dtype=str), candidate_ids.astype(str)):
        raise SystemExit(f"{eval_dir}: n-gram candidates are not in the CNN's order")
    if not np.array_equal(np.asarray(truth, dtype=str), meta["truth"].to_numpy(dtype=str)):
        raise SystemExit(f"{eval_dir}: n-gram questions are not in the CNN's order")
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("runs/cnn_10ep/checkpoints/step_00167000.pt")
    )
    parser.add_argument("--eval-dirs", type=Path, nargs="+", default=DEFAULT_EVAL_DIRS)
    parser.add_argument("--ngram-config", type=Path, default=Path("configs/ngram.yaml"))
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=DEFAULT_WEIGHTS,
        help="ngram_weight values in [0, 1]",
    )
    parser.add_argument(
        "--hd-weights",
        type=float,
        nargs="+",
        default=[0.0],
        help="handicap prior weights, added to the fused z-scores",
    )
    parser.add_argument("--hd-prior-strength", type=float, default=2.0)
    parser.add_argument("--split", default="val")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ply-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if any(not 0 <= weight <= 1 for weight in args.weights):
        raise SystemExit(f"weights must lie in [0, 1], got {args.weights}")
    if any(weight < 0 for weight in args.hd_weights):
        raise SystemExit(f"hd weights must be non-negative, got {args.hd_weights}")
    use_hd = any(weight > 0 for weight in args.hd_weights)
    setup_logging("INFO")
    log = get_logger()
    run_dir = (
        args.checkpoint.parent.parent
        if args.checkpoint.parent.name == "checkpoints"
        else args.checkpoint.parent
    )
    out_path = args.out or run_dir / f"fusion_sweep_{args.split}.csv"
    device = resolve_device("auto")

    galleries = load_galleries(args.eval_dirs, args.split)
    ids_full, gallery_sgfs, gallery_colors, size_full = galleries[shared_source(galleries)]
    gallery_sizes = {eval_dir.name: galleries[eval_dir][3] for eval_dir in args.eval_dirs}
    queries = {eval_dir.name: load_query(eval_dir, args.split) for eval_dir in args.eval_dirs}

    started = time.time()
    model, spec = load_checkpoint(args.checkpoint, device)
    encode_kwargs = {
        "spec": spec,
        "device": device,
        "batch_size": args.batch_size,
        "samples": args.ply_samples,
        "seed": args.seed,
    }
    log.info("encoding %d gallery games from %s", len(gallery_sgfs), args.checkpoint)
    gallery = encode_sgfs(model, gallery_sgfs, colors=gallery_colors, **encode_kwargs)
    gallery = gallery.reshape(len(ids_full), size_full, -1)
    prototypes = {
        size: normalize(gallery[:, :size].mean(axis=1)) for size in set(gallery_sizes.values())
    }

    gallery_hd = handicaps(gallery_sgfs, "candidates") if use_hd else None

    rows: list[dict] = []
    for eval_dir in args.eval_dirs:
        name = eval_dir.name
        meta, sgfs, colors, counts = queries[name]
        size = gallery_sizes[name]
        embeddings = group_means(encode_sgfs(model, sgfs, colors=colors, **encode_kwargs), counts)
        cnn = embeddings @ prototypes[size].T
        ngram = ngram_scores(args.ngram_config, eval_dir, args.split, ids_full, meta, log)

        def record(scores, scorer, ngram_weight, hd_weight, *, name=name, size=size, meta=meta):
            result = top_k_accuracy(
                scores,
                ids_full,
                meta["truth"].to_numpy(),
                query_sizes=meta["num_games"].to_numpy(),
            )
            rows.extend(
                breakdown_rows(
                    result,
                    eval_set=name,
                    gallery=size,
                    scorer=scorer,
                    ngram_weight=ngram_weight,
                    cnn_weight=1 - ngram_weight if scorer == "fused" else 0.0,
                    hd_weight=hd_weight,
                )
            )
            return result

        loglik = None
        if use_hd:
            query_hd = np.split(handicaps(sgfs, f"{name} questions"), np.cumsum(counts)[:-1])
            candidate_hd = gallery_hd.reshape(len(ids_full), size_full)[:, :size]
            loglik = handicap_log_likelihood(
                query_hd, candidate_hd, prior_strength=args.hd_prior_strength
            )
            # Candidates with the same counts tie exactly; a fixed jitter breaks
            # ties at random instead of by column order.
            jitter = np.random.default_rng(args.seed).uniform(0, 1e-6, size=loglik.shape)
            result = record(loglik + jitter, "hd_only", 0.0, 1.0)
            log.info("%s HD only: %s", name, result)

        for weight in args.weights:
            fused = fuse_scores(ngram, cnn, ngram_weight=weight, cnn_weight=1 - weight)
            for hd_weight in args.hd_weights:
                scores = fused if loglik is None else apply_handicap_prior(fused, loglik, hd_weight)
                result = record(scores, "fused", weight, hd_weight)
                log.info("%s ngram_weight=%.2f hd_weight=%.3f: %s", name, weight, hd_weight, result)
        pd.DataFrame(rows).to_csv(out_path, index=False)

    frame = pd.DataFrame(rows)
    frame["hits"] = frame["top1"] * frame["n"]
    for scorer, part in frame.groupby("scorer", sort=False):
        overall = part.groupby(["eval_set", "ngram_weight", "hd_weight"], sort=False)[
            ["hits", "n"]
        ].sum()
        table = (overall["hits"] / overall["n"] * 100).unstack("hd_weight")
        log.info("[%s] overall Top-1 %% by hd_weight\n%s", scorer, table.round(2).to_string())
    log.info("wrote %d rows to %s in %.1f min", len(rows), out_path, (time.time() - started) / 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
