"""Predict the official test sets and write one submission CSV.

Runs the CNN prototype matcher, optionally fused with the opening n-gram, on
each (questions, candidates) pair and concatenates the Top-5 rankings into the
single file AIdea accepts. The 2026-11-08 package holds two test sets, each with
Public and Private halves:

* original (``pub_`` / ``priv_``): 400 candidates x 100 black games, questions
  of 5 / 10 / 15 / 20 black games;
* added (``pub2_`` / ``priv2_``): 600 candidates x 10 games, questions of
  1 / 2 / 3 / 5 games, both colours.

The two sets differ enough that ``--ngram-weight2`` / ``--hd-prior-weight2``
tune the added set separately (they default to the original set's values), and
``--ngram-own-moves2`` switches its n-gram to the player's own colour-tagged
moves (see ``gowho.baselines.ngram``), since half its games are white.
``--colour-shrinkage2`` / ``--hub-weight2`` / ``--ply-samples2`` switch the
added set's CNN scoring to same-colour prototypes with a gallery hubness
penalty (``gowho.matching``) and more ply draws per game; on the
600-candidate mock (since replaced by ``configs/local_eval.yaml``) those took the score from
0.655 to 0.704, while the n-gram stopped helping on top of them. A
tests directory without the ``*2_*`` files (the 20261030 package) predicts the
original set alone against ``sample_submission_player.csv``.

``--rule2 KEY=VALUE ...`` replaces the added set's CNN scoring with a
``gowho.scoring.Rule`` -- the same tokens ``scripts/score_lab.py`` prints, so
what was measured on the mock set is what is submitted. ``--rule2`` alone is
the current rule (colour prototypes, shrinkage 10, hub penalty 0.5); add e.g.
``krecip_k=5`` or ``shrinkage=1=5,2=10,3=10,5=20``. With it,
``--stratified2`` walks each game's plies without repeats,
``--extra-checkpoints2`` averages the z-normalised scores of more checkpoints
(e.g. other epochs), and ``backend=wccn`` needs ``--background2`` (one
``scripts/background_embeddings.py`` file per checkpoint, in the same order).
CSLS and k-reciprocal look at the other questions of the same file, so Public
and Private are always scored separately.

The official SGFs carry an ``HD[n]`` tag (``(;SZ[19]HD[0];B[..]...``), which the
parser accepts. ``--hd-prior-weight`` adds each candidate's smoothed handicap
rate as a soft bonus after the n-gram fusion, as ``cnn-eval`` does.

``--hungarian`` assumes each candidate answers exactly one question (true of
the original Public, which scored 1.0 that way) and so applies to the original
set only; the added set's README says a player may answer several questions
and some answer none. top_1 comes from the assignment that
maximises the summed final scores, and top_2..top_5 are the remaining
candidates ranked by the Sinkhorn-balanced scores (``gowho.matching.sinkhorn``
defaults), so a candidate another question clearly owns sinks down the list.

    python scripts/predict_official.py \
        --checkpoint runs/handicap_ep20/checkpoints/step_00482000.pt \
        --tests-dir data/raw_tests_20261108_extract/tests \
        --ngram-weight 0.2 --hd-prior-weight 0.05 --hungarian \
        --ngram-weight2 0 --hd-prior-weight2 0 \
        --ply-samples2 4 --colour-shrinkage2 10 --hub-weight2 0.5 \
        --out runs/submissions/submission.csv

    # the same, with a rule from score_lab and a two-epoch ensemble
    python scripts/predict_official.py ... --ply-samples2 4 --stratified2 \
        --rule2 krecip_k=5 --extra-checkpoints2 runs/handicap_split2/checkpoints/step_00651636.pt \
        --out runs/submissions/submission_rule.csv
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
    colour_prototypes,
    fit_backend,
    fuse_scores,
    gallery_hubness,
    handicap_log_likelihood,
    score_colour_prototypes,
    sinkhorn,
)
from gowho.models.inference import encode_sgfs, group_means, load_checkpoint, normalize
from gowho.scoring import ScoringInputs, describe_rules, parse_rule_tokens, score_by_size
from gowho.sgf import parse_handicap
from gowho.utils.device import resolve_device
from gowho.utils.logging import get_logger, setup_logging

# prefix -> (questions file, candidates file, belongs to the added set)
SETS = {
    "pub": (
        "player_identification_test_public.csv",
        "player_identification_candidates_public.csv",
        False,
    ),
    "priv": (
        "player_identification_test_private.csv",
        "player_identification_candidates_private.csv",
        False,
    ),
    "pub2": (
        "player_identification_test2_public.csv",
        "player_identification_candidates2_public.csv",
        True,
    ),
    "priv2": (
        "player_identification_test2_private.csv",
        "player_identification_candidates2_private.csv",
        True,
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


def rule_scores(
    models: list,
    gallery_sgfs: list[list[str]],
    gallery_colors: list[list[str]],
    question_sgfs: list[list[str]],
    question_colors: list[list[str]],
    rule_tokens: list[str],
    backgrounds: list[Path] | None,
    log,
    **encode_kwargs,
) -> np.ndarray:
    """Scores under a ``gowho.scoring`` rule, averaged over ``models`` (a checkpoint ensemble)."""
    counts = np.array([len(games) for games in question_sgfs])
    rules = parse_rule_tokens(rule_tokens, sorted(int(s) for s in np.unique(counts)))
    log.info("  rule: %s over %d checkpoint(s)", describe_rules(rules), len(models))
    wants_backend = {r.backend for r in rules.values()} - {"none"}
    if len(wants_backend) > 1:
        raise SystemExit("one backend kind per run, please")
    if wants_backend and (not backgrounds or len(backgrounds) != len(models)):
        raise SystemExit(
            f"backend={wants_backend.pop()} needs one --background2 file per checkpoint"
        )

    gallery_flat = [s for games in gallery_sgfs for s in games]
    gallery_col = [c for games in gallery_colors for c in games]
    query_flat = [s for games in question_sgfs for s in games]
    query_col = [c for games in question_colors for c in games]
    common = {
        "owner": np.repeat(np.arange(len(gallery_sgfs)), [len(g) for g in gallery_sgfs]),
        "gallery_black": np.array([c == "B" for c in gallery_col]),
        "question": np.repeat(np.arange(len(counts)), counts),
        "query_black": np.array([c == "B" for c in query_col]),
        "n_candidates": len(gallery_sgfs),
        "gallery_hd": np.array(handicaps(gallery_flat, "candidates")),
        "query_hd": np.array(handicaps(query_flat, "questions")),
    }
    inputs, backends = [], []
    for i, (model, spec) in enumerate(models):
        kwargs = {"spec": spec, **encode_kwargs}
        inputs.append(
            ScoringInputs(
                gallery=encode_sgfs(model, gallery_flat, colors=gallery_col, **kwargs),
                queries=encode_sgfs(model, query_flat, colors=query_col, **kwargs),
                **common,
            )
        )
        if wants_backend:
            data = np.load(backgrounds[i])
            kind = next(iter(wants_backend))
            dims = int(next(iter(rules.values())).lda_dims)
            backends.append(
                fit_backend(
                    data["embeddings"].astype(np.float32), data["owner"], kind=kind, dims=dims
                )
            )
    return score_by_size(inputs, counts, rules, backends or None)


def predict_set(
    model,
    spec,
    device,
    questions_csv: Path,
    candidates_csv: Path,
    args,
    log,
    *,
    ngram_weight: float,
    ngram_own_moves: bool,
    hd_prior_weight: float,
    hungarian: bool,
    ply_samples: int,
    colour_shrinkage: float | None,
    hub_k: int,
    hub_weight: float,
    rule_tokens: list[str] | None = None,
    extra_models: list | None = None,
    backgrounds: list[Path] | None = None,
    stratified: bool = False,
):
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
        "samples": ply_samples,
        "seed": args.seed,
    }
    if rule_tokens is not None:
        scores = cnn = rule_scores(
            [(model, spec)] + list(extra_models or []),
            gallery_sgfs,
            gallery_colors,
            question_sgfs,
            question_colors,
            rule_tokens,
            backgrounds,
            log,
            device=device,
            batch_size=args.batch_size,
            samples=ply_samples,
            seed=args.seed,
            stratified=stratified,
        )
    else:
        flat = [s for games in gallery_sgfs for s in games]
        flat_colors = [c for games in gallery_colors for c in games]
        gallery = encode_sgfs(model, flat, colors=flat_colors, **kwargs)
        flat = [s for games in question_sgfs for s in games]
        flat_colors = [c for games in question_colors for c in games]
        if colour_shrinkage is None:
            prototypes = group_means(gallery, [len(g) for g in gallery_sgfs])
            queries = group_means(
                normalize(encode_sgfs(model, flat, colors=flat_colors, raw=True, **kwargs)), counts
            )
            scores = cnn = queries @ prototypes.T
        else:
            owner = np.repeat(np.arange(len(gallery_sgfs)), [len(g) for g in gallery_sgfs])
            gallery_black = np.array([c == "B" for games in gallery_colors for c in games])
            protos = colour_prototypes(
                gallery, owner, gallery_black, len(gallery_sgfs), shrinkage=colour_shrinkage
            )
            queries = encode_sgfs(model, flat, colors=flat_colors, **kwargs)
            scores = score_colour_prototypes(
                queries,
                np.array([c == "B" for c in flat_colors]),
                protos,
                np.repeat(np.arange(len(counts)), counts),
            )
            if hub_weight > 0:
                scores = scores - hub_weight * gallery_hubness(
                    gallery, owner, gallery_black, protos, k=hub_k
                )
            cnn = scores

    if ngram_weight > 0:
        matcher = OpeningNgramMatcher(
            n_opening=30, orders=(1, 2, 3), min_df=2, sublinear_tf=True, own_moves=ngram_own_moves
        ).fit(dict(zip(candidate_ids, gallery_sgfs)), dict(zip(candidate_ids, gallery_colors)))
        if not np.array_equal(
            np.asarray(matcher.candidate_ids, dtype=str), candidate_ids.astype(str)
        ):
            raise SystemExit("n-gram candidates are not in the CNN's order")
        ngram = matcher.score(
            question_sgfs, query_aggregation="mean", question_colors=question_colors
        )
        scores = fuse_scores(ngram, cnn, ngram_weight=ngram_weight, cnn_weight=1 - ngram_weight)
        agree = (ngram.argmax(1) == cnn.argmax(1)).mean()
        log.info("  n-gram vs CNN Top-1 agreement %.1f%%", agree * 100)

    if hd_prior_weight > 0:
        loglik = handicap_log_likelihood(
            [handicaps(games, "questions") for games in question_sgfs],
            [handicaps(games, "candidates") for games in gallery_sgfs],
            prior_strength=args.hd_prior_strength,
        )
        before = scores.argmax(1)
        scores = apply_handicap_prior(scores, loglik, hd_prior_weight)
        log.info(
            "  HD prior changed Top-1 on %.1f%% of questions",
            (scores.argmax(1) != before).mean() * 100,
        )

    order = np.argsort(-scores, axis=1)[:, :5]
    if hungarian:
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
        "--ngram-weight2", type=float, default=None, help="added set; default --ngram-weight"
    )
    parser.add_argument(
        "--ngram-own-moves2",
        action="store_true",
        help="added set: n-gram over the player's own moves, colour-tagged",
    )
    parser.add_argument(
        "--hd-prior-weight2", type=float, default=None, help="added set; default --hd-prior-weight"
    )
    parser.add_argument(
        "--hungarian",
        action="store_true",
        help="one question per candidate for top_1 (original set only)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ply-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ply-samples2", type=int, default=1, help="added set's --ply-samples")
    parser.add_argument(
        "--colour-shrinkage2",
        type=float,
        default=None,
        help="added set: score each query game against the same-colour prototype, "
        "shrunk towards the all-game mean with this many pseudo-games (off by default)",
    )
    parser.add_argument(
        "--hub-weight2",
        type=float,
        default=0.0,
        help="added set: subtract this times gowho.matching.gallery_hubness "
        "(needs --colour-shrinkage2)",
    )
    parser.add_argument("--hub-k2", type=int, default=30)
    parser.add_argument(
        "--rule2",
        nargs="*",
        default=None,
        metavar="KEY=VALUE",
        help="added set: score with a gowho.scoring rule (score_lab prints the tokens); "
        "alone = the current colour/hub rule",
    )
    parser.add_argument(
        "--stratified2", action="store_true", help="added set (with --rule2): stratified ply draws"
    )
    parser.add_argument(
        "--extra-checkpoints2",
        type=Path,
        nargs="+",
        default=[],
        help="added set (with --rule2): more checkpoints whose z-normalised scores are averaged",
    )
    parser.add_argument(
        "--background2",
        type=Path,
        nargs="+",
        default=None,
        help="added set (with --rule2 backend=...): background_embeddings.py output per checkpoint",
    )
    args = parser.parse_args()
    if args.hub_weight2 > 0 and args.colour_shrinkage2 is None:
        parser.error("--hub-weight2 needs --colour-shrinkage2")
    if args.rule2 is None and (args.stratified2 or args.extra_checkpoints2 or args.background2):
        parser.error("--stratified2/--extra-checkpoints2/--background2 need --rule2")
    if args.rule2 is not None and (args.colour_shrinkage2 is not None or args.hub_weight2 > 0):
        parser.error("--rule2 replaces --colour-shrinkage2/--hub-weight2; put them in the rule")

    setup_logging("INFO")
    log = get_logger()
    started = time.time()
    device = resolve_device("auto")
    model, spec = load_checkpoint(args.checkpoint, device)
    log.info("checkpoint %s, spec %s", args.checkpoint, spec)
    extra_models = [load_checkpoint(path, device) for path in args.extra_checkpoints2]

    has_added = (args.tests_dir / SETS["pub2"][0]).exists()
    sample_name = "sample_submission_player_v2.csv" if has_added else "sample_submission_player.csv"
    log.info("added test set %s", "found" if has_added else "absent; predicting the original only")
    ngram_weight2 = args.ngram_weight if args.ngram_weight2 is None else args.ngram_weight2
    hd_prior_weight2 = (
        args.hd_prior_weight if args.hd_prior_weight2 is None else args.hd_prior_weight2
    )

    tables = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for prefix, (questions, candidates, added) in SETS.items():
        if added and not has_added:
            continue
        settings = {
            "ngram_weight": ngram_weight2 if added else args.ngram_weight,
            "ngram_own_moves": added and args.ngram_own_moves2,
            "hd_prior_weight": hd_prior_weight2 if added else args.hd_prior_weight,
            "hungarian": args.hungarian and not added,
            "ply_samples": args.ply_samples2 if added else args.ply_samples,
            "colour_shrinkage": args.colour_shrinkage2 if added else None,
            "hub_k": args.hub_k2,
            "hub_weight": args.hub_weight2 if added else 0.0,
        }
        if added and args.rule2 is not None:
            settings.update(
                rule_tokens=args.rule2,
                extra_models=extra_models,
                backgrounds=args.background2,
                stratified=args.stratified2,
            )
        log.info("[%s] %s", prefix, settings)
        table, cnn, fused = predict_set(
            model,
            spec,
            device,
            args.tests_dir / questions,
            args.tests_dir / candidates,
            args,
            log,
            **settings,
        )
        np.savez(args.out.with_name(f"{args.out.stem}_{prefix}_scores.npz"), cnn=cnn, fused=fused)
        picks = table.iloc[:, 1:].to_numpy().astype(str)
        bad = ~table["question_id"].str.startswith(f"{prefix}_q_") | ~np.char.startswith(
            picks, f"{prefix}_p_"
        ).all(axis=1)
        if bad.any():
            raise SystemExit(f"{prefix}: {int(bad.sum())} rows have mismatched prefixes")
        tables.append(table)

    submission = pd.concat(tables, ignore_index=True)
    sample = pd.read_csv(args.tests_dir / sample_name)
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
