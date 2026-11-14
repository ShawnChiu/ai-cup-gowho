"""Try scoring rules on cached embeddings: seconds per run, no encoder needed.

Reads one or more ``scripts/cache_embeddings.py`` outputs and prints the
official score by question colour x query size, plus Top-1/Top-5. Several
caches (e.g. different epochs) are scored separately with the same rule and
their z-normalised scores averaged: a checkpoint ensemble.

Methods (``--method``):

``colour``  same-colour prototypes shrunk towards the all-game mean (the
            current submission rule; ``--shrinkage``)
``mean``    one prototype per candidate from all their games
``pairwise`` every query game against every gallery game, mean of the top
            ``--pairwise-k`` matches per candidate
``probe``   logistic regression on the gallery (``--probe-c``)

then ``--pool mean|softmax_mean|z_mean`` (``--temperature``) folds a
question's games,
``--hub-weight``/``--hub-k`` subtract the gallery hub penalty per game,
``--znorm`` standardises each question's row, and ``--hd-weight`` /
``--hd-strength`` add the handicap-rate prior.

Any numeric option takes either one value or one per query size, e.g.
``--shrinkage 1=5,2=10,3=10,5=20``. ``--sweep NAME=v1,v2,...`` scores every
value of one option and prints the best per query size; ``--draws`` can be
swept too. Tune on val, confirm once on test: the best-per-size picks are
chosen on the same questions they are scored on.

    python scripts/score_lab.py --cache data/interim/v2/cache/split2_ep20_val.npz
    python scripts/score_lab.py --cache c.npz --sweep shrinkage=0,2,5,10,20,40
    python scripts/score_lab.py --cache c.npz --pool softmax_mean --sweep temperature=0.02,0.05,0.1
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from gowho.evaluate import colour_group, score_table, top_k_accuracy
from gowho.matching import (
    colour_game_scores,
    colour_prototypes,
    gallery_hubness,
    handicap_log_likelihood,
    l2_normalize,
    linear_probe_scores,
    pool_questions,
    prototypes,
    score_pairwise,
    znorm_rows,
)

NUMERIC = (
    "draws",
    "shrinkage",
    "hub_weight",
    "hub_k",
    "temperature",
    "hd_weight",
    "hd_strength",
    "pairwise_k",
    "probe_c",
)


@dataclass(frozen=True)
class Rule:
    method: str = "colour"
    pool: str = "mean"
    znorm: bool = False
    draws: float = 0  # 0 = every cached draw
    shrinkage: float = 10.0
    hub_weight: float = 0.5
    hub_k: float = 30
    temperature: float = 0.05
    hd_weight: float = 0.0
    hd_strength: float = 2.0
    pairwise_k: float = 3
    probe_c: float = 1.0


class Cache:
    def __init__(self, path: Path) -> None:
        data = np.load(path)
        self.path = path
        self.gallery_draws = data["gallery"].astype(np.float32)
        self.query_draws = data["queries"].astype(np.float32)
        self.owner = data["gallery_owner"]
        self.gallery_black = data["gallery_black"]
        self.gallery_hd = data["gallery_hd"]
        self.question = data["query_question"]
        self.query_black = data["query_black"]
        self.query_hd = data["query_hd"]
        self.question_ids = data["question_ids"]
        self.num_games = data["num_games"]
        self.truth = data["truth"]
        self.candidate_ids = data["candidate_ids"]
        self.n_candidates = len(self.candidate_ids)
        self.groups = np.array(
            [
                colour_group(["B" if b else "W" for b in self.query_black[self.question == q]])
                for q in range(len(self.num_games))
            ]
        )
        self._mean_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def max_draws(self) -> int:
        return self.gallery_draws.shape[1]

    def embeddings(self, draws: int) -> tuple[np.ndarray, np.ndarray]:
        draws = self.max_draws if draws <= 0 else min(int(draws), self.max_draws)
        if draws not in self._mean_cache:
            self._mean_cache[draws] = (
                l2_normalize(self.gallery_draws[:, :draws].mean(axis=1)),
                l2_normalize(self.query_draws[:, :draws].mean(axis=1)),
            )
        return self._mean_cache[draws]

    def same_questions(self, other: Cache) -> bool:
        return np.array_equal(self.question_ids, other.question_ids) and np.array_equal(
            self.candidate_ids, other.candidate_ids
        )


def score_matrix(cache: Cache, rule: Rule) -> np.ndarray:
    gallery, queries = cache.embeddings(int(rule.draws))
    n = cache.n_candidates
    if rule.method == "colour":
        protos = colour_prototypes(
            gallery, cache.owner, cache.gallery_black, n, shrinkage=rule.shrinkage
        )
    elif rule.method in ("mean", "pairwise", "probe"):
        single = prototypes(gallery, cache.owner, n)
        protos = np.stack([single, single])
    else:
        raise SystemExit(f"unknown method {rule.method!r}")

    hub = 0.0
    if rule.hub_weight > 0:
        hub = rule.hub_weight * gallery_hubness(
            gallery, cache.owner, cache.gallery_black, protos, k=int(rule.hub_k)
        )

    if rule.method == "probe":
        scores = linear_probe_scores(gallery, cache.owner, queries, cache.question, c=rule.probe_c)
        if rule.hub_weight > 0:
            scores = znorm_rows(scores) - hub
    elif rule.method == "pairwise":
        scores = np.stack(
            [
                score_pairwise(
                    queries[cache.question == q],
                    gallery,
                    cache.owner,
                    n,
                    top_k=int(rule.pairwise_k),
                )
                for q in range(len(cache.num_games))
            ]
        )
        scores = scores - hub
    else:
        per_game = colour_game_scores(queries, cache.query_black, protos) - hub
        scores = pool_questions(
            per_game, cache.question, method=rule.pool, temperature=rule.temperature
        )

    if rule.znorm:
        scores = znorm_rows(scores)
    if rule.hd_weight > 0:
        query_hd = [cache.query_hd[cache.question == q] for q in range(len(cache.num_games))]
        gallery_hd = [cache.gallery_hd[cache.owner == c] for c in range(n)]
        scores = scores + rule.hd_weight * handicap_log_likelihood(
            query_hd, gallery_hd, prior_strength=rule.hd_strength
        )
    return scores


def ensemble_scores(caches: list[Cache], rules_by_size: dict[int, Rule]) -> np.ndarray:
    """One rule per query size, each cache scored and z-normalised, then averaged."""
    first = caches[0]
    out = np.zeros((len(first.num_games), first.n_candidates), dtype=np.float32)
    for size, rule in rules_by_size.items():
        rows = first.num_games == size
        if not rows.any():
            continue
        mats = [score_matrix(c, rule)[rows] for c in caches]
        out[rows] = mats[0] if len(mats) == 1 else np.mean([znorm_rows(m) for m in mats], axis=0)
    return out


def parse_value(text: str, name: str, sizes: list[int]) -> dict[int, float]:
    """``5`` -> every size 5.0; ``1=5,2=10,3=10,5=20`` -> one value per size."""
    if "=" not in text:
        return dict.fromkeys(sizes, float(text))
    values = {}
    for part in text.split(","):
        size, _, value = part.partition("=")
        values[int(size)] = float(value)
    missing = set(sizes) - set(values)
    if missing:
        raise SystemExit(f"--{name.replace('_', '-')} has no value for sizes {sorted(missing)}")
    return values


def report(caches: list[Cache], scores: np.ndarray, label: str) -> dict[str, float]:
    c = caches[0]
    result = top_k_accuracy(scores, c.candidate_ids, c.candidate_ids[c.truth], c.num_games)
    table = score_table(scores, c.candidate_ids, c.candidate_ids[c.truth], c.num_games, c.groups)
    print(f"\n== {label}")
    print(
        f"score {result.score:.4f}   top1 {result.top1:.2%}   top5 {result.top5:.2%}   "
        f"({result.n_questions} questions, {result.n_candidates} candidates)"
    )
    print(table.round(4).to_string(na_rep="-"))
    row = {"score": result.score, "top1": result.top1, "top5": result.top5}
    for size, by in result.by_query_size.items():
        row[f"score_{size}"] = by["score"]
    for group in ("black", "white", "mixed"):
        if group in table.index:
            row[f"score_{group}"] = float(table.loc[group, "all"])
    return row


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cache", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--method", default="colour", choices=["colour", "mean", "pairwise", "probe"]
    )
    parser.add_argument("--pool", default="mean", choices=["mean", "softmax_mean", "z_mean"])
    parser.add_argument("--znorm", action="store_true")
    for name in NUMERIC:
        parser.add_argument(f"--{name.replace('_', '-')}", default=None)
    parser.add_argument("--sweep", default=None, help="NAME=v1,v2,... over one numeric option")
    parser.add_argument("--out", type=Path, default=None, help="CSV of every scored rule")
    args = parser.parse_args()

    caches = [Cache(p) for p in args.cache]
    for other in caches[1:]:
        if not caches[0].same_questions(other):
            raise SystemExit(f"{other.path} is not the same question set as {caches[0].path}")
    sizes = sorted(int(s) for s in np.unique(caches[0].num_games))

    base = Rule(method=args.method, pool=args.pool, znorm=args.znorm)
    per_size_base: dict[int, Rule] = dict.fromkeys(sizes, base)
    for name in NUMERIC:
        text = getattr(args, name)
        if text is None:
            continue
        for size, value in parse_value(text, name, sizes).items():
            per_size_base[size] = replace(per_size_base[size], **{name: value})

    rows = []
    if not args.sweep:
        scores = ensemble_scores(caches, per_size_base)
        rows.append({"rule": "base", **report(caches, scores, describe(per_size_base))})
    else:
        name, _, values = args.sweep.partition("=")
        name = name.strip().replace("-", "_")
        if name not in NUMERIC:
            raise SystemExit(f"--sweep needs one of {NUMERIC}, got {name!r}")
        grid = [float(v) for v in values.split(",")]
        for value in grid:
            rules = {s: replace(r, **{name: value}) for s, r in per_size_base.items()}
            scores = ensemble_scores(caches, rules)
            rows.append({name: value, **report(caches, scores, f"{name}={value:g}")})
        frame = pd.DataFrame(rows)
        print(f"\n== sweep of {name}")
        print(frame.round(4).to_string(index=False))
        best = {s: frame.loc[frame[f"score_{s}"].idxmax(), name] for s in sizes}
        print("\nbest per query size:", ", ".join(f"{s}={v:g}" for s, v in best.items()))
        rules = {s: replace(per_size_base[s], **{name: best[s]}) for s in sizes}
        scores = ensemble_scores(caches, rules)
        combined = report(caches, scores, "best per size combined (tuned on these questions)")
        rows.append({name: ",".join(f"{s}={v:g}" for s, v in best.items()), **combined})

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")
    return 0


def describe(rules: dict[int, Rule]) -> str:
    distinct = {r for r in rules.values()}
    if len(distinct) == 1:
        return str(next(iter(distinct)))
    return "; ".join(f"{s}: {r}" for s, r in rules.items())


if __name__ == "__main__":
    raise SystemExit(main())
