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
``--znorm`` standardises each question's row, ``--csls-k`` applies CSLS,
``--krecip-k``/``--krecip-weight`` add the k-reciprocal bonus, and
``--hd-weight``/``--hd-strength`` add the handicap-rate prior.
``--backend wccn|lda`` (with ``--background``, from
``scripts/background_embeddings.py``) re-maps every embedding first.

CSLS and k-reciprocal use the other questions of the same set as context, so
they behave the same on Public and Private only if each is scored on its own
(``predict_official.py`` does).

Every run also prints the matching ``predict_official.py --rule2 ...``
tokens, so the rule found here is exactly the one submitted.

Any numeric option takes either one value or one per query size, e.g.
``--shrinkage 1=5,2=10,3=10,5=20``. ``--sweep NAME=v1,v2,...`` scores every
value of one option and prints the best per query size; ``--draws`` can be
swept too. Tune on val, confirm once on test: the best-per-size picks are
chosen on the same questions they are scored on.

    python scripts/score_lab.py --cache data/interim/v2/cache/split2_ep20_val.npz
    python scripts/score_lab.py --cache c.npz --sweep shrinkage=0,2,5,10,20,40
    python scripts/score_lab.py --cache c.npz --pool softmax_mean --sweep temperature=0.02,0.05,0.1
    python scripts/score_lab.py --cache c.npz --sweep krecip_k=0,3,5,10
    python scripts/score_lab.py --cache c.npz --background bg.npz --backend wccn
"""

from __future__ import annotations

import argparse
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd

from gowho.evaluate import colour_group, score_table, top_k_accuracy
from gowho.matching import EmbeddingBackend, fit_backend, l2_normalize
from gowho.scoring import (
    METHODS,
    POOLS,
    Rule,
    ScoringInputs,
    describe_rules,
    parse_rule_tokens,
    score_by_size,
)

NUMERIC = ("draws",) + tuple(f.name for f in fields(Rule) if f.type == "float")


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
        self._inputs: dict[int, ScoringInputs] = {}

    @property
    def max_draws(self) -> int:
        return self.gallery_draws.shape[1]

    def inputs(self, draws: int) -> ScoringInputs:
        """Embeddings averaged over the first ``draws`` ply draws (0 = all)."""
        draws = self.max_draws if draws <= 0 else min(int(draws), self.max_draws)
        if draws not in self._inputs:
            self._inputs[draws] = ScoringInputs(
                gallery=l2_normalize(self.gallery_draws[:, :draws].mean(axis=1)),
                owner=self.owner,
                gallery_black=self.gallery_black,
                queries=l2_normalize(self.query_draws[:, :draws].mean(axis=1)),
                question=self.question,
                query_black=self.query_black,
                n_candidates=self.n_candidates,
                gallery_hd=self.gallery_hd,
                query_hd=self.query_hd,
            )
        return self._inputs[draws]

    def same_questions(self, other: Cache) -> bool:
        return np.array_equal(self.question_ids, other.question_ids) and np.array_equal(
            self.candidate_ids, other.candidate_ids
        )


def ensemble_scores(
    caches: list[Cache],
    rules_by_size: dict[int, Rule],
    draws_by_size: dict[int, int],
    backend: EmbeddingBackend | None = None,
) -> np.ndarray:
    """One rule per query size, each cache scored and z-normalised, then averaged."""
    first = caches[0]
    out = np.zeros((len(first.num_games), first.n_candidates), dtype=np.float32)
    for draws in sorted(set(draws_by_size.values())):
        sizes = [s for s, d in draws_by_size.items() if d == draws]
        rows = np.isin(first.num_games, sizes)
        scores = score_by_size(
            [c.inputs(draws) for c in caches],
            np.where(rows, first.num_games, sizes[0]),
            {s: rules_by_size[s] for s in sizes},
            [backend] * len(caches),
        )
        out[rows] = scores[rows]
    return out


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


def load_backend(path: Path | None, kind: str, dims: float) -> EmbeddingBackend | None:
    if kind == "none":
        return None
    if path is None:
        raise SystemExit("--backend needs --background (scripts/background_embeddings.py)")
    data = np.load(path)
    return fit_backend(
        data["embeddings"].astype(np.float32), data["owner"], kind=kind, dims=int(dims)
    )


def parse_draws(text: str | None, sizes: list[int]) -> dict[int, int]:
    """``--draws`` as one value or ``size=value,...``; 0 (default) = every cached draw."""
    if text is None:
        return dict.fromkeys(sizes, 0)
    if "=" not in text:
        return dict.fromkeys(sizes, int(float(text)))
    values = {int(s): int(float(v)) for s, _, v in (p.partition("=") for p in text.split(","))}
    missing = set(sizes) - set(values)
    if missing:
        raise ValueError(f"--draws has no value for query sizes {sorted(missing)}")
    return values


def submission_tokens(rules: dict[int, Rule], draws: dict[int, int]) -> str:
    text = describe_rules(rules)
    if len(set(draws.values())) > 1:
        text += "   (draws differ per size; predict_official uses one --ply-samples2)"
    return text


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cache", type=Path, nargs="+", required=True)
    parser.add_argument("--method", default="colour", choices=list(METHODS))
    parser.add_argument("--pool", default="mean", choices=list(POOLS))
    parser.add_argument("--znorm", action="store_true")
    parser.add_argument("--backend", default="none", choices=["none", "wccn", "lda"])
    parser.add_argument(
        "--background", type=Path, default=None, help="background_embeddings.py output"
    )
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

    base = Rule(method=args.method, pool=args.pool, znorm=args.znorm, backend=args.backend)
    tokens = [
        f"{name}={getattr(args, name)}"
        for name in NUMERIC
        if name != "draws" and getattr(args, name) is not None
    ]
    try:
        per_size_base = parse_rule_tokens(tokens, sizes, base)
        draws = parse_draws(args.draws, sizes)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    backend = load_backend(args.background, args.backend, per_size_base[sizes[0]].lda_dims)

    rows = []
    if not args.sweep:
        scores = ensemble_scores(caches, per_size_base, draws, backend)
        rows.append({"rule": "base", **report(caches, scores, describe_rules(per_size_base))})
        final_rules, final_draws = per_size_base, draws
    else:
        name, _, values = args.sweep.partition("=")
        name = name.strip().replace("-", "_")
        if name not in NUMERIC:
            raise SystemExit(f"--sweep needs one of {NUMERIC}, got {name!r}")
        grid = [float(v) for v in values.split(",")]

        def variant(value: float) -> tuple[dict[int, Rule], dict[int, int]]:
            if name == "draws":
                return per_size_base, dict.fromkeys(sizes, int(value))
            return {s: replace(r, **{name: value}) for s, r in per_size_base.items()}, draws

        for value in grid:
            rules, d = variant(value)
            scores = ensemble_scores(caches, rules, d, backend)
            rows.append({name: value, **report(caches, scores, f"{name}={value:g}")})
        frame = pd.DataFrame(rows)
        print(f"\n== sweep of {name}")
        print(frame.round(4).to_string(index=False))
        best = {s: frame.loc[frame[f"score_{s}"].idxmax(), name] for s in sizes}
        print("\nbest per query size:", ", ".join(f"{s}={v:g}" for s, v in best.items()))
        if name == "draws":
            final_rules, final_draws = per_size_base, {s: int(best[s]) for s in sizes}
        else:
            final_rules = {s: replace(per_size_base[s], **{name: best[s]}) for s in sizes}
            final_draws = draws
        scores = ensemble_scores(caches, final_rules, final_draws, backend)
        combined = report(caches, scores, "best per size combined (tuned on these questions)")
        rows.append({name: ",".join(f"{s}={v:g}" for s, v in best.items()), **combined})

    print("\npredict_official.py --rule2", submission_tokens(final_rules, final_draws))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
