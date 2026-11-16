"""One scoring rule, shared by the score lab, the epoch sweep and the submission.

A :class:`Rule` names every knob that turns embeddings into a question x
candidate score matrix: prototype method, question pooling, hub penalty,
z-normalisation, CSLS, k-reciprocal bonus, handicap prior and an optional
trained backend. Each knob can differ per query size (``{1: Rule, 2: Rule,
...}``), because one-game and five-game questions behave differently.

``scripts/score_lab.py`` finds a rule on cached embeddings; the same rule,
written as ``key=value`` tokens (:func:`parse_rule_tokens`), is passed to
``scripts/predict_official.py --rule2`` and ``scripts/epoch_sweep.py --rule``,
so what was measured is exactly what is submitted.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace

import numpy as np

from .matching import (
    EmbeddingBackend,
    colour_game_scores,
    colour_prototypes,
    csls,
    gallery_hubness,
    handicap_log_likelihood,
    k_reciprocal_bonus,
    linear_probe_scores,
    pool_questions,
    prototypes,
    score_pairwise,
    znorm_rows,
)

METHODS = ("colour", "mean", "pairwise", "probe")
POOLS = ("mean", "softmax_mean", "z_mean")


@dataclass(frozen=True)
class Rule:
    """Every knob between embeddings and scores. The defaults are the current submission rule."""

    method: str = "colour"
    pool: str = "mean"
    znorm: bool = False
    shrinkage: float = 10.0
    hub_weight: float = 0.5
    hub_k: float = 30
    temperature: float = 0.05
    pairwise_k: float = 3
    probe_c: float = 1.0
    csls_k: float = 0  # 0 = off
    krecip_k: float = 0  # 0 = off
    krecip_weight: float = 0.5
    hd_weight: float = 0.0
    hd_strength: float = 2.0
    backend: str = "none"  # none | wccn | lda (needs background embeddings)
    lda_dims: float = 128

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.pool not in POOLS:
            raise ValueError(f"pool must be one of {POOLS}, got {self.pool!r}")
        if self.backend not in ("none", "wccn", "lda"):
            raise ValueError(f"backend must be none, wccn or lda, got {self.backend!r}")

    def tokens(self) -> list[str]:
        """``key=value`` for every knob that differs from the default."""
        default = Rule()
        return [
            f"{f.name}={_fmt(getattr(self, f.name))}"
            for f in fields(self)
            if getattr(self, f.name) != getattr(default, f.name)
        ]


def _fmt(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


_KINDS = {f.name: f.type for f in fields(Rule)}


def _coerce(name: str, text: str):
    kind = _KINDS[name]
    if kind == "bool":
        if text.lower() not in ("true", "false", "1", "0", "yes", "no"):
            raise ValueError(f"{name} needs true/false, got {text!r}")
        return text.lower() in ("true", "1", "yes")
    if kind == "str":
        return text
    return float(text)


def parse_rule_tokens(
    tokens: Sequence[str], sizes: Sequence[int], base: Rule | None = None
) -> dict[int, Rule]:
    """``["shrinkage=1=5,2=10,3=10,5=20", "pool=softmax_mean"]`` -> one Rule per size.

    A token is ``name=value`` (every size) or ``name=size=value,size=value,...``
    (one value per size; every size must be listed).
    """
    rules = dict.fromkeys(sizes, base or Rule())
    for token in tokens:
        name, sep, value = token.partition("=")
        name = name.strip().replace("-", "_")
        if not sep or name not in _KINDS:
            raise ValueError(f"unknown rule token {token!r}; names: {sorted(_KINDS)}")
        if "=" in value:
            per_size = {}
            for part in value.split(","):
                size, _, v = part.partition("=")
                per_size[int(size)] = _coerce(name, v)
            missing = set(sizes) - set(per_size)
            if missing:
                raise ValueError(f"{name} has no value for query sizes {sorted(missing)}")
        else:
            per_size = dict.fromkeys(sizes, _coerce(name, value))
        for size in sizes:
            rules[size] = replace(rules[size], **{name: per_size[size]})
    return rules


def describe_rules(rules: dict[int, Rule]) -> str:
    """The tokens that rebuild ``rules`` with :func:`parse_rule_tokens`."""
    names = sorted({t.partition("=")[0] for r in rules.values() for t in r.tokens()})
    out = []
    for name in names:
        values = {size: _fmt(getattr(rule, name)) for size, rule in rules.items()}
        if len(set(values.values())) == 1:
            out.append(f"{name}={next(iter(values.values()))}")
        else:
            out.append(f"{name}=" + ",".join(f"{s}={v}" for s, v in values.items()))
    return " ".join(out) if out else "(defaults)"


@dataclass
class ScoringInputs:
    """Unit-length embeddings of one candidate pool and its questions."""

    gallery: np.ndarray  # (n_gallery_games, d)
    owner: np.ndarray  # (n_gallery_games,) candidate index
    gallery_black: np.ndarray
    queries: np.ndarray  # (n_query_games, d)
    question: np.ndarray  # (n_query_games,) question index
    query_black: np.ndarray
    n_candidates: int
    gallery_hd: np.ndarray | None = None
    query_hd: np.ndarray | None = None

    @property
    def n_questions(self) -> int:
        return int(self.question.max()) + 1

    def transformed(self, backend: EmbeddingBackend) -> ScoringInputs:
        return replace(self, gallery=backend(self.gallery), queries=backend(self.queries))


def score_questions(
    inputs: ScoringInputs, rule: Rule, backend: EmbeddingBackend | None = None
) -> np.ndarray:
    """``(n_questions, n_candidates)`` scores under one rule."""
    if rule.backend != "none":
        if backend is None or backend.kind != rule.backend:
            raise ValueError(f"rule asks for a {rule.backend} backend; pass one fitted that way")
        inputs = inputs.transformed(backend)
    n = inputs.n_candidates
    if rule.method == "colour":
        protos = colour_prototypes(
            inputs.gallery, inputs.owner, inputs.gallery_black, n, shrinkage=rule.shrinkage
        )
    else:
        single = prototypes(inputs.gallery, inputs.owner, n)
        protos = np.stack([single, single])

    hub = 0.0
    if rule.hub_weight > 0:
        hub = rule.hub_weight * gallery_hubness(
            inputs.gallery, inputs.owner, inputs.gallery_black, protos, k=int(rule.hub_k)
        )

    if rule.method == "probe":
        scores = linear_probe_scores(
            inputs.gallery, inputs.owner, inputs.queries, inputs.question, c=rule.probe_c
        )
        if rule.hub_weight > 0:
            scores = znorm_rows(scores) - hub
    elif rule.method == "pairwise":
        scores = np.stack(
            [
                score_pairwise(
                    inputs.queries[inputs.question == q],
                    inputs.gallery,
                    inputs.owner,
                    n,
                    top_k=int(rule.pairwise_k),
                )
                for q in range(inputs.n_questions)
            ]
        )
        scores = scores - hub
    else:
        per_game = colour_game_scores(inputs.queries, inputs.query_black, protos) - hub
        scores = pool_questions(
            per_game, inputs.question, method=rule.pool, temperature=rule.temperature
        )

    if rule.csls_k > 0:
        scores = csls(scores, k=int(rule.csls_k))
    if rule.znorm or rule.krecip_k > 0:
        scores = znorm_rows(scores)
    if rule.krecip_k > 0:
        scores = scores + rule.krecip_weight * k_reciprocal_bonus(scores, k=int(rule.krecip_k))
    if rule.hd_weight > 0:
        if inputs.gallery_hd is None or inputs.query_hd is None:
            raise ValueError("hd_weight needs the games' HD tags")
        query_hd = [inputs.query_hd[inputs.question == q] for q in range(inputs.n_questions)]
        gallery_hd = [inputs.gallery_hd[inputs.owner == c] for c in range(n)]
        scores = scores + rule.hd_weight * handicap_log_likelihood(
            query_hd, gallery_hd, prior_strength=rule.hd_strength
        )
    return scores.astype(np.float32)


def score_by_size(
    inputs_list: Sequence[ScoringInputs],
    query_sizes: np.ndarray,
    rules: dict[int, Rule],
    backends: Sequence[EmbeddingBackend | None] | None = None,
) -> np.ndarray:
    """Scores with one rule per query size, averaged over several embedding sets.

    ``inputs_list`` holds the same questions and candidates embedded by
    different checkpoints; with more than one, each matrix is z-normalised per
    row before averaging (a checkpoint ensemble). Rows of a size without a
    rule raise.
    """
    backends = list(backends) if backends is not None else [None] * len(inputs_list)
    first = inputs_list[0]
    out = np.zeros((first.n_questions, first.n_candidates), dtype=np.float32)
    sizes = np.unique(query_sizes)
    missing = set(int(s) for s in sizes) - set(rules)
    if missing:
        raise ValueError(f"no rule for query sizes {sorted(missing)}")
    cache: dict[Rule, list[np.ndarray]] = {}
    for size in sizes:
        rule = rules[int(size)]
        if rule not in cache:
            cache[rule] = [score_questions(x, rule, b) for x, b in zip(inputs_list, backends)]
        mats = cache[rule]
        rows = query_sizes == size
        if len(mats) == 1:
            out[rows] = mats[0][rows]
        else:
            out[rows] = np.mean([znorm_rows(m[rows]) for m in mats], axis=0)
    return out
