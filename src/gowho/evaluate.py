"""Scoring under the competition protocol.

The task asks for the top 5 candidates out of 400, so Top-5 accuracy is the
headline number and random guessing sits at 5/400 = 1.25%. Top-1 is tracked
alongside because it moves first when an encoder starts working.

Every result carries the candidate pool it was measured against, because the
random baseline is ``k / n_candidates``: a score computed on a restricted pool
(see :func:`accuracy_by_group`) is not comparable to the 400-candidate headline
unless both baselines are on screen.

Results are always broken down by query size: a correct pipeline must do better
with 20 query games than with 5, and a flat or inverted curve means the
aggregation stage is broken regardless of what the headline says.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

RANDOM_TOP5 = 5 / 400


@dataclass
class EvalResult:
    top1: float
    top5: float  # accuracy at the cutoff ``k``, which is 5 under the protocol
    score: float  # official S_player = mean of e^{-(rank-1)}, 0 if outside top-k
    n_questions: int
    n_candidates: int
    k: int = 5
    by_query_size: dict[int, dict[str, float]] = field(default_factory=dict)

    @property
    def random_topk(self) -> float:
        """Chance accuracy for this pool, not for the 400-candidate protocol."""
        return self.k / self.n_candidates

    def __str__(self) -> str:
        lines = [
            f"Top-1 {self.top1:6.2%}   Top-{self.k} {self.top5:6.2%}   "
            f"Score {self.score:.4f}   "
            f"(n={self.n_questions}, {self.n_candidates} candidates, "
            f"random Top-{self.k} = {self.random_topk:.2%})"
        ]
        for size in sorted(self.by_query_size):
            row = self.by_query_size[size]
            lines.append(
                f"  {size:>2} query games: Top-1 {row['top1']:6.2%}  "
                f"Top-{self.k} {row['top5']:6.2%}  "
                f"Score {row['score']:.4f}  (n={int(row['n'])})"
            )
        return "\n".join(lines)


def top_k_accuracy(
    scores: np.ndarray,
    candidate_ids: np.ndarray,
    truth: np.ndarray,
    query_sizes: np.ndarray | None = None,
    k: int = 5,
) -> EvalResult:
    """Score a ``(n_questions, n_candidates)`` similarity matrix.

    Args:
        scores: higher is more confident.
        candidate_ids: candidate ``player_id`` per column.
        truth: correct ``player_id`` per question.
        query_sizes: per-question query game count, for the breakdown.
        k: cutoff for the headline metric.
    """
    if scores.shape[1] != len(candidate_ids):
        raise ValueError(
            f"scores has {scores.shape[1]} columns but {len(candidate_ids)} candidates"
        )
    if scores.shape[0] != len(truth):
        raise ValueError(f"scores has {scores.shape[0]} rows but {len(truth)} answers")

    order = np.argsort(-scores, axis=1)[:, :k]
    ranked = candidate_ids[order]
    truth_col = np.asarray(truth).reshape(-1, 1)

    hit5 = (ranked == truth_col).any(axis=1)
    hit1 = ranked[:, 0] == truth_col[:, 0]

    # Official score: S_ID(r) = e^{-(r-1)} for rank r in 1..k, else 0
    matches = ranked == truth_col
    rank_weights = np.exp(-np.arange(ranked.shape[1]))
    question_scores = (matches * rank_weights).sum(axis=1)

    result = EvalResult(
        top1=float(hit1.mean()),
        top5=float(hit5.mean()),
        score=float(question_scores.mean()),
        n_questions=len(truth),
        n_candidates=scores.shape[1],
        k=k,
    )

    if query_sizes is not None:
        for size in np.unique(query_sizes):
            mask = query_sizes == size
            result.by_query_size[int(size)] = {
                "top1": float(hit1[mask].mean()),
                "top5": float(hit5[mask].mean()),
                "score": float(question_scores[mask].mean()),
                "n": float(mask.sum()),
            }
    return result


def top_k_table(
    scores: np.ndarray,
    candidate_ids: np.ndarray,
    question_ids: np.ndarray,
    k: int = 5,
) -> pd.DataFrame:
    """Ranked candidates per question, ready for :mod:`gowho.submission`."""
    order = np.argsort(-scores, axis=1)[:, :k]
    ranked = candidate_ids[order]
    table = pd.DataFrame({"question_id": question_ids})
    for i in range(k):
        table[f"top{i + 1}"] = ranked[:, i]
    return table


def accuracy_by_group(
    scores: np.ndarray,
    candidate_ids: np.ndarray,
    truth: np.ndarray,
    candidate_groups: np.ndarray,
    truth_groups: np.ndarray,
    query_sizes: np.ndarray | None = None,
    k: int = 5,
) -> dict[object, EvalResult]:
    """Evaluate each group using only candidates and questions in that group.

    Each result is scored against its own pool, so its random baseline is
    ``k / n_candidates`` rather than the protocol's 1.25%; a group smaller than
    ``k`` is scored at ``k = n_candidates``, which makes Top-k trivially 100%
    and is labelled as such.
    """
    candidate_groups = np.asarray(candidate_groups)
    truth_groups = np.asarray(truth_groups)
    if len(candidate_groups) != len(candidate_ids):
        raise ValueError("candidate_groups must align with candidate_ids")
    if len(truth_groups) != len(truth):
        raise ValueError("truth_groups must align with truth")

    results: dict[object, EvalResult] = {}
    for group in np.unique(truth_groups):
        candidate_mask = candidate_groups == group
        question_mask = truth_groups == group
        n_candidates = int(candidate_mask.sum())
        if not n_candidates or not question_mask.any():
            continue
        sizes = None if query_sizes is None else np.asarray(query_sizes)[question_mask]
        results[group.item() if hasattr(group, "item") else group] = top_k_accuracy(
            scores[question_mask][:, candidate_mask],
            np.asarray(candidate_ids)[candidate_mask],
            np.asarray(truth)[question_mask],
            query_sizes=sizes,
            k=min(k, n_candidates),
        )
    return results
