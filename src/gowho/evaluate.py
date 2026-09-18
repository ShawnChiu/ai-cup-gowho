"""Scoring under the competition protocol.

The task asks for the top 5 candidates out of 400, so Top-5 accuracy is the
headline number and random guessing sits at 5/400 = 1.25%. Top-1 is tracked
alongside because it moves first when an encoder starts working.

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
    top5: float
    n_questions: int
    by_query_size: dict[int, dict[str, float]] = field(default_factory=dict)

    def __str__(self) -> str:
        lines = [
            f"Top-1 {self.top1:6.2%}   Top-5 {self.top5:6.2%}   "
            f"(n={self.n_questions}, random Top-5 = {RANDOM_TOP5:.2%})"
        ]
        for size in sorted(self.by_query_size):
            row = self.by_query_size[size]
            lines.append(
                f"  {size:>2} query games: Top-1 {row['top1']:6.2%}  "
                f"Top-5 {row['top5']:6.2%}  (n={int(row['n'])})"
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

    result = EvalResult(
        top1=float(hit1.mean()),
        top5=float(hit5.mean()),
        n_questions=len(truth),
    )

    if query_sizes is not None:
        for size in np.unique(query_sizes):
            mask = query_sizes == size
            result.by_query_size[int(size)] = {
                "top1": float(hit1[mask].mean()),
                "top5": float(hit5[mask].mean()),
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
