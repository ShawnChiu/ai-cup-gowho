"""Submission writing.

The exact column names AIdea expects are not confirmed yet -- the official sample
had not been published when this was written. ``COLUMN_TEMPLATE`` is the one
place to change once we have it; everything upstream produces a plain ranking.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .evaluate import top_k_table
from .utils.logging import get_logger

#: TODO: confirm against the official sample submission before the first upload.
COLUMN_TEMPLATE = ["question_id", "top1", "top2", "top3", "top4", "top5"]


def write_submission(
    scores: np.ndarray,
    candidate_ids: np.ndarray,
    question_ids: np.ndarray,
    path: str | Path,
    k: int = 5,
) -> Path:
    """Write the Top-``k`` ranking for each question."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    table = top_k_table(scores, candidate_ids, question_ids, k=k)
    missing = [c for c in COLUMN_TEMPLATE if c not in table.columns]
    if missing:
        raise ValueError(f"ranking is missing expected columns: {missing}")

    table[COLUMN_TEMPLATE].to_csv(path, index=False)
    get_logger().info("wrote %d predictions to %s", len(table), path)
    return path
