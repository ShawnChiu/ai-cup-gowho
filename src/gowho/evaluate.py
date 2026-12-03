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

Accuracy saturates -- the CNN sits at 99% Top-1 on gallery 100 -- so checkpoints
are compared on :func:`retrieval_loss` instead: the cross-entropy of the right
candidate under a softmax over the pool. It is continuous, so it still separates
two models that answer the same questions correctly, and it is measured on
unseen candidates, unlike the training and holdout losses.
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
    loss: float | None = None  # mean retrieval_loss, when the caller supplied one

    @property
    def random_topk(self) -> float:
        """Chance accuracy for this pool, not for the 400-candidate protocol."""
        return self.k / self.n_candidates

    def __str__(self) -> str:
        loss = "" if self.loss is None else f"Loss {self.loss:.4f}   "
        lines = [
            f"Top-1 {self.top1:6.2%}   Top-{self.k} {self.top5:6.2%}   "
            f"Score {self.score:.4f}   {loss}"
            f"(n={self.n_questions}, {self.n_candidates} candidates, "
            f"random Top-{self.k} = {self.random_topk:.2%})"
        ]
        for size in sorted(self.by_query_size):
            row = self.by_query_size[size]
            loss = f"Loss {row['loss']:.4f}  " if "loss" in row else ""
            lines.append(
                f"  {size:>2} query games: Top-1 {row['top1']:6.2%}  "
                f"Top-{self.k} {row['top5']:6.2%}  "
                f"Score {row['score']:.4f}  {loss}(n={int(row['n'])})"
            )
        return "\n".join(lines)


def retrieval_loss(
    scores: np.ndarray,
    candidate_ids: np.ndarray,
    truth: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Per-question cross-entropy of the correct candidate, ``(n_questions,)``.

    ``scale * scores`` are the logits of a softmax over the candidate pool, so
    for cosine scores pass the model's ArcFace scale: the loss is then the one
    the identity head trains on, minus the margin, against unseen players.
    Random scores over 400 candidates give ``ln(400) ~ 5.99``. Only meaningful
    for scores on one fixed scale -- not for fused z-scores or a rank filter's
    ``-inf`` entries.
    """
    column = {player: i for i, player in enumerate(candidate_ids)}
    missing = [player for player in truth if player not in column]
    if missing:
        raise ValueError(f"{len(missing)} answer(s) are not among the candidates")
    logits = scale * np.asarray(scores, dtype=np.float64)
    peak = logits.max(axis=1, keepdims=True)
    log_norm = peak[:, 0] + np.log(np.exp(logits - peak).sum(axis=1))
    correct = logits[np.arange(len(truth)), [column[player] for player in truth]]
    return log_norm - correct


def top_k_accuracy(
    scores: np.ndarray,
    candidate_ids: np.ndarray,
    truth: np.ndarray,
    query_sizes: np.ndarray | None = None,
    k: int = 5,
    loss: np.ndarray | None = None,
) -> EvalResult:
    """Score a ``(n_questions, n_candidates)`` similarity matrix.

    Args:
        scores: higher is more confident.
        candidate_ids: candidate ``player_id`` per column.
        truth: correct ``player_id`` per question.
        query_sizes: per-question query game count, for the breakdown.
        k: cutoff for the headline metric.
        loss: per-question :func:`retrieval_loss`, averaged alongside the
            accuracies. Passed in rather than computed, because the scores
            being ranked (fused, rank-filtered) need not be the ones a loss
            makes sense on.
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
    if loss is not None:
        loss = np.asarray(loss)
        if loss.shape != (len(truth),):
            raise ValueError(f"loss has shape {loss.shape}, expected ({len(truth)},)")
        result.loss = float(loss.mean())

    if query_sizes is not None:
        for size in np.unique(query_sizes):
            mask = query_sizes == size
            result.by_query_size[int(size)] = {
                "top1": float(hit1[mask].mean()),
                "top5": float(hit5[mask].mean()),
                "score": float(question_scores[mask].mean()),
                "n": float(mask.sum()),
            }
            if loss is not None:
                result.by_query_size[int(size)]["loss"] = float(loss[mask].mean())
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


COLOUR_GROUPS = ("black", "white", "mixed")


def colour_group(colors) -> str:
    """``black``, ``white`` or ``mixed``: the seats the player held in one question."""
    seats = {str(c).strip().upper() for c in colors}
    if not seats or not seats <= {"B", "W"}:
        raise ValueError(f"unexpected colours {sorted(seats)!r}")
    if len(seats) == 2:
        return "mixed"
    return "black" if seats == {"B"} else "white"


def score_table(
    scores: np.ndarray,
    candidate_ids: np.ndarray,
    truth: np.ndarray,
    query_sizes: np.ndarray,
    colour_groups: np.ndarray,
    *,
    metric: str = "score",
    k: int = 5,
) -> pd.DataFrame:
    """Official score (or ``top1``/``top5``) by question colour x query size.

    Rows are ``black``/``white``/``mixed`` plus ``all``, columns the query
    sizes plus ``all``; a cell with no question is NaN (a one-game question is
    never mixed). On the second official set white questions and one-game
    questions carry most of the loss, and the headline alone hides which cell
    a change moved.
    """
    if metric not in ("score", "top1", "top5"):
        raise ValueError(f"metric must be 'score', 'top1' or 'top5', got {metric!r}")
    order = np.argsort(-scores, axis=1)[:, :k]
    matches = np.asarray(candidate_ids)[order] == np.asarray(truth).reshape(-1, 1)
    per_question = {
        "score": (matches * np.exp(-np.arange(matches.shape[1]))).sum(axis=1),
        "top1": matches[:, 0].astype(float),
        "top5": matches.any(axis=1).astype(float),
    }[metric]
    frame = pd.DataFrame(
        {"group": np.asarray(colour_groups), "size": np.asarray(query_sizes), "v": per_question}
    )
    table = frame.pivot_table(index="group", columns="size", values="v", aggfunc="mean")
    table["all"] = frame.groupby("group")["v"].mean()
    overall = frame.groupby("size")["v"].mean()
    overall["all"] = frame["v"].mean()
    table.loc["all"] = overall
    rows = [g for g in (*COLOUR_GROUPS, "all") if g in table.index]
    table = table.loc[rows]
    table.columns = [str(c) for c in table.columns]
    return table
