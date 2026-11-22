"""Score a move-sequence model on a mock evaluation set.

Parsing the SGFs and replaying them for the exact features is the slow part,
and it does not depend on the weights, so :class:`EvalGames` does it once and
:meth:`EvalGames.score` can then be called after every epoch.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..evaluate import EvalResult, top_k_accuracy
from ..localeval import LocalEvalSet, load_questions
from ..matching import colour_prototypes, gallery_hubness, l2_normalize, score_colour_prototypes
from ..models.inference import _is_black
from ..sgf import parse_handicap, parse_moves
from .features import move_features
from .inference import embed_games
from .model import MoveSequenceModel, pad_games


@dataclass
class GameBatch:
    """Padded games ready for :func:`gowho.moveseq.inference.embed_games`."""

    moves: np.ndarray
    black: np.ndarray
    handicap: np.ndarray
    features: np.ndarray | None

    @classmethod
    def from_sgfs(cls, sgfs, colors, exact_features: int, max_moves: int) -> GameBatch:
        games = [parse_moves(sgf) for sgf in sgfs]
        return cls(
            moves=pad_games(games, max_moves),
            black=np.array([_is_black(color) for color in colors], dtype=bool),
            handicap=np.array([parse_handicap(sgf) == 1 for sgf in sgfs], dtype=bool),
            features=move_features(games, exact_features, max_moves) if exact_features else None,
        )

    def embed(self, model: MoveSequenceModel, **kwargs) -> np.ndarray:
        return embed_games(model, self.moves, self.black, self.handicap, self.features, **kwargs)

    def opponent(self) -> GameBatch:
        """The same games from the other seat (colour flipped); the features do not depend on it."""
        return replace(self, black=~self.black)


def prototype_scores(
    gallery: np.ndarray,
    gallery_owner: np.ndarray,
    gallery_black: np.ndarray,
    queries: np.ndarray,
    query_question: np.ndarray,
    query_black: np.ndarray,
    n_candidates: int,
    *,
    shrinkage: float = 10.0,
    hubness_weight: float = 0.5,
    hubness_k: int = 30,
) -> np.ndarray:
    """``(n_questions, n_candidates)`` scores from raw game embeddings.

    Same-colour prototypes shrunk towards the all-game mean, minus a hub
    penalty: the backend chosen on v2 big for the second test set.
    """
    gallery, queries = l2_normalize(gallery), l2_normalize(queries)
    protos = colour_prototypes(gallery, gallery_owner, gallery_black, n_candidates, shrinkage)
    scores = score_colour_prototypes(queries, query_black, protos, query_question)
    if hubness_weight > 0:
        hub = gallery_hubness(gallery, gallery_owner, gallery_black, protos, k=hubness_k)
        scores = scores - hubness_weight * hub
    return scores


@dataclass
class EvalGames:
    """One mock set, parsed once."""

    candidate_ids: np.ndarray
    question_ids: np.ndarray
    truth: np.ndarray
    query_sizes: np.ndarray
    gallery: GameBatch
    gallery_owner: np.ndarray
    queries: GameBatch
    query_question: np.ndarray

    @classmethod
    def load(cls, paths: LocalEvalSet, exact_features: int, max_moves: int) -> EvalGames:
        if not paths.candidates_csv.exists():
            raise SystemExit(f"{paths.candidates_csv} missing; run make-eval first")
        candidates = pd.read_csv(paths.candidates_csv)
        galleries = list(candidates.groupby("player_id", sort=True))
        candidate_ids = np.array([player_id for player_id, _ in galleries])
        sizes = [len(gallery) for _, gallery in galleries]
        meta, question_sgfs, question_colors = load_questions(paths.questions_csv)
        counts = [len(games) for games in question_sgfs]
        answers = pd.read_csv(paths.answers_csv).set_index("question_id")
        return cls(
            candidate_ids=candidate_ids,
            question_ids=meta["question_id"].to_numpy(),
            truth=answers.loc[meta["question_id"], "player_id"].to_numpy(),
            query_sizes=meta["num_games"].to_numpy(),
            gallery=GameBatch.from_sgfs(
                [sgf for _, gallery in galleries for sgf in gallery["sgf_content"]],
                [color for _, gallery in galleries for color in gallery["color"]],
                exact_features,
                max_moves,
            ),
            gallery_owner=np.repeat(np.arange(len(galleries)), sizes),
            queries=GameBatch.from_sgfs(
                [sgf for games in question_sgfs for sgf in games],
                [color for colors in question_colors for color in colors],
                exact_features,
                max_moves,
            ),
            query_question=np.repeat(np.arange(len(counts)), counts),
        )

    def scores(
        self, model: MoveSequenceModel, *, embed: dict | None = None, **backend
    ) -> np.ndarray:
        """Score matrix; ``embed`` goes to ``embed_games``, the rest to the backend."""
        return self.scores_of(*self.embed(model, **(embed or {})), **backend)

    def embed(self, model: MoveSequenceModel, **kwargs) -> tuple[np.ndarray, np.ndarray]:
        """Per-game embeddings of the gallery and the question games."""
        return self.gallery.embed(model, **kwargs), self.queries.embed(model, **kwargs)

    def embed_opponents(self, model: MoveSequenceModel, **kwargs) -> tuple[np.ndarray, np.ndarray]:
        """Like :meth:`embed` for the other side of every game: what ``ensemble.rank_prior`` reads."""
        return (
            self.gallery.opponent().embed(model, **kwargs),
            self.queries.opponent().embed(model, **kwargs),
        )

    def scores_of(self, gallery: np.ndarray, queries: np.ndarray, **backend) -> np.ndarray:
        """Score matrix from embeddings returned by :meth:`embed`."""
        return prototype_scores(
            gallery,
            self.gallery_owner,
            self.gallery.black,
            queries,
            self.query_question,
            self.queries.black,
            len(self.candidate_ids),
            **backend,
        )

    def save_embeddings(
        self,
        path,
        gallery: np.ndarray,
        queries: np.ndarray,
        opponents: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """Save per-game embeddings with the layout ``ensemble.local_rerank`` reads.

        ``opponents`` (from :meth:`embed_opponents`) adds ``opp_gal`` and
        ``opp_q`` for ``ensemble.rank_prior``.
        """
        extra = {}
        if opponents is not None:
            extra = {"opp_gal": opponents[0], "opp_q": opponents[1]}
        np.savez(
            path,
            fwd_gal=gallery,
            fwd_q=queries,
            gal_owner=self.gallery_owner,
            gal_black=self.gallery.black,
            gal_hd1=self.gallery.handicap,
            q_question=self.query_question,
            q_black=self.queries.black,
            q_hd1=self.queries.handicap,
            qids=self.question_ids.astype(str),
            cids=self.candidate_ids.astype(str),
            **extra,
        )

    def result(self, scores: np.ndarray) -> EvalResult:
        return top_k_accuracy(scores, self.candidate_ids, self.truth, query_sizes=self.query_sizes)
