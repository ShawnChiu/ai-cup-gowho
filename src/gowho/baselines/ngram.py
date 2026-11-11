"""Opening-repertoire baseline: no neural network, no GPU.

Authorship attribution treats a text as a bag of character n-grams; a Go player's
fuseki is the same kind of fingerprint. Which corner they open in, which joseki
they steer towards and in what order are all habits that survive into a bag of
opening n-grams.

This exists for three reasons:

1. it gives a floor -- if this cannot beat 1.25% random, the bug is in the data
   pipeline or the scoring protocol, not in any model;
2. it is the cheapest possible end-to-end test of the inference path, which the
   CNN will reuse unchanged;
3. it is nearly free ensemble diversity later, being orthogonal to anything a
   position encoder learns.

Orientation is deliberately *not* canonicalised here: the raw opening corner is
precisely the signal being exploited.

``own_moves`` keeps only the player's own moves and tags every token with their
colour. With black-only data the whole opening is fine, but once a player's
games mix colours (the added official test set), half of a white game's opening
is the opponent's, and the same habit as black and as white must not collide.
On a 600-candidate x 10-game mock with 1-5-game questions it raised the n-gram
score from 0.16 to 0.30.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..sgf import parse_moves


def game_tokens(
    moves: np.ndarray, n_opening: int = 30, orders: tuple[int, ...] = (1, 2, 3)
) -> list[str]:
    """Tokenise a game's opening.

    Produces two token families:

    * ply-anchored unigrams ``p{t}_{point}`` -- "this person plays here on move t"
    * order-n sequences ``g{n}_{point}-{point}...`` -- move-order habits,
      independent of where in the opening they occur
    """
    head = [int(m) for m in moves[:n_opening]]
    tokens: list[str] = []

    if 1 in orders:
        tokens.extend(f"p{t}_{pos}" for t, pos in enumerate(head))

    for order in orders:
        if order < 2:
            continue
        tokens.extend(
            f"g{order}_" + "-".join(str(p) for p in head[i : i + order])
            for i in range(len(head) - order + 1)
        )
    return tokens


class OpeningNgramMatcher:
    """TF-IDF over opening n-grams, cosine-matched against candidate profiles."""

    def __init__(
        self,
        n_opening: int = 30,
        orders: tuple[int, ...] = (1, 2, 3),
        min_df: int = 2,
        sublinear_tf: bool = True,
        own_moves: bool = False,
    ) -> None:
        self.n_opening = n_opening
        self.orders = tuple(orders)
        self.own_moves = own_moves
        self.vectorizer = TfidfVectorizer(
            analyzer=lambda doc: doc,  # documents arrive pre-tokenised
            min_df=min_df,
            sublinear_tf=sublinear_tf,
            norm="l2",
        )
        self.candidate_ids: np.ndarray | None = None
        self._matrix = None

    def _document(self, sgfs, colors=None) -> list[str]:
        tokens: list[str] = []
        if not self.own_moves:
            for sgf in sgfs:
                tokens.extend(game_tokens(parse_moves(sgf), self.n_opening, self.orders))
            return tokens
        if colors is None or len(colors) != len(sgfs):
            raise ValueError("own_moves needs one colour per game")
        for sgf, color in zip(sgfs, colors):
            if color not in ("B", "W"):
                raise ValueError(f"colour must be 'B' or 'W', got {color!r}")
            moves = parse_moves(sgf)[: self.n_opening]
            own = moves[0::2] if color == "B" else moves[1::2]
            tokens.extend(color + token for token in game_tokens(own, len(own), self.orders))
        return tokens

    def fit(
        self,
        candidate_sgfs: dict[str, list[str]],
        candidate_colors: dict[str, list[str]] | None = None,
    ) -> OpeningNgramMatcher:
        """Build one profile per candidate from all of their gallery games.

        ``candidate_colors`` (the player's colour per game) is needed only with
        ``own_moves``.
        """
        self.candidate_ids = np.array(list(candidate_sgfs.keys()))
        docs = [
            self._document(
                candidate_sgfs[pid], None if candidate_colors is None else candidate_colors[pid]
            )
            for pid in self.candidate_ids
        ]
        self._matrix = self.vectorizer.fit_transform(docs)
        return self

    def score(
        self,
        question_sgfs: list[list[str]],
        query_aggregation: str = "mean",
        question_colors: list[list[str]] | None = None,
    ) -> np.ndarray:
        """Score queries, optionally aggregating per-game candidate scores.

        ``mean`` keeps the original pooled-document behavior. ``score_mean``
        averages one score vector per game, while ``vote`` counts each game's
        top-ranked candidate as one vote. Vote ties are broken by the
        ``score_mean`` similarity rather than by column order; the bonus is
        below one vote, so it never reorders different vote counts.
        """
        if self._matrix is None:
            raise RuntimeError("fit() must be called before score()")
        if question_colors is None:
            question_colors = [None] * len(question_sgfs)
        if query_aggregation == "mean":
            queries = self.vectorizer.transform(
                [
                    self._document(sgfs, colors)
                    for sgfs, colors in zip(question_sgfs, question_colors)
                ]
            )
            # Both sides are l2-normalised by the vectorizer, so the dot product is cosine.
            return np.asarray((queries @ self._matrix.T).todense(), dtype=np.float32)

        if query_aggregation not in {"score_mean", "vote"}:
            raise ValueError("query_aggregation must be 'mean', 'score_mean', or 'vote'")

        offsets = np.cumsum([0] + [len(sgfs) for sgfs in question_sgfs])
        game_documents = [
            self._document([sgf], None if colors is None else [color])
            for sgfs, colors in zip(question_sgfs, question_colors)
            for sgf, color in zip(sgfs, colors if colors is not None else [None] * len(sgfs))
        ]
        queries = self.vectorizer.transform(game_documents)
        all_game_scores = np.asarray((queries @ self._matrix.T).todense(), dtype=np.float32)
        scores = np.zeros((len(question_sgfs), self._matrix.shape[0]), dtype=np.float32)
        for question_index, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
            if start == end:
                continue
            game_scores = all_game_scores[start:end]
            mean_scores = game_scores.mean(axis=0)
            if query_aggregation == "score_mean":
                scores[question_index] = mean_scores
            else:
                winners = np.argmax(game_scores, axis=1)
                votes = np.bincount(winners, minlength=self._matrix.shape[0])
                # Cosine is in [0, 1], so the tie-break stays within [0, 0.5].
                scores[question_index] = votes + 0.5 * np.clip(mean_scores, 0.0, 1.0)
        return scores
