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
    ) -> None:
        self.n_opening = n_opening
        self.orders = tuple(orders)
        self.vectorizer = TfidfVectorizer(
            analyzer=lambda doc: doc,  # documents arrive pre-tokenised
            min_df=min_df,
            sublinear_tf=sublinear_tf,
            norm="l2",
        )
        self.candidate_ids: np.ndarray | None = None
        self._matrix = None

    def _document(self, sgfs) -> list[str]:
        tokens: list[str] = []
        for sgf in sgfs:
            tokens.extend(game_tokens(parse_moves(sgf), self.n_opening, self.orders))
        return tokens

    def fit(self, candidate_sgfs: dict[str, list[str]]) -> OpeningNgramMatcher:
        """Build one profile per candidate from all of their gallery games."""
        self.candidate_ids = np.array(list(candidate_sgfs.keys()))
        docs = [self._document(candidate_sgfs[pid]) for pid in self.candidate_ids]
        self._matrix = self.vectorizer.fit_transform(docs)
        return self

    def score(self, question_sgfs: list[list[str]]) -> np.ndarray:
        """``(n_questions, n_candidates)`` cosine similarities."""
        if self._matrix is None:
            raise RuntimeError("fit() must be called before score()")
        queries = self.vectorizer.transform([self._document(sgfs) for sgfs in question_sgfs])
        # Both sides are l2-normalised by the vectorizer, so the dot product is cosine.
        return np.asarray((queries @ self._matrix.T).todense(), dtype=np.float32)
