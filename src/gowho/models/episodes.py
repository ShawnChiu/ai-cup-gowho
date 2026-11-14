"""Test-shaped training batches: a few players, each with a gallery and a question.

ArcFace scores one game against a fixed per-player centre, but the second
official test set compares a 1--5 game question with 10-game galleries of
players the model has never seen. An episode reproduces that inside a batch:
``players`` training players, each contributing ``support`` games that are
averaged into a prototype and ``q`` further games that form the question, with
``q`` drawn from ``query_sizes`` once per batch. The loss asks every question
to pick its own player's prototype out of the batch.

Games are drawn regardless of colour, so galleries and questions mix black and
white the way the official files do.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Sampler


class EpisodeBatchSampler(Sampler[list[int]]):
    """Yield dataset indices grouped player by player: ``[p0 g0..gG-1, p1 ..., ...]``.

    Args:
        players: player id of every dataset row, in dataset order.
        players_per_batch: how many players share a batch (the softmax's size).
        support: gallery games per player.
        query_sizes: question lengths; one is drawn per batch, so every player
            in a batch contributes ``support + q`` games.
        n_batches: batches per epoch.
        seed: base seed; :meth:`set_epoch` varies it per epoch.
    """

    def __init__(
        self,
        players: np.ndarray,
        *,
        players_per_batch: int,
        support: int,
        query_sizes: Sequence[int],
        n_batches: int,
        seed: int = 0,
    ) -> None:
        if players_per_batch < 2:
            raise ValueError("an episode needs at least two players to tell apart")
        if support < 1 or not query_sizes or min(query_sizes) < 1:
            raise ValueError("support and every query size must be at least 1")
        self.players_per_batch = int(players_per_batch)
        self.support = int(support)
        self.query_sizes = tuple(int(q) for q in query_sizes)
        self.n_batches = int(n_batches)
        self.seed = seed
        self.epoch = 0

        needed = self.support + max(self.query_sizes)
        players = np.asarray(players)
        order = np.argsort(players, kind="stable")
        ids, starts, counts = np.unique(players[order], return_index=True, return_counts=True)
        self.rows = {
            int(p): order[s : s + c] for p, s, c in zip(ids, starts, counts) if c >= needed
        }
        self.eligible = np.array(sorted(self.rows), dtype=np.int64)
        if len(self.eligible) < self.players_per_batch:
            raise ValueError(
                f"only {len(self.eligible)} players hold {needed}+ games, "
                f"fewer than players_per_batch={self.players_per_batch}"
            )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + 7_919 * self.epoch)
        for _ in range(self.n_batches):
            per_player = self.support + int(rng.choice(self.query_sizes))
            chosen = rng.choice(self.eligible, size=self.players_per_batch, replace=False)
            batch: list[int] = []
            for player in chosen:
                batch.extend(rng.choice(self.rows[int(player)], size=per_player, replace=False))
            yield [int(i) for i in batch]


def episode_loss(
    embeddings: torch.Tensor, players_per_batch: int, support: int, scale: float = 32.0
) -> torch.Tensor:
    """Cross-entropy of each player's question against every prototype in the batch.

    ``embeddings`` is laid out as :class:`EpisodeBatchSampler` yields it: player
    by player, the first ``support`` games of each player forming the
    prototype and the rest the question. Both are means of unit vectors,
    re-normalised, so the logits are ``scale`` times a cosine like ArcFace's.
    """
    total = embeddings.shape[0]
    if total % players_per_batch:
        raise ValueError(f"{total} games do not split over {players_per_batch} players")
    per_player = total // players_per_batch
    if per_player <= support:
        raise ValueError(f"{per_player} games per player leave no question after {support}")
    games = F.normalize(embeddings.float(), dim=-1).view(players_per_batch, per_player, -1)
    prototypes = F.normalize(games[:, :support].mean(dim=1), dim=-1)
    questions = F.normalize(games[:, support:].mean(dim=1), dim=-1)
    logits = scale * questions @ prototypes.T
    target = torch.arange(players_per_batch, device=embeddings.device)
    return F.cross_entropy(logits, target)
