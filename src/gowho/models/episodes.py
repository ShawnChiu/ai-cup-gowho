"""Test-shaped training batches: a few players, each with a gallery and a question.

ArcFace scores one game against a fixed per-player centre, but the second
official test set compares a 1--5 game question with 10-game galleries of
players the model has never seen. An episode reproduces that inside a batch:
``players`` training players, each contributing ``support`` games that are
averaged into a prototype and ``q`` further games that form the question, with
``q`` drawn from ``query_sizes`` once per batch. The loss asks every question
to pick its own player's prototype out of the batch.

Games are drawn regardless of colour, so galleries and questions mix black and
white the way the official files do. By default the prototype ignores colour;
with ``colour_shrinkage`` set, it is built the way the submission scores the
added set (``gowho.matching.colour_prototypes``): a black and a white prototype
per player, each pulled towards the player's all-game mean, and every question
game compared with the prototype of its own colour. A large shrinkage tends to
the colour-blind version.

:func:`colour_alignment_loss` is an optional extra term that pulls a player's
mean black embedding towards their mean white embedding, so that the few games
a candidate has of one colour still help with questions of the other.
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
    embeddings: torch.Tensor,
    players_per_batch: int,
    support: int,
    scale: float = 32.0,
    *,
    is_black: torch.Tensor | None = None,
    colour_shrinkage: float | None = None,
) -> torch.Tensor:
    """Cross-entropy of each player's question against every prototype in the batch.

    ``embeddings`` is laid out as :class:`EpisodeBatchSampler` yields it: player
    by player, the first ``support`` games of each player forming the
    prototype and the rest the question.

    Without ``colour_shrinkage`` the prototype and the question are means of
    unit vectors, re-normalised, and the logit is ``scale`` times their cosine.
    With it (``is_black`` then gives each game's colour) every player gets a
    black and a white prototype, ``(sum_colour + s * mean_all) / (n_colour + s)``
    re-normalised, and a question's logit for a player is ``scale`` times the
    mean cosine of its games with that player's same-colour prototype: the
    submission's rule for the added set.
    """
    total = embeddings.shape[0]
    if total % players_per_batch:
        raise ValueError(f"{total} games do not split over {players_per_batch} players")
    per_player = total // players_per_batch
    if per_player <= support:
        raise ValueError(f"{per_player} games per player leave no question after {support}")
    games = F.normalize(embeddings.float(), dim=-1).view(players_per_batch, per_player, -1)
    gallery, questions = games[:, :support], games[:, support:]
    target = torch.arange(players_per_batch, device=embeddings.device)

    if colour_shrinkage is None:
        prototypes = F.normalize(gallery.mean(dim=1), dim=-1)
        question = F.normalize(questions.mean(dim=1), dim=-1)
        return F.cross_entropy(scale * question @ prototypes.T, target)

    if is_black is None:
        raise ValueError("colour_shrinkage needs every game's colour (is_black)")
    black = is_black.view(players_per_batch, per_player).to(games.dtype)
    gallery_black, question_black = black[:, :support], black[:, support:]
    mean_all = gallery.mean(dim=1)  # (P, d)
    protos = []
    for weight in (gallery_black, 1 - gallery_black):  # black, then white
        summed = (gallery * weight.unsqueeze(-1)).sum(dim=1)
        count = weight.sum(dim=1, keepdim=True)
        protos.append(
            F.normalize((summed + colour_shrinkage * mean_all) / (count + colour_shrinkage), dim=-1)
        )
    # cosine of every question game with every player's black / white prototype
    to_black = torch.einsum("pqd,cd->pqc", questions, protos[0])
    to_white = torch.einsum("pqd,cd->pqc", questions, protos[1])
    same_colour = torch.where(question_black.unsqueeze(-1) > 0.5, to_black, to_white)
    return F.cross_entropy(scale * same_colour.mean(dim=1), target)


def colour_alignment_loss(
    embeddings: torch.Tensor, players_per_batch: int, is_black: torch.Tensor
) -> torch.Tensor:
    """``1 - cos`` between each player's mean black and mean white embedding.

    Uses every game of the episode (gallery and question). Players holding
    only one colour in the batch are skipped; a batch with none holding both
    returns zero. The episode or ArcFace loss keeps players apart, so this term
    only removes the part of the embedding that tracks the seat, not the part
    that tracks the person.
    """
    per_player = embeddings.shape[0] // players_per_batch
    games = F.normalize(embeddings.float(), dim=-1).view(players_per_batch, per_player, -1)
    black = is_black.view(players_per_batch, per_player).to(games.dtype).unsqueeze(-1)
    n_black, n_white = black.sum(dim=1), (1 - black).sum(dim=1)
    both = ((n_black > 0) & (n_white > 0)).squeeze(-1)
    if not both.any():
        return embeddings.new_zeros(())
    mean_black = F.normalize((games * black).sum(dim=1) / n_black.clamp(min=1), dim=-1)
    mean_white = F.normalize((games * (1 - black)).sum(dim=1) / n_white.clamp(min=1), dim=-1)
    return (1 - (mean_black * mean_white).sum(dim=-1))[both].mean()
