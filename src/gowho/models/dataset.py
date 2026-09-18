"""PyTorch dataset backed by the packed :class:`gowho.data.GameStore`."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from ..data import GameStore
from ..features import canonical_transform, game_planes, sample_plies


class GameDataset(Dataset):
    def __init__(
        self,
        store: GameStore,
        rows: np.ndarray,
        player_classes: dict[int, int],
        *,
        k_plies: int = 32,
        opening_moves: int = 60,
        opening_fraction: float = 0.5,
        orientation: str = "none",
        seed: int = 0,
    ) -> None:
        self.store = store
        self.rows = np.asarray(rows, dtype=np.int64)
        self.player_classes = player_classes
        self.k_plies = k_plies
        self.opening_moves = opening_moves
        self.opening_fraction = opening_fraction
        self.orientation = orientation
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row_index = int(self.rows[index])
        row = self.store.meta.iloc[row_index]
        moves = self.store.moves(row_index)
        me_is_black = row["color"] == "B"
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + index)
        plies = sample_plies(
            len(moves),
            me_is_black,
            self.k_plies,
            rng,
            opening_moves=self.opening_moves,
            opening_fraction=self.opening_fraction,
        )
        transform = 0
        if self.orientation == "canonical":
            transform = canonical_transform(moves)
        elif self.orientation == "random_d4":
            transform = int(rng.integers(8))
        planes = game_planes(moves, plies, me_is_black, transform=transform)
        player_idx = int(row["player_idx"])
        return (
            torch.from_numpy(planes),
            torch.tensor(self.player_classes[player_idx], dtype=torch.long),
            torch.tensor(int(row["rank_idx"]), dtype=torch.long),
        )
