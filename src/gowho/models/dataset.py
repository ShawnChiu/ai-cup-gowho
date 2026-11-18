"""PyTorch dataset backed by the packed :class:`gowho.data.GameStore`."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

from ..data import GameStore
from .spec import FeatureSpec, game_frames, store_handicaps


class GameDataset(Dataset):
    def __init__(
        self,
        store: GameStore,
        rows: np.ndarray,
        player_classes: dict[int, int],
        *,
        spec: FeatureSpec | None = None,
        seed: int = 0,
        augment: bool = True,
    ) -> None:
        self.store = store
        self.rows = np.asarray(rows, dtype=np.int64)
        self.spec = spec or FeatureSpec()
        self.seed = seed
        # Off for validation: under features.orientation=random_d4 an augmented
        # held-out set is scored on rotations that inference never sees, so its
        # numbers match neither the training curve nor cnn-eval.
        self.augment = augment
        self.epoch = 0

        # Pull the three columns we need out of pandas once. Touching
        # meta.iloc[row] per sample puts Series construction in the hot path of
        # every worker, for three scalars.
        meta = store.meta
        self.me_is_black = (meta["color"].to_numpy() == "B")[self.rows]
        player_idx = meta["player_idx"].to_numpy()[self.rows]
        self.classes = np.array([player_classes[int(p)] for p in player_idx], dtype=np.int64)
        self.rank_idx = meta["rank_idx"].to_numpy().astype(np.int64)[self.rows]
        self.handicaps = store_handicaps(meta, self.rows, self.spec)

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        row_index = int(self.rows[index])
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + index)
        frames = game_frames(
            self.store.moves(row_index),
            bool(self.me_is_black[index]),
            self.spec,
            rng,
            augment=self.augment,
            return_plies=self.spec.real_move_positions,
            handicap=None if self.handicaps is None else int(self.handicaps[index]),
        )
        if self.spec.real_move_positions:
            planes, plies = frames
            return (
                torch.from_numpy(planes),
                torch.from_numpy(plies.astype(np.float32)),
                torch.tensor(self.classes[index], dtype=torch.long),
                torch.tensor(self.rank_idx[index], dtype=torch.long),
            )
        return (
            torch.from_numpy(frames),
            torch.tensor(self.classes[index], dtype=torch.long),
            torch.tensor(self.rank_idx[index], dtype=torch.long),
        )


class ConcatGameDataset(ConcatDataset):
    """Several :class:`GameDataset` back to back, e.g. the contest store plus an
    external one; ``set_epoch`` reaches every part."""

    def set_epoch(self, epoch: int) -> None:
        for part in self.datasets:
            part.set_epoch(epoch)
