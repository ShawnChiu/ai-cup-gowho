"""The preprocessing a checkpoint was trained with.

Training and inference have to agree on how a game becomes planes. They cannot
agree by both reading the config, because the config is editable between the
two runs: flip ``features.orientation`` to ``canonical`` after training and
evaluation silently scores a model on boards in a frame it never saw. So the
spec travels inside the checkpoint and inference follows it, not the YAML.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..features import N_HISTORY, canonical_transform, game_planes, sample_plies


@dataclass(frozen=True)
class FeatureSpec:
    k_plies: int = 32
    opening_moves: int = 60
    opening_fraction: float = 0.5
    # None = white games sample like black ones; 0 = white games only show the
    # model their middle game and endgame.
    white_opening_fraction: float | None = None
    # Where white's opening ends, in plies; None = same as opening_moves. Lets
    # white skip only the first 30 plies while black keeps its 60-ply split.
    white_opening_moves: int | None = None
    orientation: str = "none"
    real_move_positions: bool = False
    history_planes: int = N_HISTORY
    situation: str = "none"
    # One more constant plane after everything else: 1 for an HD[1] game.
    handicap_plane: bool = False

    @classmethod
    def from_config(cls, cfg) -> FeatureSpec:
        return cls(
            k_plies=cfg.dotted("features.k_plies", 32),
            opening_moves=cfg.dotted("features.opening_moves", 60),
            opening_fraction=cfg.dotted("features.opening_fraction", 0.5),
            white_opening_fraction=cfg.dotted("features.white_opening_fraction", None),
            white_opening_moves=cfg.dotted("features.white_opening_moves", None),
            orientation=cfg.dotted("features.orientation", "none"),
            real_move_positions=cfg.dotted("features.real_move_positions", False),
            history_planes=cfg.dotted("features.history_planes", N_HISTORY),
            situation=cfg.dotted("features.situation", "none"),
            handicap_plane=cfg.dotted("features.handicap_plane", False),
        )

    def opening_fraction_for(self, me_is_black: bool) -> float:
        if me_is_black or self.white_opening_fraction is None:
            return self.opening_fraction
        return self.white_opening_fraction

    def opening_moves_for(self, me_is_black: bool) -> int:
        if me_is_black or self.white_opening_moves is None:
            return self.opening_moves
        return self.white_opening_moves

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> FeatureSpec:
        """Load old checkpoints whose feature dict predates optional fields."""
        return cls(**{**asdict(cls()), **values})


def store_handicaps(meta, rows: np.ndarray, spec: FeatureSpec) -> np.ndarray | None:
    """``HD[n]`` of each store row, or ``None`` when the spec does not use it.

    Refuses a store built before the ``hd`` column existed, and rows whose
    record had no tag (stored as -1), instead of treating them as even games.
    """
    if not spec.handicap_plane:
        return None
    if "hd" not in meta.columns:
        raise ValueError(
            "features.handicap_plane needs the store's hd column; rebuild it with build-dataset"
        )
    hd = meta["hd"].to_numpy()[rows].astype(np.int64)
    if (hd < 0).any():
        raise ValueError(f"{int((hd < 0).sum())} games have no HD tag in the store")
    return hd


def game_frames(
    moves: np.ndarray,
    me_is_black: bool,
    spec: FeatureSpec,
    rng: np.random.Generator,
    *,
    augment: bool,
    transform_override: int | None = None,
    plies_override: np.ndarray | None = None,
    return_plies: bool = False,
    handicap: int | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Sample plies and build ``(k_plies, NUM_CHANNELS, 19, 19)`` for one game.

    ``augment=False`` at inference: ``random_d4`` is a training-time
    augmentation, so evaluating with it would just add variance. ``canonical``
    is a genuine change of frame and therefore applies on both sides.

    ``handicap`` is the game's ``HD[n]``. A spec with ``handicap_plane`` refuses
    to run without it rather than assume an even game.
    """
    if spec.handicap_plane and handicap is None:
        raise ValueError("this spec has handicap_plane on, so every game needs its HD value")
    plies = (
        np.asarray(plies_override, dtype=np.int32)
        if plies_override is not None
        else sample_plies(
            len(moves),
            me_is_black,
            spec.k_plies,
            rng,
            opening_moves=spec.opening_moves_for(me_is_black),
            opening_fraction=spec.opening_fraction_for(me_is_black),
        )
    )
    if transform_override is not None:
        transform = transform_override
    else:
        transform = 0
        if spec.orientation == "canonical":
            transform = canonical_transform(moves)
        elif spec.orientation == "random_d4" and augment:
            transform = int(rng.integers(8))
    frames = game_planes(
        moves,
        plies,
        me_is_black,
        transform=transform,
        history_planes=spec.history_planes,
        situation=spec.situation,
        handicap_plane=spec.handicap_plane,
        handicap=0 if handicap is None else handicap,
    )
    return (frames, plies) if return_plies else frames
