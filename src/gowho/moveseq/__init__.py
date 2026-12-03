"""Move-sequence Transformer for player identification.

A second model family beside the board CNN of :mod:`gowho.models`: it reads the
whole game as one token per move instead of 32 sampled board positions.

    features.py    exact per-move board features from one numba replay
    model.py       token embeddings -> Transformer -> mean over the player's moves
    training.py    full-GPU training loop (no DataLoader), ArcFace over train players
    inference.py   checkpoints and game embeddings
    evaluation.py  scoring on a mock evaluation set

One epoch over the 870k training games takes 15 minutes on an RTX 3070 Ti,
against 92 for the CNN.
"""

from .model import PAD, MoveSequenceModel, pad_games

__all__ = ["PAD", "MoveSequenceModel", "pad_games"]
