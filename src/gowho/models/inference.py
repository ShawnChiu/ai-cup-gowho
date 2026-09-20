"""Embedding inference for local candidate-pool evaluation."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from ..sgf import parse_moves
from .model import GoWhoModel
from .spec import FeatureSpec, game_frames


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[GoWhoModel, FeatureSpec]:
    """Load a checkpoint into eval mode, along with its preprocessing spec."""
    # Load onto the CPU regardless of where the model will run: the checkpoint
    # carries plain metadata (``player_indices``) alongside the weights, and
    # numpy cannot read those back off a CUDA tensor.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    player_indices = np.asarray(checkpoint["player_indices"])
    model = GoWhoModel(n_players=len(player_indices), **checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model"])
    spec = FeatureSpec(**checkpoint["features"])
    model = model.to(device).eval()
    model.set_channels_last(device.type == "cuda")
    return model, spec


def _is_black(color) -> bool:
    """Whether ``color`` is the black seat; anything but B/W is an error.

    The question file's layout is still unconfirmed, so a colour is as likely
    to arrive as "b" or "Black" as it is as "B". Treating those as white would
    encode the game from the opponent's seat -- swapped planes, the opponent's
    plies -- and the only symptom would be a near-random Top-5, so this refuses
    to guess.
    """
    normalized = str(color).strip().upper()
    if normalized not in ("B", "W"):
        raise ValueError(f"unexpected player colour {color!r}, expected 'B' or 'W'")
    return normalized == "B"


def _game_seed(sgf: str, seed: int) -> int:
    """A seed that depends only on the game itself, not on where it was called from."""
    digest = hashlib.blake2b(sgf.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "big") ^ seed) % (2**63)


@torch.no_grad()
def encode_sgfs(
    model: GoWhoModel,
    sgfs: Sequence[str],
    *,
    spec: FeatureSpec,
    device: torch.device,
    colors: Sequence[str] | None = None,
    batch_size: int = 32,
    samples: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Encode games and return one normalized embedding per game.

    ``colors`` is the seat the player held in each game; ``None`` means black
    throughout, which is what the competition's candidate pool and questions
    are. Colours are read strictly -- see ``_is_black``.

    Every game is seeded from its own contents, so which plies get sampled does
    not depend on how the games were batched or on how many calls came before:
    two evaluation runs compare like with like. ``samples`` averages several
    ply draws per game, trading time for a less noisy embedding.

    The model is put in eval mode: with BatchNorm in training mode the
    embeddings would depend on the batch, which is exactly what this promises
    they do not.
    """
    was_training = model.training
    model.eval()
    # Frames are built a batch at a time, not all up front: one frame is
    # k_plies x 24 x 19 x 19 floats, so a 100-game gallery at ply_samples=8
    # would otherwise sit at ~890 MB of host RAM no matter what batch_size is.
    outputs = []
    batch: list[np.ndarray] = []

    def flush() -> None:
        stacked = torch.from_numpy(np.stack(batch)).to(device)
        outputs.append(model.encode(stacked).cpu().numpy())
        batch.clear()

    try:
        for i, sgf in enumerate(sgfs):
            moves = parse_moves(sgf)
            me_is_black = True if colors is None else _is_black(colors[i])
            rng = np.random.default_rng(_game_seed(sgf, seed))
            for _ in range(samples):
                batch.append(game_frames(moves, me_is_black, spec, rng, augment=False))
                if len(batch) == batch_size:
                    flush()
        if batch:
            flush()
    finally:
        model.train(was_training)

    if not outputs:
        return np.zeros((0, model.encoder.embedding_dim), dtype=np.float32)

    embeddings = np.concatenate(outputs, axis=0)
    if samples > 1:
        embeddings = embeddings.reshape(len(sgfs), samples, -1).mean(axis=1)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=1e-12)
    return embeddings / norms
