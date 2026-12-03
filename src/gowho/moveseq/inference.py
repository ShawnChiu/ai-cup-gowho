"""Load a move-sequence checkpoint and turn games into embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..models.inference import _is_black
from ..sgf import parse_handicap, parse_moves
from .features import move_features
from .model import PAD, MoveSequenceModel, PoolTeacher, attach_pool_teacher, pad_games

# Keys of the first prototype's checkpoints (``cfg`` instead of ``model``).
_LEGACY_KWARGS = {
    "d": "dim",
    "layers": "layers",
    "heads": "heads",
    "ffn": "ffn",
    "dropout": "dropout",
    "R": "patch_radius",
    "patch": "approx_patch",
    "exact": "exact_features",
    "margin": "arcface_margin",
}


def save_checkpoint(path: Path, model: MoveSequenceModel, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "moveseq",
        "state": model.state_dict(),
        "model": model.kwargs,
        "n_players": model.identity_head.weight.shape[0],
    }
    teacher = model.__dict__.get("pool_teacher")
    if teacher is not None:
        payload["pool_teacher"] = {"path": teacher.source, "gamma": teacher.gamma}
    payload.update(extra or {})
    torch.save(payload, path)


def load_pool_teacher(path: str | Path, gamma: float, device: torch.device) -> PoolTeacher:
    """A next-move checkpoint (with ``next_head``) as a frozen :class:`PoolTeacher`."""
    saved = torch.load(Path(path), map_location="cpu", weights_only=False)
    if "next_head" not in saved:
        raise ValueError(f"{path} has no next_head to compute p_t with")
    encoder = load_checkpoint(path, device)
    dim = encoder.kwargs["dim"]
    head = torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Linear(dim, PAD))
    head.load_state_dict(saved["next_head"])
    return PoolTeacher(encoder, head.to(device), gamma, source=str(path))


def load_checkpoint(path: str | Path, device: torch.device) -> MoveSequenceModel:
    """Rebuild the model a checkpoint was trained with, in eval mode.

    A model trained with ``train.pool_weight_teacher`` comes back with its pool
    teacher attached, so it embeds games the way it was trained.
    """
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    state = checkpoint["state"]
    if "model" in checkpoint:
        kwargs = dict(checkpoint["model"])
    else:
        legacy = checkpoint["cfg"]
        kwargs = {new: legacy[old] for old, new in _LEGACY_KWARGS.items() if old in legacy}
        kwargs["approx_patch"] = bool(kwargs.get("approx_patch", True))
        kwargs["exact_features"] = int(kwargs.get("exact_features", 0))
        kwargs["patch_radius"] = int(kwargs.get("patch_radius", 3))
        state = {("identity_head.weight" if k == "weight" else k): v for k, v in state.items()}
    model = MoveSequenceModel(checkpoint["n_players"], **kwargs)
    model.load_state_dict(state)
    model = model.to(device).eval()
    teacher = checkpoint.get("pool_teacher")
    if teacher is not None:
        attach_pool_teacher(model, load_pool_teacher(teacher["path"], teacher["gamma"], device))
    return model


@torch.no_grad()
def embed_games(
    model: MoveSequenceModel,
    moves: np.ndarray,
    black: np.ndarray,
    handicap: np.ndarray,
    features: np.ndarray | None = None,
    *,
    batch_size: int = 256,
    d4_tta: bool = False,
    amp: bool = True,
) -> np.ndarray:
    """Raw (not normalised) embeddings of padded games, ``(n_games, dim)`` float32.

    ``d4_tta`` averages the 8 board symmetries; only meaningful for a model
    trained with ``train.d4``.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    use_amp = amp and device.type == "cuda"
    out = []
    for start in range(0, len(moves), batch_size):
        stop = start + batch_size
        m = torch.as_tensor(np.asarray(moves[start:stop])).long().to(device)
        length = max(int((m != PAD).sum(1).max()), 1)
        m = m[:, :length]
        b = torch.as_tensor(np.asarray(black[start:stop])).to(device)
        h = torch.as_tensor(np.asarray(handicap[start:stop])).to(device)
        f = None
        if features is not None:
            f = torch.as_tensor(np.asarray(features[start:stop, :length])).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if d4_tta:
                e = (
                    sum(
                        model.encode(m, b, h, f, torch.full((len(m),), k, device=device)).float()
                        for k in range(8)
                    )
                    / 8
                )
            else:
                e = model.encode(m, b, h, f).float()
        out.append(e.cpu().numpy())
    model.train(was_training)
    return np.concatenate(out) if out else np.zeros((0, model.embedding_dim), np.float32)


def encode_sgfs(
    model: MoveSequenceModel,
    sgfs: list[str],
    colors: list[str],
    *,
    batch_size: int = 256,
    d4_tta: bool = False,
) -> np.ndarray:
    """Raw embeddings of SGF strings; ``colors`` is the identified player's seat per game."""
    games = [parse_moves(sgf) for sgf in sgfs]
    black = np.array([_is_black(color) for color in colors], dtype=bool)
    handicap = np.array([parse_handicap(sgf) == 1 for sgf in sgfs], dtype=bool)
    features = None
    if model.exact_features:
        features = move_features(games, model.exact_features, model.max_moves)
    return embed_games(
        model,
        pad_games(games, model.max_moves),
        black,
        handicap,
        features,
        batch_size=batch_size,
        d4_tta=d4_tta,
    )
