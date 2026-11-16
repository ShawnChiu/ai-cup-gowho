"""Embedding inference for local candidate-pool evaluation."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from ..features import sample_plies, stratified_ply_draws
from ..sgf import parse_handicap, parse_moves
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
    spec = FeatureSpec.from_dict(checkpoint["features"])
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


def normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale every row to unit length."""
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True).clip(min=1e-12)


def group_means(
    embeddings: np.ndarray, counts: Sequence[int], *, renormalize: bool = True
) -> np.ndarray:
    """Mean of each consecutive run of ``counts[i]`` rows, re-normalized by default.

    This is how a flat ``encode_sgfs`` call over many galleries or questions is
    folded back into one vector per group: encoding the games in one call keeps
    every batch full, where one call per group leaves a ragged tail each time.
    """
    counts = np.asarray(counts)
    bounds = np.concatenate([[0], np.cumsum(counts)])
    if bounds[-1] != len(embeddings):
        raise ValueError(f"{len(embeddings)} embeddings do not split into {counts.sum()}")
    means = np.stack([embeddings[a:b].mean(axis=0) for a, b in zip(bounds, bounds[1:])])
    return normalize(means) if renormalize else means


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
    d4_tta: bool = False,
    progress: Callable[[int], None] | None = None,
    raw: bool = False,
    stratified: bool = False,
    return_draws: bool = False,
) -> np.ndarray:
    """Encode games and return one embedding per game, L2-normalized unless ``raw``.

    ``colors`` is the seat the player held in each game; ``None`` means black
    throughout, which is what the competition's candidate pool and questions
    are. Colours are read strictly -- see ``_is_black``.

    Every game is seeded from its own contents, so which plies get sampled does
    not depend on how the games were batched or on how many calls came before:
    two evaluation runs compare like with like. ``samples`` averages several
    ply draws per game, trading time for a less noisy embedding. ``d4_tta``
    additionally averages the eight fixed board symmetries for every draw.
    ``progress``, if given, is called after every forward batch with the number
    of games encoded so far.

    ``raw=True`` returns the encoder's raw output instead (still averaged over
    draws). That is what the rank head was trained on: it is a plain linear
    layer over the LayerNorm output, whose norm is about sqrt(embedding_dim), so
    feeding it unit vectors shrinks every logit but the bias.

    ``stratified=True`` makes the ``samples`` draws of a game walk through its
    plies without repeats (:func:`gowho.features.stratified_ply_draws`), so
    around five draws cover the whole game; independent draws keep re-picking
    some plies and miss others. ``return_draws=True`` returns one vector per
    draw, ``(n_games, samples, dim)``, each normalised unless ``raw``, so a
    caller can compare 1..``samples`` draws without encoding again.

    ``d4_tta`` is refused unless the checkpoint trained with ``random_d4``.
    The eight views are the game's whole D4 orbit whatever frame they start
    from, so under ``canonical`` seven of them are frames the model never saw,
    and under ``none`` the average is rotation-invariant -- exactly the corner
    habit that orientation keeps is averaged away.

    The model is put in eval mode: with BatchNorm in training mode the
    embeddings would depend on the batch, which is exactly what this promises
    they do not.
    """
    if d4_tta and spec.orientation != "random_d4":
        raise ValueError(
            f"d4_tta needs a checkpoint trained with orientation=random_d4, "
            f"this one used {spec.orientation!r}"
        )
    was_training = model.training
    model.eval()
    # Frames are built a batch at a time, not all up front: one frame is
    # k_plies x 24 x 19 x 19 floats, so a 100-game gallery at ply_samples=8
    # would otherwise sit at ~890 MB of host RAM no matter what batch_size is.
    outputs = []
    batch: list[np.ndarray] = []
    position_batch: list[np.ndarray] = []
    use_real_move_positions = model.encoder.use_real_move_positions
    # Games whose every frame has been queued; all of them are encoded once the
    # next flush returns, which is what ``progress`` reports.
    queued_games = 0

    def flush() -> None:
        stacked = torch.from_numpy(np.stack(batch)).to(device)
        positions = None
        if use_real_move_positions:
            positions = torch.from_numpy(np.stack(position_batch)).to(device)
        outputs.append(model.encode(stacked, positions).cpu().numpy())
        batch.clear()
        position_batch.clear()
        if progress is not None:
            progress(queued_games)

    try:
        for i, sgf in enumerate(sgfs):
            moves = parse_moves(sgf)
            handicap = None
            if spec.handicap_plane:
                handicap = parse_handicap(sgf)
                if handicap is None:
                    raise ValueError(
                        f"game {i} has no HD tag, which this checkpoint's handicap plane needs"
                    )
            me_is_black = True if colors is None else _is_black(colors[i])
            rng = np.random.default_rng(_game_seed(sgf, seed))
            transforms = range(8) if d4_tta else (None,)
            if stratified:
                draws = stratified_ply_draws(
                    len(moves),
                    me_is_black,
                    spec.k_plies,
                    rng,
                    draws=samples,
                    opening_moves=spec.opening_moves_for(me_is_black),
                    opening_fraction=spec.opening_fraction_for(me_is_black),
                )
            for draw in range(samples):
                if stratified:
                    plies = draws[draw]
                else:
                    plies = sample_plies(
                        len(moves),
                        me_is_black,
                        spec.k_plies,
                        rng,
                        opening_moves=spec.opening_moves_for(me_is_black),
                        opening_fraction=spec.opening_fraction_for(me_is_black),
                    )
                for transform in transforms:
                    result = game_frames(
                        moves,
                        me_is_black,
                        spec,
                        rng,
                        augment=False,
                        transform_override=transform,
                        plies_override=plies,
                        return_plies=use_real_move_positions,
                        handicap=handicap,
                    )
                    if use_real_move_positions:
                        frames, _ = result
                        position_batch.append(plies.astype(np.float32))
                    else:
                        frames = result
                    batch.append(frames)
                    if len(batch) == batch_size:
                        flush()
            queued_games = i + 1
        if batch:
            flush()
        elif progress is not None and sgfs:
            # The last frame filled a batch, so that flush ran before the last
            # game was counted and reported one short.
            progress(queued_games)
    finally:
        model.train(was_training)

    if not outputs:
        shape = (
            (0, samples, model.encoder.embedding_dim)
            if return_draws
            else (0, model.encoder.embedding_dim)
        )
        return np.zeros(shape, dtype=np.float32)

    embeddings = np.concatenate(outputs, axis=0)
    if return_draws:
        per_draw = embeddings.reshape(len(sgfs), samples, 8 if d4_tta else 1, -1).mean(axis=2)
        if raw:
            return per_draw
        return per_draw / np.linalg.norm(per_draw, axis=-1, keepdims=True).clip(min=1e-12)
    draws_per_game = samples * (8 if d4_tta else 1)
    if draws_per_game > 1:
        embeddings = embeddings.reshape(len(sgfs), draws_per_game, -1).mean(axis=1)
    return embeddings if raw else normalize(embeddings)
