"""Training loop for the W3 model."""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..board import IllegalMoveError, snapshots
from ..data import GameStore
from ..features import num_channels, played_channel
from ..splits import load_splits
from ..utils.device import resolve_device
from ..utils.logging import get_logger
from .curves import TrainingHistory
from .dataset import ConcatGameDataset, GameDataset
from .episodes import EpisodeBatchSampler, colour_alignment_loss, episode_loss
from .model import GoWhoModel
from .spec import FeatureSpec


def _model_kwargs(cfg) -> dict:
    # Shapes the data dictates come from FeatureSpec, so a default changed
    # there cannot leave the model expecting different inputs.
    spec = FeatureSpec.from_config(cfg)
    return {
        "in_channels": num_channels(spec.history_planes, spec.situation, spec.handicap_plane),
        "embedding_dim": cfg.dotted("model.embedding_dim", 256),
        "cnn_channels": cfg.dotted("model.cnn_channels", 128),
        "cnn_blocks": cfg.dotted("model.cnn_blocks", 8),
        "transformer_layers": cfg.dotted("model.transformer_layers", 4),
        "transformer_heads": cfg.dotted("model.transformer_heads", 8),
        "transformer_ffn": cfg.dotted("model.transformer_ffn", 1024),
        "max_plies": spec.k_plies,
        "dropout": cfg.dotted("model.dropout", 0.1),
        "arcface_scale": cfg.dotted("model.arcface_scale", 32.0),
        "arcface_margin": cfg.dotted("model.arcface_margin", 0.2),
        "use_real_move_positions": spec.real_move_positions,
        "sequence_pooling": cfg.dotted("model.sequence_pooling", "mean"),
        "board_projection": cfg.dotted("model.board_projection", "flatten"),
        "global_pool": cfg.dotted("model.global_pool", "mean_max"),
        # Situation and handicap planes go after the played-move plane, so it
        # is no longer the last channel once they are on.
        "played_channel": played_channel(spec.history_planes),
    }


def build_model(cfg, n_players: int) -> GoWhoModel:
    return GoWhoModel(n_players=n_players, **_model_kwargs(cfg))


def _count(module: nn.Module | None) -> int:
    return 0 if module is None else sum(p.numel() for p in module.parameters())


def parameter_counts(model: GoWhoModel) -> dict[str, int]:
    """Parameter count of the whole model and of each part, for the training log.

    The board projection is split out from the CNN trunk because it is what the
    ``model.board_projection`` options change, and under ``flatten`` it alone
    outweighs the rest of the encoder.
    """
    board = model.encoder.board
    projection = (
        _count(board.projection)
        + _count(board.reduce)
        + _count(board.global_pool)
        + _count(board.point_embedding)
    )
    sequence = _count(model.encoder) - _count(board)
    return {
        "total": _count(model),
        "cnn": _count(board) - projection,
        "projection": projection,
        "transformer": sequence,
        "identity_head": _count(model.identity_head),
        "rank_head": _count(model.rank_head),
    }


def _optimizer_kwargs(cfg) -> dict:
    """The optimizer hyperparameters the config owns.

    One place, because a resume has to re-apply *all* of them: the saved
    param_groups carry the values the previous run was using, and a config
    change between runs has to win over them.
    """
    return {
        "lr": cfg.dotted("train.learning_rate", 3e-4),
        "weight_decay": cfg.dotted("train.weight_decay", 1e-4),
    }


def _save_checkpoint(
    output: Path,
    model: GoWhoModel,
    cfg,
    train_player_indices: np.ndarray,
    step: int,
    epoch: int = 0,
    optimizer=None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "model_kwargs": _model_kwargs(cfg),
        "features": FeatureSpec.from_config(cfg).as_dict(),
        # A tensor, not the numpy array: it keeps the checkpoint loadable
        # with weights_only=True.
        "player_indices": torch.as_tensor(train_player_indices),
        "step": step,
        # Where the *next* run should start counting epochs, so a resumed run
        # draws different plies instead of replaying epoch 0's sampling.
        "epoch": epoch,
    }
    # Roughly triples the file (AdamW carries two moments per parameter), and
    # it is what makes `train.resume` a real continuation rather than a warm
    # start from the weights alone.
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    torch.save(state, output)


def _load_resume(
    path: Path, model: GoWhoModel, optimizer, cfg, steps_per_epoch: int
) -> tuple[int, int]:
    """Restore a previous run into ``model``/``optimizer``; return (step, epoch).

    Checkpoints written before optimizer state was saved still load: the
    weights come back and only the AdamW moments restart, which is a warm
    start rather than an exact continuation. Either way the learning-rate
    curve is keyed on the returned global step, so the resumed run carries on
    down the same decay instead of warming up again.
    """
    log = get_logger()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    saved_kwargs = checkpoint.get("model_kwargs", {})
    changed = {
        key: (value, saved_kwargs[key])
        for key, value in _model_kwargs(cfg).items()
        if key in saved_kwargs and saved_kwargs[key] != value
    }
    if changed:
        # load_state_dict below would fail on a shape mismatch anyway; say why.
        log.warning(
            "resume: config disagrees with the checkpoint (config, checkpoint): %s", changed
        )
    # Orientation and ply sampling never touch a weight shape, so nothing else
    # would notice them change; the checkpoints this run writes would then
    # record only the new spec, and cnn-eval would treat the whole run as if it
    # had been trained that way. Keys an older checkpoint lacks are skipped.
    saved_features = checkpoint.get("features", {})
    changed_features = {
        key: (value, saved_features[key])
        for key, value in FeatureSpec.from_config(cfg).as_dict().items()
        if key in saved_features and saved_features[key] != value
    }
    if changed_features:
        log.warning(
            "resume: features disagree with the checkpoint (config, checkpoint): %s;"
            " checkpoints from this run will record the config's",
            changed_features,
        )
    model.load_state_dict(checkpoint["model"])

    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        # load_state_dict brings the whole saved param_groups back, so the
        # config has to be re-applied over it: otherwise the decayed learning
        # rate becomes LambdaLR's base and scales the new run down from there,
        # and a weight_decay changed between runs is silently ignored.
        for group in optimizer.param_groups:
            group.update(_optimizer_kwargs(cfg))
            group["initial_lr"] = group["lr"]
    else:
        log.warning("resume: %s has no optimizer state, warm-starting the weights only", path)

    step = int(checkpoint.get("step", 0))
    # Checkpoints from before this field existed get an epoch inferred from the
    # step count; without it the resumed run would set_epoch(0) and replay the
    # first epoch's ply draws move for move. Rounded *up*: any progress into an
    # epoch means the next run should move past it, and steps-per-epoch shifts
    # slightly with the holdout size, so the division rarely comes out exact.
    epoch = int(checkpoint.get("epoch", math.ceil(step / max(1, steps_per_epoch))))
    log.info("resumed from %s at step=%d epoch=%d", path, step, epoch)
    return step, epoch


def _load_init(path: Path, model: GoWhoModel) -> None:
    """Warm-start ``model`` from the weights of ``path`` (``train.init_checkpoint``).

    Unlike ``train.resume`` nothing but the weights comes back: the optimizer,
    step and LR curve start fresh. The identity head may have grown (extra
    players appended as new classes): the checkpoint's rows are copied into the
    first classes and the rest keep their fresh initialisation.
    """
    log = get_logger()
    saved = torch.load(path, map_location="cpu", weights_only=True)["model"]
    state = model.state_dict()
    grown = []
    for key, value in saved.items():
        target = state[key]
        if value.shape != target.shape:
            if value.shape[1:] != target.shape[1:] or value.shape[0] > target.shape[0]:
                raise ValueError(
                    f"{path}: {key} is {tuple(value.shape)}, model has {tuple(target.shape)}"
                )
            target[: value.shape[0]] = value
            grown.append(key)
        else:
            target.copy_(value)
    model.load_state_dict(state)
    log.info("weights initialised from %s (grown along the class axis: %s)", path, grown or "none")


def legal_rows(store: GameStore, rows: np.ndarray) -> np.ndarray:
    """``rows`` without the games whose full replay hits a suicide or occupied point.

    Some external servers allow suicide; the feature pipeline refuses such a
    record and would kill a loader worker mid-epoch.
    """
    keep = np.ones(len(rows), dtype=bool)
    for i, row in enumerate(rows):
        moves = store.moves(int(row))
        try:
            snapshots(moves, np.array([len(moves)], dtype=np.int32))
        except IllegalMoveError:
            keep[i] = False
    return rows[keep]


def masked_rank_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Rank cross-entropy over the games that have a rank (``-1`` = unknown)."""
    known = target >= 0
    total = F.cross_entropy(logits.float(), target.clamp(min=0), reduction="none")
    return (total * known).sum() / known.sum().clamp(min=1)


def split_holdout(rows: np.ndarray, n_val: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Carve a fixed slice of games out of the train rows for validation.

    The held-out games belong to *training* players on purpose: the ArcFace head
    only has classes for those, and what this measures is whether the model is
    memorising games instead of habits. Generalising to unseen players is a
    different question, and `cnn-eval` on the val split is what answers it.

    Never takes more than a fifth of the data, however large ``n_val`` is.
    """
    n_val = min(int(n_val), len(rows) // 5)
    if n_val <= 0:
        return rows, np.empty(0, dtype=rows.dtype)
    picked = np.random.default_rng(seed).choice(len(rows), size=n_val, replace=False)
    holdout = np.zeros(len(rows), dtype=bool)
    holdout[picked] = True
    return rows[~holdout], rows[holdout]


LR_SCHEDULES = ("cosine", "none")


TRAIN_SAMPLINGS = ("game", "sqrt", "player")


def sampling_weights(players: np.ndarray, mode: str) -> np.ndarray | None:
    """Per-game draw weights for ``train.sampling``; None means plain shuffling.

    ``game``
        Every game once per epoch, so a player counts in proportion to how many
        games they have -- the top tenth of the training players then supply
        over 40% of the gradient.
    ``sqrt``
        A player's share grows with the square root of their game count: light
        players count for more, without each of their few games being drawn so
        often that the head simply memorises them.
    ``player``
        Every player counts the same.
    """
    if mode not in TRAIN_SAMPLINGS:
        raise ValueError(f"train.sampling must be one of {TRAIN_SAMPLINGS}, got {mode!r}")
    if mode == "game":
        return None
    _, inverse, counts = np.unique(players, return_inverse=True, return_counts=True)
    games_of_player = counts[inverse].astype(np.float64)
    return games_of_player**-0.5 if mode == "sqrt" else 1.0 / games_of_player


def lr_factor(
    step: int, *, warmup: int, total: int, schedule: str = "cosine", min_factor: float = 0.05
) -> float:
    """Learning-rate multiplier for a 0-based optimizer step.

    Always a linear warmup first: ArcFace at scale=32 diverges in the first few
    hundred steps without it. After that, ``schedule`` picks the shape:

    ``cosine``
        Decay to ``min_factor`` of the base rate over ``total`` steps. Needs the
        length of the whole run up front.
    ``none``
        Hold the base rate. For a run whose length is not settled yet -- keep
        extending it, then anneal with one short low-``learning_rate`` run at the
        end rather than letting it stop at full rate.

    An unknown name raises rather than quietly holding the base rate: a typo in
    ``train.lr_schedule`` would otherwise turn a whole overnight run's decay off
    with nothing in the log to show for it.
    """
    if schedule not in LR_SCHEDULES:
        raise ValueError(f"train.lr_schedule must be one of {LR_SCHEDULES}, got {schedule!r}")
    if warmup and step < warmup:
        return (step + 1) / warmup
    if schedule == "none" or total <= warmup:
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _unpack_batch(batch, device, use_positions: bool):
    """Move one GameDataset batch to ``device``.

    Returns (frames, move_positions, player_target, rank_target); the
    positions are None unless the model uses real move positions, in which
    case the dataset yields them as the second field.
    """
    if use_positions:
        frames, move_positions, player_target, rank_target = batch
        move_positions = move_positions.to(device, non_blocking=True)
    else:
        frames, player_target, rank_target = batch
        move_positions = None
    return (
        frames.to(device, non_blocking=True),
        move_positions,
        player_target.to(device, non_blocking=True),
        rank_target.to(device, non_blocking=True),
    )


@torch.no_grad()
def validate(model, loader, device, *, rank_weight: float, amp: bool) -> tuple[float, float]:
    """Mean loss and top-1 accuracy over the held-out games."""
    identity_loss = nn.CrossEntropyLoss(reduction="sum")
    rank_loss = nn.CrossEntropyLoss(reduction="sum")
    was_training = model.training
    model.eval()
    total_loss = 0.0
    correct = 0
    seen = 0
    for batch in loader:
        frames, move_positions, player_target, rank_target = _unpack_batch(
            batch, device, model.encoder.use_real_move_positions
        )
        context = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if amp else nullcontext()
        with context:
            embedding = model.encode(frames, move_positions)
            # Margin logits keep the number comparable with the training loss;
            # accuracy comes from the plain cosines, which is what inference sees.
            margin_logits = model.identity_head(embedding, player_target)
            plain_logits = model.identity_head(embedding, None)
            rank_logits = model.rank_head(embedding)
            loss = identity_loss(margin_logits.float(), player_target) + rank_weight * rank_loss(
                rank_logits.float(), rank_target
            )
        total_loss += float(loss)
        correct += int((plain_logits.argmax(dim=1) == player_target).sum())
        seen += len(player_target)
    model.train(was_training)
    if not seen:
        return float("nan"), float("nan")
    return total_loss / seen, correct / seen


def train_model(cfg) -> Path:
    log = get_logger()
    store = GameStore.open(cfg.get_path("data.store_dir"))
    splits = load_splits(cfg.get_path("split.path"))
    train_player_indices = splits.loc[splits["split"] == "train", "player_idx"].to_numpy(copy=True)
    train_player_indices.sort()
    player_classes = {int(player): i for i, player in enumerate(train_player_indices)}
    keep = store.meta["player_idx"].isin(train_player_indices).to_numpy()
    colors = cfg.dotted("train.colors", "both")
    if colors == "black":
        keep = keep & (store.meta["color"] == "B").to_numpy()
    elif colors != "both":
        raise ValueError(f"train.colors must be 'both' or 'black', got {colors!r}")
    # HD[2+] records carry no setup stones and their B/W labels are swapped, so
    # the "player's" plies are the opponent's (docs/analysis.md section 3); no
    # official test game is past HD[1].
    max_handicap = cfg.dotted("train.max_handicap", None)
    if max_handicap is not None:
        if "hd" not in store.meta.columns:
            raise ValueError("train.max_handicap needs the store's hd column; rebuild the store")
        even = (store.meta["hd"] <= max_handicap).to_numpy()
        log.info("train.max_handicap=%d drops %d games", max_handicap, int((keep & ~even).sum()))
        keep = keep & even
    rows = np.flatnonzero(keep)
    if not len(rows):
        raise ValueError("train split contains no games")

    seed = cfg.dotted("seed", 0)
    spec = FeatureSpec.from_config(cfg)
    # Imported here: moveseq.training imports this module's helpers.
    from ..moveseq.training import extra_games

    extra = extra_games(cfg, len(train_player_indices), seed)
    device = resolve_device(cfg.dotted("train.device", "auto"))
    batch_size = cfg.dotted("train.batch_size", 24)
    val_every = cfg.dotted("train.val_every_steps", 0)
    rows, val_rows = split_holdout(rows, cfg.dotted("train.val_games", 0) if val_every else 0, seed)

    dataset = GameDataset(store, rows, player_classes, spec=spec, seed=seed)
    class_ids = train_player_indices
    if extra is not None:
        if cfg.dotted("train.sampling", "game") != "game" or cfg.dotted("train.episode", None):
            raise ValueError("train.extra_players needs train.sampling=game and no train.episode")
        extra_player = extra.store.meta["player_idx"].to_numpy()
        extra_rows = extra.rows
        if colors == "black":
            extra_rows = extra_rows[(extra.store.meta["color"].to_numpy()[extra_rows] == "B")]
        if max_handicap is not None:
            extra_rows = extra_rows[extra.store.meta["hd"].to_numpy()[extra_rows] <= max_handicap]
        before = len(extra_rows)
        extra_rows = legal_rows(extra.store, extra_rows)
        offset = len(train_player_indices)
        chosen = np.unique(extra_player[extra.rows])
        extra_classes = {int(p): offset + i for i, p in enumerate(chosen)}
        log.info(
            "extra players: %d players, %d games of %s (%d dropped as illegal replays)",
            len(chosen),
            len(extra_rows),
            extra.store.root,
            before - len(extra_rows),
        )
        dataset = ConcatGameDataset(
            [dataset, GameDataset(extra.store, extra_rows, extra_classes, spec=spec, seed=seed)]
        )
        # Saved as player_indices: the length is the class count inference
        # rebuilds the head with; external players are -1 - their store index.
        class_ids = np.concatenate([train_player_indices, -1 - chosen])
        rows = np.arange(len(dataset))
    # The sampler gets its own generator, re-seeded per epoch in the loop below.
    # Left to the global torch RNG it would draw the same permutation in every
    # run, because cli.py re-seeds that RNG at each process start and nothing
    # between there and here consumes a different amount -- so a run resumed
    # with train.resume would replay the first run's game order exactly, while
    # set_epoch quietly varied only the ply sampling.
    shuffle_generator = torch.Generator()
    sampling = cfg.dotted("train.sampling", "game")
    weights = (
        sampling_weights(store.meta["player_idx"].to_numpy()[rows], sampling)
        if extra is None
        else None
    )
    sampler = None
    if weights is not None:
        # As many draws per epoch as there are games, so steps per epoch -- and
        # with them the LR schedule and checkpoint cadence -- stay unchanged.
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(rows),
            replacement=True,
            generator=shuffle_generator,
        )
    episode = cfg.dotted("train.episode", None) or None
    episode_sampler = None
    if episode:
        if weights is not None:
            raise ValueError("train.episode picks its own players; leave train.sampling at 'game'")
        players_per_batch = int(episode["players"])
        support = int(episode["support"])
        query_sizes = tuple(episode.get("query_sizes", [1, 2, 3]))
        games_per_batch = players_per_batch * (support + float(np.mean(query_sizes)))
        episode_sampler = EpisodeBatchSampler(
            store.meta["player_idx"].to_numpy()[rows],
            players_per_batch=players_per_batch,
            support=support,
            query_sizes=query_sizes,
            n_batches=int(episode.get("batches_per_epoch") or len(rows) // games_per_batch),
            seed=seed,
        )
        episode_weight = float(episode.get("weight", 1.0))
        colour_shrinkage = episode.get("colour_shrinkage", None)
        colour_shrinkage = None if colour_shrinkage is None else float(colour_shrinkage)
        align_weight = float(episode.get("align_weight", 0.0))
        # The "I hold black" plane is constant over the board, so any point of
        # the first ply tells the game's colour without changing the batch.
        is_black_channel = played_channel(spec.history_planes) - 1
        episode_scale = float(episode.get("scale", cfg.dotted("model.arcface_scale", 32.0)))
        arcface_weight = float(episode.get("arcface_weight", 1.0))
        log.info(
            "episodes: %d players x (%d gallery + %s question) games, %d of %d players eligible,"
            " %d batches per epoch, weight=%.2f arcface_weight=%.2f colour_shrinkage=%s"
            " align_weight=%.2f",
            players_per_batch,
            support,
            "/".join(str(q) for q in query_sizes),
            len(episode_sampler.eligible),
            len(train_player_indices),
            len(episode_sampler),
            episode_weight,
            arcface_weight,
            colour_shrinkage,
            align_weight,
        )
        loader = DataLoader(
            dataset,
            batch_sampler=episode_sampler,
            num_workers=cfg.dotted("train.num_workers", 0),
            pin_memory=device.type == "cuda",
            persistent_workers=False,
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            generator=shuffle_generator if sampler is None else None,
            num_workers=cfg.dotted("train.num_workers", 0),
            pin_memory=device.type == "cuda",
            drop_last=False,
            # Not persistent on purpose: set_epoch below relies on workers being
            # respawned each epoch to pick up the new sampling seed.
            persistent_workers=False,
        )

    val_loader = None
    if len(val_rows):
        # set_epoch is never called on this one, so its ply draws stay fixed and
        # successive validations are comparable. Workers would be respawned on
        # every call -- 15 s each on Windows -- for work the main process does
        # in well under a second.
        val_dataset = GameDataset(
            store, val_rows, player_classes, spec=spec, seed=seed, augment=False
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )

    model = build_model(cfg, len(class_ids)).to(device)
    if cfg.dotted("train.init_checkpoint", None):
        if cfg.dotted("train.resume", None):
            raise ValueError("train.init_checkpoint and train.resume are exclusive")
        _load_init(cfg.get_path("train.init_checkpoint"), model)
    model.set_channels_last(device.type == "cuda" and cfg.dotted("train.channels_last", True))
    epochs = cfg.dotted("train.epochs", 1)
    max_steps = cfg.dotted("train.max_steps", None)
    total_steps = len(loader) * epochs
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    warmup_steps = cfg.dotted("train.warmup_steps", 0)

    optimizer = torch.optim.AdamW(model.parameters(), **_optimizer_kwargs(cfg))
    start_step, start_epoch = 0, 0
    if cfg.dotted("train.resume", None):
        start_step, start_epoch = _load_resume(
            cfg.get_path("train.resume"), model, optimizer, cfg, len(loader)
        )

    # The LR curve belongs to the whole training plan, not to one invocation.
    # With train.resume stitching epochs together, a per-run cosine would decay
    # to the floor and jump back to full rate at every restart -- warm restarts,
    # not the single decay the config describes. schedule_epochs says how long
    # the plan is. Unset means "this run is the rest of it", which has to be
    # measured from the resumed step: schedule_steps=total_steps alone would
    # put a resumed run past the end of its own curve on its first step and
    # train the whole thing at min_lr_factor.
    #
    # schedule_restart opts out of all that for a fine-tune: the curve starts
    # over at this run's first step, warmup included, as if the resumed weights
    # were a fresh initialisation. Continuing ep18's curve would leave a
    # fine-tune at a few percent of the base rate, too little to move anything.
    schedule_offset = 0 if cfg.dotted("train.schedule_restart", False) else start_step
    schedule_epochs = cfg.dotted("train.schedule_epochs", None)
    schedule_steps = (
        len(loader) * schedule_epochs if schedule_epochs else schedule_offset + total_steps
    )
    log.info(
        "training started device=%s games=%d colors=%s sampling=%s holdout=%d players=%d"
        " batch_size=%d epochs=%d start_step=%d steps=%d schedule_offset=%d schedule_steps=%d"
        " warmup=%d",
        device,
        len(dataset),
        colors,
        sampling,
        len(val_rows),
        len(class_ids),
        batch_size,
        epochs,
        start_step,
        total_steps,
        schedule_offset,
        schedule_steps,
        warmup_steps,
    )
    counts = parameter_counts(model)
    log.info(
        "parameters total=%d cnn=%d projection=%d transformer=%d identity_head=%d rank_head=%d"
        " board_projection=%s global_pool=%s situation=%s",
        *counts.values(),
        model.encoder.board.projection_kind,
        model.encoder.board.global_pool.kind if model.encoder.board.global_pool else "-",
        spec.situation,
    )

    # Built after the resume so it can offset by start_step: LambdaLR counts
    # from 0 every run, but the curve is keyed on the global step, so a resumed
    # run picks the decay up where the previous one left off instead of warming
    # up again. Overshooting the plan floors at min_lr_factor rather than
    # turning back up.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda completed: lr_factor(
            schedule_offset + completed,
            warmup=warmup_steps,
            total=schedule_steps,
            schedule=cfg.dotted("train.lr_schedule", "cosine"),
            min_factor=cfg.dotted("train.min_lr_factor", 0.05),
        ),
    )
    identity_loss = nn.CrossEntropyLoss()
    rank_loss = masked_rank_loss
    rank_weight = cfg.dotted("train.rank_loss_weight", 0.1)
    grad_clip = cfg.dotted("train.grad_clip", 0.0)
    log_every = cfg.dotted("train.log_every", 20)
    checkpoint_every = cfg.dotted("train.checkpoint_every_steps", 0) or 0
    checkpoint_every_epochs = cfg.dotted("train.checkpoint_every_epochs", 0) or 0
    checkpoint_dir = (
        cfg.get_path("train.checkpoint_dir")
        if checkpoint_every or checkpoint_every_epochs
        else None
    )

    def save_periodic(kind: str) -> None:
        path = checkpoint_dir / f"step_{step:08d}.pt"
        if path.exists():  # both schedules can land on the same step
            return
        _save_checkpoint(
            model=model,
            cfg=cfg,
            train_player_indices=class_ids,
            step=step,
            epoch=next_epoch,
            optimizer=optimizer,
            output=path,
        )
        log.info("%s checkpoint written to %s", kind, path)

    # bf16 has fp32's exponent range, so gradients do not underflow and a
    # GradScaler has nothing to do: its scale would only climb until it
    # overflowed and cost an unscale_ sync every step on the way there.
    amp_enabled = device.type == "cuda" and cfg.dotted("train.amp", True)

    # train_curves.png / train_history.csv next to the final checkpoint, redrawn
    # every plot_every_epochs epochs and at the end. 0 turns it off.
    plot_every = cfg.dotted("train.plot_every_epochs", 1) or 0
    plot_dir = (
        cfg.get_path("train.plot_dir")
        if cfg.dotted("train.plot_dir", None)
        else cfg.get_path("train.checkpoint").parent
    )
    plot_title = cfg.dotted("run.name", None) or cfg.get_path("train.checkpoint").stem
    history = TrainingHistory.resume_from(plot_dir, start_step) if plot_every else None
    window_loss = window_episode = 0.0
    window_steps = 0

    model.train()
    step = start_step
    # Where a later resume should pick the epoch counter up; the sampling rng is
    # keyed on it, so reusing an epoch number would replay its exact ply draws.
    next_epoch = start_epoch
    validated_at = -1
    for epoch in range(start_epoch, start_epoch + epochs):
        dataset.set_epoch(epoch)
        # Keyed on the epoch, like the dataset's ply sampling: reproducible from
        # one run to the next, and a different order every epoch.
        shuffle_generator.manual_seed(seed + epoch)
        if episode_sampler is not None:
            episode_sampler.set_epoch(epoch)
        next_epoch = epoch + 1
        for batch in loader:
            frames, move_positions, player_target, rank_target = _unpack_batch(
                batch, device, model.encoder.use_real_move_positions
            )
            optimizer.zero_grad(set_to_none=True)
            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if amp_enabled
                else nullcontext()
            )
            with autocast_context:
                embedding, player_logits, rank_logits = model(frames, player_target, move_positions)
                identity_part = identity_loss(player_logits, player_target)
                rank_part = rank_loss(rank_logits, rank_target)
                if episode_sampler is None:
                    loss = identity_part + rank_weight * rank_part
                else:
                    is_black = frames[:, 0, is_black_channel, 0, 0] > 0.5
                    episode_part = episode_loss(
                        embedding,
                        players_per_batch,
                        support,
                        scale=episode_scale,
                        is_black=is_black,
                        colour_shrinkage=colour_shrinkage,
                    )
                    loss = (
                        arcface_weight * identity_part
                        + rank_weight * rank_part
                        + episode_weight * episode_part
                    )
                    if align_weight > 0:
                        loss = loss + align_weight * colour_alignment_loss(
                            embedding, players_per_batch, is_black
                        )
            loss.backward()
            if history is not None:
                # Detached sums stay on the device: no host sync until the log line.
                window_loss = window_loss + loss.detach()
                if episode_sampler is not None:
                    window_episode = window_episode + episode_part.detach()
                window_steps += 1
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            # Read before stepping the scheduler: afterwards get_last_lr is the
            # rate for the *next* step, not the one that produced this loss.
            current_lr = scheduler.get_last_lr()[0]
            scheduler.step()
            step += 1
            if step == start_step + 1 or step % log_every == 0:
                log.info(
                    "epoch=%d step=%d loss=%.5f lr=%.2e%s",
                    epoch + 1,
                    step,
                    loss.item(),
                    current_lr,
                    "" if episode_sampler is None else f" episode={episode_part.item():.5f}",
                )
                if history is not None and window_steps:
                    history.log_train(
                        step,
                        epoch + 1,
                        float(window_loss) / window_steps,
                        current_lr,
                        None if episode_sampler is None else float(window_episode) / window_steps,
                    )
                    window_loss = window_episode = 0.0
                    window_steps = 0
            if val_loader is not None and val_every and step % val_every == 0:
                val_loss, val_top1 = validate(
                    model, val_loader, device, rank_weight=rank_weight, amp=amp_enabled
                )
                log.info("validation step=%d loss=%.5f top1=%.4f", step, val_loss, val_top1)
                validated_at = step
                if history is not None:
                    history.log_validation(step, val_loss, val_top1)
            if checkpoint_every and step % checkpoint_every == 0:
                save_periodic("periodic")
            # Relative to this run: on a resume `step` starts in the thousands,
            # and max_steps is how many more to do, not where to stop.
            if max_steps is not None and step - start_step >= max_steps:
                break
        if max_steps is not None and step - start_step >= max_steps:
            break
        # Exactly on the boundary, so epoch_sweep scores the epoch's own weights
        # and a resume from it starts the next epoch cleanly.
        if checkpoint_every_epochs and next_epoch % checkpoint_every_epochs == 0:
            save_periodic(f"epoch {next_epoch}")
        if history is not None and next_epoch % plot_every == 0:
            history.save(plot_dir, plot_title)

    if val_loader is not None and step != validated_at:
        val_loss, val_top1 = validate(
            model, val_loader, device, rank_weight=rank_weight, amp=amp_enabled
        )
        log.info("validation step=%d loss=%.5f top1=%.4f (final)", step, val_loss, val_top1)
        if history is not None:
            history.log_validation(step, val_loss, val_top1)

    output = cfg.get_path("train.checkpoint")
    _save_checkpoint(
        output=output,
        model=model,
        cfg=cfg,
        train_player_indices=class_ids,
        step=step,
        epoch=next_epoch,
        optimizer=optimizer,
    )
    log.info("checkpoint written to %s after %d steps", output, step)
    if history is not None:
        curves = history.save(plot_dir, plot_title)
        if curves is not None:
            log.info("training curves written to %s", curves)
    return Path(output)
