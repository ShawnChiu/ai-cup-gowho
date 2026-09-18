"""Training loop for the W3 model."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..data import GameStore
from ..splits import load_splits
from ..utils.logging import get_logger
from .dataset import GameDataset
from .model import GoWhoModel


def _model_kwargs(cfg) -> dict:
    return {
        "embedding_dim": cfg.dotted("model.embedding_dim", 256),
        "cnn_channels": cfg.dotted("model.cnn_channels", 128),
        "cnn_blocks": cfg.dotted("model.cnn_blocks", 8),
        "transformer_layers": cfg.dotted("model.transformer_layers", 4),
        "transformer_heads": cfg.dotted("model.transformer_heads", 8),
        "transformer_ffn": cfg.dotted("model.transformer_ffn", 1024),
        "max_plies": cfg.dotted("features.k_plies", 32),
        "dropout": cfg.dotted("model.dropout", 0.1),
        "arcface_scale": cfg.dotted("model.arcface_scale", 32.0),
        "arcface_margin": cfg.dotted("model.arcface_margin", 0.2),
    }


def build_model(cfg, n_players: int) -> GoWhoModel:
    return GoWhoModel(n_players=n_players, **_model_kwargs(cfg))


def _save_checkpoint(
    output: Path,
    model: GoWhoModel,
    cfg,
    train_player_indices: np.ndarray,
    step: int,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_kwargs": _model_kwargs(cfg),
            "player_indices": train_player_indices,
            "step": step,
        },
        output,
    )


def train_model(cfg) -> Path:
    log = get_logger()
    store = GameStore.open(cfg.get_path("data.store_dir"))
    splits = load_splits(cfg.get_path("split.path"))
    train_player_indices = splits.loc[splits["split"] == "train", "player_idx"].to_numpy(copy=True)
    train_player_indices.sort()
    player_classes = {int(player): i for i, player in enumerate(train_player_indices)}
    rows = np.flatnonzero(store.meta["player_idx"].isin(train_player_indices).to_numpy())
    if not len(rows):
        raise ValueError("train split contains no games")

    dataset = GameDataset(
        store,
        rows,
        player_classes,
        k_plies=cfg.dotted("features.k_plies", 32),
        opening_moves=cfg.dotted("features.opening_moves", 60),
        opening_fraction=cfg.dotted("features.opening_fraction", 0.5),
        orientation=cfg.dotted("features.orientation", "none"),
        seed=cfg.dotted("seed", 0),
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.dotted("train.batch_size", 24),
        shuffle=True,
        num_workers=cfg.dotted("train.num_workers", 0),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    requested_device = cfg.dotted("train.device", "auto")
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
    model = build_model(cfg, len(train_player_indices)).to(device)
    if device.type == "cuda" and cfg.dotted("train.channels_last", True):
        model = model.to(memory_format=torch.channels_last)
    epochs = cfg.dotted("train.epochs", 1)
    log.info(
        "training started device=%s games=%d players=%d batch_size=%d epochs=%d",
        device,
        len(dataset),
        len(train_player_indices),
        cfg.dotted("train.batch_size", 24),
        epochs,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.dotted("train.learning_rate", 3e-4),
        weight_decay=cfg.dotted("train.weight_decay", 1e-4),
    )
    identity_loss = nn.CrossEntropyLoss()
    rank_loss = nn.CrossEntropyLoss()
    rank_weight = cfg.dotted("train.rank_loss_weight", 0.1)
    max_steps = cfg.dotted("train.max_steps", None)
    log_every = cfg.dotted("train.log_every", 20)
    checkpoint_every = cfg.dotted("train.checkpoint_every_steps", 0)
    checkpoint_dir = cfg.get_path("train.checkpoint_dir")
    scaler_enabled = device.type == "cuda" and cfg.dotted("train.amp", True)
    scaler = torch.amp.GradScaler("cuda") if scaler_enabled else None
    model.train()
    step = 0
    for epoch in range(epochs):
        dataset.set_epoch(epoch)
        for frames, player_target, rank_target in loader:
            frames = frames.to(device, non_blocking=True)
            player_target = player_target.to(device, non_blocking=True)
            rank_target = rank_target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if scaler_enabled
                else nullcontext()
            )
            with autocast_context:
                _, player_logits, rank_logits = model(frames, player_target)
                loss = identity_loss(player_logits, player_target) + rank_weight * rank_loss(
                    rank_logits, rank_target
                )
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            step += 1
            if step == 1 or step % log_every == 0:
                log.info("epoch=%d step=%d loss=%.5f", epoch + 1, step, loss.item())
            if checkpoint_every and step % checkpoint_every == 0:
                checkpoint_path = checkpoint_dir / f"step_{step:08d}.pt"
                _save_checkpoint(
                    model=model,
                    cfg=cfg,
                    train_player_indices=train_player_indices,
                    step=step,
                    output=checkpoint_path,
                )
                log.info("periodic checkpoint written to %s", checkpoint_path)
            if max_steps is not None and step >= max_steps:
                break
        if max_steps is not None and step >= max_steps:
            break

    output = cfg.get_path("train.checkpoint")
    _save_checkpoint(
        output=output,
        model=model,
        cfg=cfg,
        train_player_indices=train_player_indices,
        step=step,
    )
    log.info("checkpoint written to %s after %d steps", output, step)
    return Path(output)
