"""Train the style-conditioned move predictor on training players only.

A step draws groups of mutually similar players (an anchor and its frozen-
encoder prototype neighbours, as for the reranker). Every player of a group
gives one target game and a style vector ``z`` from a few of its *other*
games. The loss is

* move cross-entropy of the target game under its own ``z`` (weight
  ``1 - null_weight``) and under the learned null vector (``null_weight``),
  so one network also gives the unconditional baseline;
* ``contrast`` x cross-entropy of the game's total log-likelihood over the
  group's ``z`` vectors towards its own player, so ``z`` cannot be ignored.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data import GameStore
from ..models.training import lr_factor
from ..moveseq.features import store_features
from ..moveseq.inference import embed_games, load_checkpoint
from ..moveseq.model import PAD, pad_games
from ..rerank.training import nearest_players, select_rows
from ..splits import load_splits
from ..utils.device import resolve_device
from ..utils.logging import get_logger
from .model import MODEL_KEYS, StyleLikModel


class GroupSampler:
    """Groups of similar players, each with a target game and disjoint style games."""

    def __init__(
        self,
        player_rows: list[np.ndarray],
        neighbours: np.ndarray,
        *,
        group_size: int = 16,
        z_games: tuple[int, int] = (5, 10),
        seed: int = 0,
    ) -> None:
        need = z_games[1] + 1
        short = [i for i, rows in enumerate(player_rows) if len(rows) < need]
        if short:
            raise ValueError(f"{len(short)} players have fewer than {need} games")
        if neighbours.shape[1] < group_size - 1:
            raise ValueError("fewer neighbours than group_size - 1")
        self.player_rows = player_rows
        self.neighbours = neighbours
        self.group_size = group_size
        self.z_games = z_games
        self.rng = np.random.default_rng(seed)

    def sample(self) -> tuple[np.ndarray, list[np.ndarray]]:
        """``(target row per player, style rows per player)``; anchor first."""
        rng = self.rng
        anchor = int(rng.integers(len(self.player_rows)))
        others = rng.choice(self.neighbours[anchor], self.group_size - 1, replace=False)
        targets, styles = [], []
        for p in np.concatenate([[anchor], others]):
            n_z = int(rng.integers(self.z_games[0], self.z_games[1] + 1))
            rows = rng.choice(self.player_rows[p], n_z + 1, replace=False)
            targets.append(rows[0])
            styles.append(rows[1:])
        return np.asarray(targets, np.int64), styles


def style_vectors(emb: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """``(len(groups), dim)``: mean of the (normalised) embeddings at each group's indices."""
    return np.stack([emb[g].astype(np.float32).mean(0) for g in groups])


def build_model(cfg, z_dim: int, exact_features: int, max_moves: int) -> StyleLikModel:
    section = dict(cfg.dotted("stylelik", {}))
    section.pop("encoder", None)
    unknown = set(section) - set(MODEL_KEYS)
    if unknown:
        raise ValueError(f"unknown stylelik settings: {sorted(unknown)}")
    return StyleLikModel(z_dim, exact_features=exact_features, max_moves=max_moves, **section)


def save_model(path: Path, model: StyleLikModel, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"kind": "stylelik", "state": model.state_dict(), "model": model.kwargs}
    payload.update(extra or {})
    torch.save(payload, path)


def load_model(path: str | Path, device: torch.device) -> StyleLikModel:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    kwargs = dict(checkpoint["model"])
    model = StyleLikModel(kwargs.pop("z_dim"), **kwargs)
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval()


def step_loss(
    model: StyleLikModel,
    moves: torch.Tensor,
    black: torch.Tensor,
    handicap: torch.Tensor,
    features: torch.Tensor | None,
    z: torch.Tensor,
    *,
    group_size: int,
    null_weight: float,
    contrast: float,
) -> tuple[torch.Tensor, dict]:
    """Loss for ``len(moves)`` target games laid out as consecutive groups.

    ``z`` is ``(len(moves), z_dim)``: row ``i`` is the style vector of game
    ``i``'s player; game ``i`` is scored against the ``z`` rows of its group.
    """
    n_games, z_dim = z.shape
    n_groups = n_games // group_size
    h, target, game = model.positions(moves, black, handicap, features)
    group_z = z.view(n_groups, group_size, z_dim)
    null = model.null_z.to(z.dtype)[None, None].expand(n_groups, 1, z_dim)
    cand = torch.cat([group_z, null], dim=1)  # (groups, group_size + 1, z_dim)
    lp = model.log_probs(h, target, cand[game // group_size])  # (n, group_size + 1)
    own = game % group_size
    own_lp = lp.gather(1, own[:, None])[:, 0]
    move_loss = -((1 - null_weight) * own_lp + null_weight * lp[:, -1]).mean()
    totals = torch.zeros(n_games, group_size, device=lp.device, dtype=lp.dtype)
    totals = totals.index_add(0, game, lp[:, :group_size])
    target_player = torch.arange(n_games, device=lp.device) % group_size
    contrast_loss = nn.functional.cross_entropy(totals, target_player)
    loss = move_loss + contrast * contrast_loss
    with torch.no_grad():
        stats = {
            "move": float(move_loss),
            "contrast": float(contrast_loss),
            "pick": float((totals.argmax(1) == target_player).float().mean()),
            "gain": float((own_lp - lp[:, -1]).mean()),
        }
    return loss, stats


def train_stylelik(cfg) -> Path:
    log = get_logger()
    device = resolve_device(cfg.dotted("train.device", "auto"))
    seed = cfg.dotted("seed", 0)
    encoder = load_checkpoint(cfg.get_path("stylelik.encoder"), device)
    for p in encoder.parameters():
        p.requires_grad_(False)
    max_moves, version = encoder.max_moves, encoder.exact_features

    store = GameStore.open(cfg.get_path("data.store_dir"))
    meta = store.meta
    splits = load_splits(cfg.get_path("split.path"))
    train_players = np.sort(splits.loc[splits["split"] == "train", "player_idx"].to_numpy())
    group_size = cfg.dotted("train.group_size", 16)
    z_games = tuple(cfg.dotted("train.z_games", [5, 10]))
    by_player = select_rows(
        meta, max_games=cfg.dotted("train.max_games_per_player", None), seed=seed
    )
    need = z_games[1] + 1
    players = [p for p in train_players if len(by_player.get(int(p), ())) >= need]
    player_rows = [by_player[int(p)] for p in players]
    rows = np.sort(np.concatenate(player_rows))
    log.info(
        "stylelik: %d of %d training players have >= %d games (%d games)",
        len(players),
        len(train_players),
        need,
        len(rows),
    )

    all_moves, offsets = np.asarray(store._moves), store.offsets
    is_black = (meta["color"] == "B").to_numpy()
    is_handicap = (meta["hd"] == 1).to_numpy()
    features = None
    if version:
        started = time.time()
        cache = None
        if cfg.dotted("train.feature_cache", None) is not None:
            path = cfg.get_path("train.feature_cache")
            cache = path.with_name(f"{path.stem}_v{version}.npy")
        features = store_features(store, rows, version, max_moves, cache)
        log.info("exact move features v%d ready in %.0fs", version, time.time() - started)

    def batch(game_rows: np.ndarray):
        moves = pad_games([all_moves[offsets[i] : offsets[i + 1]] for i in game_rows], max_moves)
        f = None
        if features is not None:
            f = np.asarray(features[np.searchsorted(rows, game_rows)])
        return moves, is_black[game_rows], is_handicap[game_rows], f

    amp = cfg.dotted("train.amp", True)
    use_amp = amp and device.type == "cuda"

    # ---- frozen-encoder embedding of every training game (style vectors) ----
    started = time.time()
    emb_path = None
    if cfg.dotted("train.embedding_cache", None) is not None:
        emb_path = cfg.get_path("train.embedding_cache")
    if emb_path is not None and emb_path.exists():
        cached = np.load(emb_path)
        if not np.array_equal(cached["rows"], rows):
            raise ValueError(f"{emb_path} was built for other games; delete it")
        emb = cached["emb"]
    else:
        embed_batch = cfg.dotted("train.embedding_batch_size", 256)
        chunks = []
        for start in range(0, len(rows), 8192):
            e = embed_games(
                encoder, *batch(rows[start : start + 8192]), batch_size=embed_batch, amp=amp
            )
            e /= np.linalg.norm(e, axis=1, keepdims=True).clip(1e-12)
            chunks.append(e.astype(np.float16))
        emb = np.concatenate(chunks)
        if emb_path is not None:
            emb_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(emb_path, rows=rows, emb=emb)
    log.info("encoder embeddings of %d games ready in %.0fs", len(emb), time.time() - started)
    z_dim = emb.shape[1]
    del encoder
    torch.cuda.empty_cache()

    def style(groups: list[np.ndarray]) -> np.ndarray:
        return style_vectors(emb, [np.searchsorted(rows, g) for g in groups])

    neighbours = nearest_players(
        style(player_rows), min(cfg.dotted("train.neighbours", 50), len(players) - 1), device
    )
    sampler = GroupSampler(
        player_rows, neighbours, group_size=group_size, z_games=z_games, seed=seed
    )
    model = build_model(cfg, z_dim, version, max_moves).to(device)
    log.info("stylelik: %d parameters", sum(p.numel() for p in model.parameters()))

    steps = cfg.dotted("train.steps", 40000)
    max_minutes = cfg.dotted("train.max_minutes", None)
    groups_per_step = cfg.dotted("train.groups_per_step", 2)
    z_noise = cfg.dotted("train.z_noise", 0.02)
    null_weight = cfg.dotted("train.null_weight", 0.1)
    contrast = cfg.dotted("train.contrast", 0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.dotted("train.learning_rate", 3e-4),
        weight_decay=cfg.dotted("train.weight_decay", 0.01),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: lr_factor(
            step,
            warmup=cfg.dotted("train.warmup_steps", 1000),
            total=steps,
            schedule=cfg.dotted("train.lr_schedule", "cosine"),
            min_factor=cfg.dotted("train.min_lr_factor", 0.02),
        ),
    )
    grad_clip = cfg.dotted("train.grad_clip", 1.0)
    log_every = cfg.dotted("train.log_every", 100)
    checkpoint_every = cfg.dotted("train.checkpoint_every_steps", None)
    checkpoint_dir = cfg.get_path("train.checkpoint_dir", "runs/stylelik/checkpoints")
    rng = np.random.default_rng(seed + 1)

    started = time.time()
    running: dict[str, float] = {}
    step = 0
    model.train()
    for step in range(1, steps + 1):
        targets, styles = [], []
        for _ in range(groups_per_step):
            t, s = sampler.sample()
            targets.append(t)
            styles.extend(s)
        z = style(styles)
        z += rng.normal(0.0, z_noise, z.shape).astype(np.float32)
        moves, black, handicap, f = batch(np.concatenate(targets))
        m = torch.as_tensor(moves).long().to(device)
        length = max(int((m != PAD).sum(1).max()), 2)
        m = m[:, :length]
        ft = None if f is None else torch.as_tensor(f[:, :length]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss, stats = step_loss(
                model,
                m,
                torch.as_tensor(black).to(device),
                torch.as_tensor(handicap).to(device),
                ft,
                torch.as_tensor(z).to(device),
                group_size=group_size,
                null_weight=null_weight,
                contrast=contrast,
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        for key, value in stats.items():
            running[key] = value if step == 1 else 0.98 * running[key] + 0.02 * value
        elapsed = (time.time() - started) / 60
        if log_every and step % log_every == 0:
            log.info(
                "step %d/%d move %.3f contrast %.3f pick %.3f gain %.4f lr %.2e %.1f min",
                step,
                steps,
                running["move"],
                running["contrast"],
                running["pick"],
                running["gain"],
                scheduler.get_last_lr()[0],
                elapsed,
            )
        if checkpoint_every and step % checkpoint_every == 0 and step != steps:
            save_model(checkpoint_dir / f"step_{step:06d}.pt", model, {"step": step})
        if max_minutes is not None and elapsed >= max_minutes:
            log.info("stopping at step %d: train.max_minutes=%s reached", step, max_minutes)
            break

    out = cfg.get_path("train.checkpoint", "runs/stylelik/final.pt")
    save_model(
        out,
        model,
        {"step": step, "encoder": str(cfg.get_path("stylelik.encoder")), "config": dict(cfg)},
    )
    log.info("checkpoint written to %s", out)
    return out
