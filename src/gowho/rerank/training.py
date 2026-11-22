"""Train the reranker on training players only.

An *episode* is a handful of training players that the frozen encoder finds
alike: an anchor and players drawn from its nearest neighbours by prototype
cosine. Each player gets a 10-game gallery and a disjoint 1--5 game question,
mirroring the official layout. Every question is scored against every gallery
of its episode and the loss is cross-entropy towards its own player, so the
negatives are the hard ones a top-20 rerank has to separate.

The encoder stays frozen, so a step runs it forward only on the episode's
games and needs no stored tokens.

``train.init_checkpoint`` starts from an existing reranker and ``train.enroll``
fine-tunes it on one candidate pool (a ``candidates.csv``): a step is a pool
episode with probability ``train.enroll_fraction`` and a training-player
episode otherwise. A pool episode takes its anchor from the pool, the others
from the anchor's nearest pool neighbours, and splits each player's gallery
games into 1--2 question games (``train.enroll_query_sizes``) and the rest as
gallery. ``train.enroll_holdout`` of the pool's players never enter training;
episodes among them give the held-out loss logged every
``train.enroll_eval_every`` steps, to spot overfitting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data import GameStore
from ..models.training import lr_factor
from ..moveseq.features import store_features
from ..moveseq.inference import embed_games, load_checkpoint
from ..moveseq.model import pad_games
from ..moveseq.training import enrolment
from ..splits import load_splits
from ..utils.device import resolve_device
from ..utils.logging import get_logger
from .model import MODEL_KEYS, RerankModel, pad_tokens
from .tokens import own_move_tokens


@dataclass
class Episode:
    players: np.ndarray
    gallery_rows: np.ndarray | list[np.ndarray]  # (players, gallery_size) rows, or one array each
    query_rows: list[np.ndarray]


class EpisodeSampler:
    """Draw episodes of mutually similar players with disjoint gallery/question games."""

    def __init__(
        self,
        player_rows: list[np.ndarray],
        neighbours: np.ndarray,
        *,
        players_per_episode: int = 16,
        gallery_size: int = 10,
        query_sizes: tuple[int, ...] = (1, 2, 3, 5),
        seed: int = 0,
    ) -> None:
        need = gallery_size + max(query_sizes)
        short = [i for i, rows in enumerate(player_rows) if len(rows) < need]
        if short:
            raise ValueError(f"{len(short)} players have fewer than {need} games")
        if neighbours.shape[1] < players_per_episode - 1:
            raise ValueError("fewer neighbours than players_per_episode - 1")
        self.player_rows = player_rows
        self.neighbours = neighbours
        self.players_per_episode = players_per_episode
        self.gallery_size = gallery_size
        self.query_sizes = np.asarray(query_sizes)
        self.rng = np.random.default_rng(seed)

    def sample(self) -> Episode:
        rng = self.rng
        anchor = int(rng.integers(len(self.player_rows)))
        others = rng.choice(self.neighbours[anchor], self.players_per_episode - 1, replace=False)
        players = np.concatenate([[anchor], others]).astype(np.int64)
        gallery, queries = [], []
        for p in players:
            n_query = int(rng.choice(self.query_sizes))
            rows = rng.choice(self.player_rows[p], self.gallery_size + n_query, replace=False)
            gallery.append(rows[: self.gallery_size])
            queries.append(rows[self.gallery_size :])
        return Episode(players, np.stack(gallery), queries)


class PoolSampler:
    """Episodes among one pool's players, each player's games split into question and gallery."""

    def __init__(
        self,
        player_games: list[np.ndarray],
        neighbours: np.ndarray,
        *,
        players_per_episode: int = 16,
        query_sizes: tuple[int, ...] = (1, 2),
        seed: int = 0,
    ) -> None:
        need = max(query_sizes) + 1
        short = [i for i, games in enumerate(player_games) if len(games) < need]
        if short:
            raise ValueError(f"{len(short)} pool players have fewer than {need} games")
        if neighbours.shape[1] < players_per_episode - 1:
            raise ValueError("fewer pool neighbours than players_per_episode - 1")
        self.player_games = player_games
        self.neighbours = neighbours
        self.players_per_episode = players_per_episode
        self.query_sizes = np.asarray(query_sizes)
        self.rng = np.random.default_rng(seed)

    def sample(self) -> Episode:
        rng = self.rng
        anchor = int(rng.integers(len(self.player_games)))
        others = rng.choice(self.neighbours[anchor], self.players_per_episode - 1, replace=False)
        players = np.concatenate([[anchor], others]).astype(np.int64)
        gallery, queries = [], []
        for p in players:
            n_query = int(rng.choice(self.query_sizes))
            games = rng.permutation(self.player_games[p])
            queries.append(games[:n_query])
            gallery.append(games[n_query:])
        return Episode(players, gallery, queries)


def pool_samplers(
    owner: np.ndarray,
    prototypes: np.ndarray,
    *,
    holdout: float,
    neighbours: int,
    players_per_episode: int,
    query_sizes: tuple[int, ...],
    device: torch.device,
    seed: int = 0,
) -> tuple[PoolSampler, PoolSampler | None, np.ndarray]:
    """Training and held-out samplers over a pool, and the held-out player indices.

    ``owner`` maps each pool game to its player; ``prototypes`` is one row per
    player. Each part only draws neighbours from its own players.
    """
    n = len(prototypes)
    order = np.random.default_rng(seed).permutation(n)
    n_hold = int(round(holdout * n))
    held, kept = np.sort(order[:n_hold]), np.sort(order[n_hold:])
    games = [np.flatnonzero(owner == p) for p in range(n)]

    def sampler(players: np.ndarray, part_seed: int) -> PoolSampler:
        k = min(neighbours, len(players) - 1)
        near = nearest_players(prototypes[players], k, device)
        return PoolSampler(
            [games[p] for p in players],
            near,
            players_per_episode=players_per_episode,
            query_sizes=query_sizes,
            seed=part_seed,
        )

    held_sampler = sampler(held, seed + 2) if n_hold else None
    return sampler(kept, seed + 1), held_sampler, held


def select_rows(
    meta, max_handicap: int | None = None, max_games: int | None = None, seed: int = 0
) -> dict[int, np.ndarray]:
    """``player_idx`` -> store rows usable for training, sorted.

    ``max_handicap`` keeps games whose ``hd`` is at most that value (``-1``, no
    tag, counts as even); ``max_games`` keeps a random subset per player so a
    large external store fits in memory.
    """
    keep = np.ones(len(meta), bool)
    if max_handicap is not None:
        keep &= meta["hd"].to_numpy() <= max_handicap
    kept = np.flatnonzero(keep)
    rng = np.random.default_rng(seed)
    out = {}
    for player, rows in meta.loc[keep].groupby("player_idx", sort=True).indices.items():
        rows = kept[rows]
        if max_games is not None and len(rows) > max_games:
            rows = np.sort(rng.choice(rows, max_games, replace=False))
        out[int(player)] = rows.astype(np.int64)
    return out


def nearest_players(prototypes: np.ndarray, k: int, device: torch.device) -> np.ndarray:
    """``(n, k)`` indices of each prototype's ``k`` most cosine-similar others."""
    x = torch.as_tensor(prototypes, dtype=torch.float32, device=device)
    x = nn.functional.normalize(x, dim=1)
    out = []
    for start in range(0, len(x), 1024):
        sim = x[start : start + 1024] @ x.T
        sim[torch.arange(len(sim)), torch.arange(start, start + len(sim))] = -2.0
        out.append(sim.topk(k, dim=1).indices.cpu().numpy())
    return np.concatenate(out)


def build_reranker(cfg, in_dim: int) -> RerankModel:
    section = dict(cfg.dotted("rerank", {}))
    section.pop("encoder", None)
    unknown = set(section) - set(MODEL_KEYS)
    if unknown:
        raise ValueError(f"unknown rerank settings: {sorted(unknown)}")
    section.pop("in_dim", None)
    return RerankModel(in_dim, **section)


def save_reranker(path: Path, model: RerankModel, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"kind": "rerank", "state": model.state_dict(), "model": model.kwargs}
    payload.update(extra or {})
    torch.save(payload, path)


def load_reranker(path: str | Path, device: torch.device) -> RerankModel:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    kwargs = dict(checkpoint["model"])
    model = RerankModel(kwargs.pop("in_dim"), **kwargs)
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval()


def train_reranker(cfg) -> Path:
    log = get_logger()
    device = resolve_device(cfg.dotted("train.device", "auto"))
    seed = cfg.dotted("seed", 0)
    encoder = load_checkpoint(cfg.get_path("rerank.encoder"), device)
    for p in encoder.parameters():
        p.requires_grad_(False)
    max_moves, version = encoder.max_moves, encoder.exact_features

    store_key = "train.store_dir" if cfg.dotted("train.store_dir", None) else "data.store_dir"
    store = GameStore.open(cfg.get_path(store_key))
    meta = store.meta
    if cfg.dotted("train.players", None):
        train_players = np.sort(np.load(cfg.get_path("train.players")).astype(np.int64))
    else:
        splits = load_splits(cfg.get_path("split.path"))
        train_players = np.sort(splits.loc[splits["split"] == "train", "player_idx"].to_numpy())
    gallery_size = cfg.dotted("train.gallery_size", 10)
    query_sizes = tuple(cfg.dotted("train.query_sizes", [1, 2, 3, 5]))
    by_player = select_rows(
        meta,
        max_handicap=cfg.dotted("train.max_handicap", None),
        max_games=cfg.dotted("train.max_games_per_player", None),
        seed=seed,
    )
    need = gallery_size + max(query_sizes)
    players = [p for p in train_players if len(by_player.get(int(p), ())) >= need]
    player_rows = [by_player[int(p)] for p in players]
    rows = np.sort(np.concatenate(player_rows))
    log.info(
        "reranker: %d of %d training players have >= %d games (%d games)",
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

    embed_batch = cfg.dotted("train.embedding_batch_size", 256)
    amp = cfg.dotted("train.amp", True)

    # ---- hard negatives: neighbours by frozen-encoder prototype -------------
    started = time.time()
    rng = np.random.default_rng(seed)
    proto_games = cfg.dotted("train.proto_games", 20)
    proto_rows = [rng.choice(r, min(proto_games, len(r)), replace=False) for r in player_rows]
    flat = np.concatenate(proto_rows)
    emb = embed_games(encoder, *batch(flat), batch_size=embed_batch, amp=amp)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    owner = np.repeat(np.arange(len(players)), [len(r) for r in proto_rows])
    prototypes = np.zeros((len(players), emb.shape[1]), np.float32)
    np.add.at(prototypes, owner, emb)
    n_neighbours = min(cfg.dotted("train.neighbours", 50), len(players) - 1)
    neighbours = nearest_players(prototypes, n_neighbours, device)
    log.info("prototype neighbours (k=%d) ready in %.0fs", n_neighbours, time.time() - started)

    sampler = EpisodeSampler(
        player_rows,
        neighbours,
        players_per_episode=cfg.dotted("train.players_per_episode", 16),
        gallery_size=gallery_size,
        query_sizes=query_sizes,
        seed=seed,
    )
    if cfg.dotted("train.init_checkpoint", None) is not None:
        init = cfg.get_path("train.init_checkpoint")
        model = load_reranker(init, device)
        log.info("reranker starts from %s", init)
    else:
        model = build_reranker(cfg, encoder.embedding_dim).to(device)
    log.info("reranker: %d parameters", sum(p.numel() for p in model.parameters()))

    # ---- one candidate pool's gallery games (train.enroll) -------------------
    pool = enrolment(cfg, version, max_moves)
    pool_train = pool_held = None
    enroll_fraction = cfg.dotted("train.enroll_fraction", 0.5)
    pool_rng = np.random.default_rng(seed + 3)
    if pool is not None:
        if cfg.dotted("train.init_checkpoint", None) is None:
            raise ValueError("train.enroll needs train.init_checkpoint to start from")
        if not 0 < enroll_fraction <= 1:
            raise ValueError(f"train.enroll_fraction must be in (0, 1], got {enroll_fraction!r}")
        pool_games = pool.games
        pool_emb = pool_games.embed(encoder, batch_size=embed_batch, amp=amp)
        pool_emb /= np.linalg.norm(pool_emb, axis=1, keepdims=True).clip(1e-12)
        pool_proto = np.zeros((pool.n_players, pool_emb.shape[1]), np.float32)
        np.add.at(pool_proto, pool.owner, pool_emb)
        pool_train, pool_held, held = pool_samplers(
            pool.owner,
            pool_proto,
            holdout=cfg.dotted("train.enroll_holdout", 0.1),
            neighbours=cfg.dotted("train.neighbours", 50),
            players_per_episode=cfg.dotted("train.players_per_episode", 16),
            query_sizes=tuple(cfg.dotted("train.enroll_query_sizes", [1, 2])),
            device=device,
            seed=seed,
        )
        log.info(
            "enrolled pool %s: %d players (%d games), %d held out, pool episodes %.0f%%",
            cfg.get_path("train.enroll"),
            pool.n_players,
            len(pool.owner),
            len(held),
            100 * enroll_fraction,
        )

    def pool_batch(game_rows: np.ndarray):
        g = pool.games
        f = None if g.features is None else g.features[game_rows]
        return g.moves[game_rows], g.black[game_rows], g.handicap[game_rows], f

    steps = cfg.dotted("train.steps", 20000)
    max_minutes = cfg.dotted("train.max_minutes", None)
    q_limit = cfg.dotted("train.query_tokens", 256)
    g_limit = cfg.dotted("train.gallery_tokens", 1024)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.dotted("train.learning_rate", 3e-4),
        weight_decay=cfg.dotted("train.weight_decay", 0.01),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: lr_factor(
            step,
            warmup=cfg.dotted("train.warmup_steps", 500),
            total=steps,
            schedule=cfg.dotted("train.lr_schedule", "cosine"),
            min_factor=cfg.dotted("train.min_lr_factor", 0.02),
        ),
    )
    use_amp = amp and device.type == "cuda"
    grad_clip = cfg.dotted("train.grad_clip", 1.0)
    log_every = cfg.dotted("train.log_every", 100)
    checkpoint_every = cfg.dotted("train.checkpoint_every_steps", None)
    checkpoint_dir = cfg.get_path("train.checkpoint_dir", "runs/rerank/checkpoints")
    generator = torch.Generator()
    generator.manual_seed(seed)
    criterion = nn.CrossEntropyLoss()

    def episode_logits(episode: Episode, fetch, gen: torch.Generator) -> torch.Tensor:
        groups = [*episode.gallery_rows, *episode.query_rows]
        tokens = own_move_tokens(
            encoder, *fetch(np.concatenate(groups)), batch_size=embed_batch, amp=amp
        )
        sets, at = [], 0
        for rows in groups:
            sets.append(torch.cat(tokens[at : at + len(rows)]))
            at += len(rows)
        n = len(episode.players)
        q, q_mask = pad_tokens(sets[n:], q_limit, gen)
        g, g_mask = pad_tokens(sets[:n], g_limit, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return model.grid(q.float(), q_mask, g.float(), g_mask)

    held_episodes = []
    if pool_held is not None:
        n_eval = cfg.dotted("train.enroll_eval_episodes", 32)
        held_episodes = [pool_held.sample() for _ in range(n_eval)]
    eval_every = cfg.dotted("train.enroll_eval_every", 100)
    held_losses: list[tuple[int, float]] = []

    @torch.no_grad()
    def log_held(at_step: int) -> None:
        model.eval()
        gen = torch.Generator()
        gen.manual_seed(seed)
        losses = []
        for episode in held_episodes:
            logits = episode_logits(episode, pool_batch, gen).float()
            losses.append(criterion(logits, torch.arange(len(logits), device=device)).item())
        loss = float(np.mean(losses))
        held_losses.append((at_step, loss))
        first = held_losses[0][1]
        log.info(
            "step %d pool held-out loss %.4f (step 0 %.4f, x%.3f)",
            at_step,
            loss,
            first,
            loss / first,
        )

    if held_episodes:
        log_held(0)

    started = time.time()
    running_loss = running_acc = 0.0
    step = 0
    for step in range(1, steps + 1):
        if pool_train is not None and pool_rng.random() < enroll_fraction:
            episode, fetch = pool_train.sample(), pool_batch
        else:
            episode, fetch = sampler.sample(), batch
        model.train()
        logits = episode_logits(episode, fetch, generator)
        target = torch.arange(len(logits), device=device)
        loss = criterion(logits, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        acc = float((logits.argmax(1) == target).float().mean())
        first = step == 1
        running_loss = loss.item() if first else 0.98 * running_loss + 0.02 * loss.item()
        running_acc = acc if first else 0.98 * running_acc + 0.02 * acc
        elapsed = (time.time() - started) / 60
        if log_every and step % log_every == 0:
            log.info(
                "step %d/%d loss %.3f episode top1 %.3f lr %.2e %.1f min",
                step,
                steps,
                running_loss,
                running_acc,
                scheduler.get_last_lr()[0],
                elapsed,
            )
        if held_episodes and eval_every and (step % eval_every == 0 or step == steps):
            log_held(step)
        if checkpoint_every and step % checkpoint_every == 0 and step != steps:
            save_reranker(checkpoint_dir / f"step_{step:06d}.pt", model, {"step": step})
        if max_minutes is not None and elapsed >= max_minutes:
            log.info("stopping at step %d: train.max_minutes=%s reached", step, max_minutes)
            break

    out = cfg.get_path("train.checkpoint", "runs/rerank/final.pt")
    save_reranker(
        out,
        model,
        {
            "step": step,
            "encoder": str(cfg.get_path("rerank.encoder")),
            "config": dict(cfg),
            "pool_held_out_loss": held_losses,
        },
    )
    log.info("checkpoint written to %s", out)
    return out
