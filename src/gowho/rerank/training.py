"""Train the reranker on training players only.

An *episode* is a handful of training players that the frozen encoder finds
alike: an anchor and players drawn from its nearest neighbours by prototype
cosine. Each player gets a 10-game gallery and a disjoint 1--5 game question,
mirroring the official layout. Every question is scored against every gallery
of its episode and the loss is cross-entropy towards its own player, so the
negatives are the hard ones a top-20 rerank has to separate.

The encoder stays frozen, so a step runs it forward only on the episode's
games and needs no stored tokens.

``rerank.stem`` (a dict of :class:`MoveSequenceModel` settings) replaces the
frozen encoder's tokens with those of a fresh, small move-sequence model that is
trained together with the reranker, so the reranker no longer sees the moves
through the identity encoder; the frozen encoder then only picks the episode
neighbours. The stem is saved in the reranker checkpoint (:func:`load_stem`).

``train.extra_store`` adds players of a second store (e.g. OGS) to the
episodes: ``train.extra_players`` (``all`` or a count drawn with
``train.extra_seed``), at most ``train.extra_max_games_per_player`` games each,
features cached at ``train.extra_feature_cache``. Episodes mix both stores.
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
from ..moveseq.model import MoveSequenceModel, pad_games
from ..splits import load_splits
from ..utils.device import resolve_device
from ..utils.logging import get_logger
from .model import MODEL_KEYS, RerankModel, pad_tokens
from .tokens import own_move_tokens


@dataclass
class Episode:
    players: np.ndarray
    gallery_rows: np.ndarray  # (players, gallery_size) store rows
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
    section.pop("stem", None)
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


def stem_payload(stem: MoveSequenceModel | None) -> dict:
    if stem is None:
        return {}
    return {"stem": {"model": stem.kwargs, "n_players": 1, "state": stem.state_dict()}}


def load_stem(path: str | Path, device: torch.device) -> MoveSequenceModel | None:
    """The token stem a reranker was trained with (``rerank.stem``), or None."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    if "stem" not in checkpoint:
        return None
    stem = MoveSequenceModel(checkpoint["stem"]["n_players"], **checkpoint["stem"]["model"])
    stem.load_state_dict(checkpoint["stem"]["state"])
    return stem.to(device).eval()


def extra_players(cfg, need: int, seed: int):
    """Players of ``train.extra_store`` with at least ``need`` usable games.

    Returns their ``player_idx`` values, their store rows (one sorted array
    each) and the store.
    """
    store = GameStore.open(cfg.get_path("train.extra_store"))
    by_player = select_rows(
        store.meta,
        max_handicap=cfg.dotted("train.max_handicap", None),
        max_games=cfg.dotted("train.extra_max_games_per_player", None),
        seed=seed,
    )
    available = np.array(sorted(p for p, r in by_player.items() if len(r) >= need))
    wanted = cfg.dotted("train.extra_players", "all")
    if wanted == "all":
        chosen = available
    elif isinstance(wanted, int) and 0 < wanted <= len(available):
        extra_seed = cfg.dotted("train.extra_seed", None)
        rng = np.random.default_rng(seed if extra_seed is None else extra_seed)
        chosen = np.sort(rng.choice(available, wanted, replace=False))
    else:
        raise ValueError(
            f"train.extra_players must be 'all' or 1..{len(available)}, got {wanted!r}"
        )
    return chosen, [by_player[int(p)] for p in chosen], store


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
    stem = None
    if cfg.dotted("rerank.stem", None):
        torch.manual_seed(seed)
        settings = dict(cfg.dotted("rerank.stem"))
        settings.update(exact_features=version, max_moves=max_moves)
        stem = MoveSequenceModel(1, **settings).to(device)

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

    def source(store, rows, cache_key):
        features = None
        if version:
            started = time.time()
            cache = None
            if cfg.dotted(cache_key, None) is not None:
                path = cfg.get_path(cache_key)
                cache = path.with_name(f"{path.stem}_v{version}.npy")
            features = store_features(store, rows, version, max_moves, cache)
            log.info("exact move features v%d ready in %.0fs", version, time.time() - started)
        return (
            np.asarray(store._moves),
            store.offsets,
            (store.meta["color"] == "B").to_numpy(),
            (store.meta["hd"] == 1).to_numpy(),
            rows,
            features,
        )

    sources = [source(store, rows, "train.feature_cache")]
    n_main = len(meta)
    if cfg.dotted("train.extra_store", None):
        # Rows of the extra store are numbered after the main store's.
        chosen, extra_rows, extra_store = extra_players(cfg, need, seed)
        players = list(players) + [-1 - int(p) for p in chosen]
        player_rows = player_rows + [n_main + r for r in extra_rows]
        sources.append(
            source(extra_store, np.sort(np.concatenate(extra_rows)), "train.extra_feature_cache")
        )
        log.info(
            "reranker: plus %d players of %s (%d games)",
            len(chosen),
            extra_store.root,
            sum(len(r) for r in extra_rows),
        )

    def batch(game_rows: np.ndarray):
        if len(sources) == 1:
            all_moves, offsets, is_black, is_handicap, rows_, features = sources[0]
            moves = pad_games(
                [all_moves[offsets[i] : offsets[i + 1]] for i in game_rows], max_moves
            )
            f = None
            if features is not None:
                f = np.asarray(features[np.searchsorted(rows_, game_rows)])
            return moves, is_black[game_rows], is_handicap[game_rows], f
        games, black, hd, f = [], [], [], []
        for g in game_rows:
            k = int(g >= n_main)
            i = int(g - n_main) if k else int(g)
            all_moves, offsets, is_black, is_handicap, rows_, features = sources[k]
            games.append(all_moves[offsets[i] : offsets[i + 1]])
            black.append(is_black[i])
            hd.append(is_handicap[i])
            if features is not None:
                f.append(np.asarray(features[np.searchsorted(rows_, i)]))
        return (
            pad_games(games, max_moves),
            np.array(black),
            np.array(hd),
            np.stack(f) if f else None,
        )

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
    model = build_reranker(cfg, (stem or encoder).embedding_dim).to(device)
    log.info("reranker: %d parameters", sum(p.numel() for p in model.parameters()))
    params = list(model.parameters())
    if stem is not None:
        params += [p for n, p in stem.named_parameters() if not n.startswith("identity_head")]
        log.info("token stem (trained): %d parameters", sum(p.numel() for p in stem.parameters()))

    steps = cfg.dotted("train.steps", 20000)
    max_minutes = cfg.dotted("train.max_minutes", None)
    q_limit = cfg.dotted("train.query_tokens", 256)
    g_limit = cfg.dotted("train.gallery_tokens", 1024)
    optimizer = torch.optim.AdamW(
        params,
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

    started = time.time()
    running_loss = running_acc = 0.0
    step = 0
    for step in range(1, steps + 1):
        episode = sampler.sample()
        n_gallery = episode.gallery_rows.size
        game_rows = np.concatenate([episode.gallery_rows.ravel(), *episode.query_rows])
        tokens = own_move_tokens(
            stem or encoder,
            *batch(game_rows),
            batch_size=embed_batch,
            amp=amp,
            grad=stem is not None,
        )
        per = sampler.gallery_size
        g_sets = [torch.cat(tokens[i * per : (i + 1) * per]) for i in range(len(episode.players))]
        q_sets, at = [], n_gallery
        for q in episode.query_rows:
            q_sets.append(torch.cat(tokens[at : at + len(q)]))
            at += len(q)
        q, q_mask = pad_tokens(q_sets, q_limit, generator)
        g, g_mask = pad_tokens(g_sets, g_limit, generator)
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model.grid(q.float(), q_mask, g.float(), g_mask)
        target = torch.arange(len(logits), device=device)
        loss = criterion(logits, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(params, grad_clip)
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
        if checkpoint_every and step % checkpoint_every == 0 and step != steps:
            save_reranker(
                checkpoint_dir / f"step_{step:06d}.pt", model, {"step": step, **stem_payload(stem)}
            )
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
            **stem_payload(stem),
        },
    )
    log.info("checkpoint written to %s", out)
    return out
