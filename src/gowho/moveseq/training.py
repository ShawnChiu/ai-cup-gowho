"""Train the move-sequence model.

The whole training set lives on the GPU as one int16 ``(games, max_moves)``
matrix (about 0.6 GB for the 870k training games), and every token feature is
derived there, so there is no DataLoader and no worker memory to budget for.
Only the exact per-move features stay in host memory (2.2 GB for version 1,
4.5 GB for version 2) and are gathered per batch.

After every epoch the model is scored two ways, mirroring the CNN's logs:

* ``holdout`` -- Top-1 over held-out games of *training* players (memorisation
  check; the ArcFace head has no class for anyone else);
* the mock evaluation set of ``eval.out_dir`` -- unseen players, which is what
  the competition asks for.

With ``train.ema_decay`` set, an exponential moving average of the weights is
kept next to the trained ones; it is what the per-epoch scores measure and what
the checkpoints hold.

``train.extra_players`` adds that many players of ``train.extra_store`` (an
external store from ``build-external``) as further ArcFace classes. Their games
join the training set only: the holdout and the mock set are unchanged, so the
scores stay comparable with a run without them. With
``train.extra_games_per_epoch`` only that many of their games, drawn afresh
every epoch, are trained on, so a large store costs the same steps and host
memory as a small one; their features are then read per epoch from the cache
(``train.feature_cache`` should be set).

``train.enroll`` fine-tunes ``train.init_checkpoint`` on one candidate pool (a
CSV with ``player_id``, ``sgf_content`` and ``color``, like a mock set's
``candidates.csv``): every candidate becomes one more ArcFace class, its weight
row initialised from the starting encoder's mean gallery embedding. The run is
then ``train.steps`` steps long, and ``train.enroll_batch`` games of every batch
come from the gallery (candidates drawn uniformly), the rest from the usual
training games. A model tuned on one pool must only answer that pool.

``train.init_skip_head`` loads ``train.init_checkpoint`` without its ArcFace
head, which then starts fresh: the way to start from a checkpoint trained on
other players, e.g. a ``train.objective=nextmove`` one, whose head was never
trained anyway.

With ``train.objective=nextmove`` every checkpoint also stores the next-move
head under ``next_head``. ``train.init_next_head`` starts that head from such a
checkpoint, and ``train.freeze_encoder`` trains the head alone on a fixed
encoder (kept in eval mode, so dropout is off): the way to give an existing
pretrained encoder a head without changing what it computes.

``train.objective=playerpolicy`` is the personal move model of
:mod:`gowho.moveseq.playerpolicy`: like ``nextmove`` (same head, checkpoints and
stopping), but only the identified player's moves are predicted, and that
player's row of a vector table (``train.vector_learning_rate``, no weight decay)
is added to every token; with probability ``train.null_rate`` the game uses the
shared ``z_null`` row instead. Checkpoints add ``player_vectors`` (the table,
``z_null`` last) and ``personal`` (held-out top-1 / mean log p of the own moves
under the player's vector and under ``z_null``).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from ..data import GameStore
from ..localeval import LocalEvalSet
from ..models.training import lr_factor, split_holdout
from ..splits import load_splits
from ..utils.device import resolve_device
from ..utils.logging import get_logger
from .evaluation import EvalGames, GameBatch
from .features import store_features
from .inference import embed_games, save_checkpoint
from .model import PAD, MoveSequenceModel, pad_games
from .playerpolicy import PlayerVectors, own_move_logits, own_move_stats

MODEL_KEYS = (
    "dim",
    "layers",
    "heads",
    "ffn",
    "dropout",
    "approx_patch",
    "patch_radius",
    "exact_features",
    "token_dropout",
    "arcface_scale",
    "arcface_margin",
    "max_moves",
)


def build_model(cfg, n_players: int) -> MoveSequenceModel:
    section = cfg.dotted("moveseq", {})
    unknown = set(section) - set(MODEL_KEYS)
    if unknown:
        raise ValueError(f"unknown moveseq settings: {sorted(unknown)}")
    return MoveSequenceModel(
        n_players, **{key: section[key] for key in MODEL_KEYS if key in section}
    )


def backend_kwargs(cfg) -> dict:
    return {
        "shrinkage": cfg.dotted("eval.shrinkage", 10.0),
        "hubness_weight": cfg.dotted("eval.hubness_weight", 0.5),
        "hubness_k": cfg.dotted("eval.hubness_k", 30),
    }


def _feature_cache(cfg, version: int) -> Path | None:
    """``train.feature_cache`` with the feature version in its name, or None for no cache."""
    if cfg.dotted("train.feature_cache", None) is None:
        return None
    path = cfg.get_path("train.feature_cache")
    return path.with_name(f"{path.stem}_v{version}.npy")


@dataclass
class ExtraGames:
    """Games of external players, trained as classes after the competition's."""

    store: GameStore
    rows: np.ndarray
    targets: np.ndarray
    n_players: int


def extra_games(cfg, first_class: int, seed: int) -> ExtraGames | None:
    """``train.extra_players`` players of ``train.extra_store``, or None when it is 0.

    The players are drawn at random with ``train.extra_seed`` (``seed`` when
    unset); ``all`` takes every player of the store.
    """
    wanted = cfg.dotted("train.extra_players", 0)
    if not wanted:
        return None
    store = GameStore.open(cfg.get_path("train.extra_store"))
    player = store.meta["player_idx"].to_numpy()
    available = np.unique(player)
    if wanted == "all":
        chosen = available
    elif isinstance(wanted, int) and 0 < wanted <= len(available):
        extra_seed = cfg.dotted("train.extra_seed", None)
        rng = np.random.default_rng(seed if extra_seed is None else extra_seed)
        chosen = np.sort(rng.choice(available, wanted, replace=False))
    else:
        raise ValueError(
            f"train.extra_players must be 'all' or 1..{len(available)} "
            f"({store.root} holds {len(available)} players), got {wanted!r}"
        )
    classes = np.full(int(player.max()) + 1, -1, dtype=np.int64)
    classes[chosen] = first_class + np.arange(len(chosen))
    rows = np.flatnonzero((classes[player] >= 0) & within_handicap(cfg, store))
    return ExtraGames(store, rows, classes[player[rows]], len(chosen))


def within_handicap(cfg, store: GameStore) -> np.ndarray:
    """Mask of ``store`` games at most ``train.max_handicap`` stones (all when unset).

    HD[2+] records carry no setup stones and their B/W labels are swapped, so
    the "player's" plies are the opponent's (docs/analysis.md section 3); no
    official test game is past HD[1].
    """
    max_handicap = cfg.dotted("train.max_handicap", None)
    if max_handicap is None:
        return np.ones(len(store.meta), dtype=bool)
    if "hd" not in store.meta.columns:
        raise ValueError(f"train.max_handicap needs the hd column; rebuild {store.root}")
    even = (store.meta["hd"] <= max_handicap).to_numpy()
    get_logger().info(
        "train.max_handicap=%d keeps %d of %d games of %s",
        max_handicap,
        int(even.sum()),
        len(even),
        store.root,
    )
    return even


@dataclass
class Enrolment:
    """Gallery games of one candidate pool, trained as classes after all others."""

    player_ids: np.ndarray
    games: GameBatch
    owner: np.ndarray

    @property
    def n_players(self) -> int:
        return len(self.player_ids)


def enrolment(cfg, exact_features: int, max_moves: int) -> Enrolment | None:
    """The pool of ``train.enroll``, or None when it is unset."""
    if cfg.dotted("train.enroll", None) is None:
        return None
    path = cfg.get_path("train.enroll")
    candidates = pd.read_csv(path)
    missing = {"player_id", "sgf_content", "color"} - set(candidates.columns)
    if missing:
        raise ValueError(f"{path} lacks the columns {sorted(missing)}")
    candidates = candidates.sort_values("player_id", kind="stable")
    player_ids, owner = np.unique(candidates["player_id"].to_numpy(), return_inverse=True)
    games = GameBatch.from_sgfs(
        candidates["sgf_content"].tolist(),
        candidates["color"].tolist(),
        exact_features,
        max_moves,
    )
    return Enrolment(player_ids, games, owner)


@torch.no_grad()
def add_enrolled_classes(model: MoveSequenceModel, enrolled: Enrolment, **embed_kwargs) -> None:
    """Append one ArcFace class per candidate, at its mean gallery embedding.

    The rows are scaled to the median norm of the existing ones: the head only
    looks at directions, but the norm sets how fast AdamW turns a row.
    """
    embeddings = F.normalize(torch.from_numpy(enrolled.games.embed(model, **embed_kwargs)), dim=-1)
    owner = torch.from_numpy(enrolled.owner)
    means = torch.zeros(enrolled.n_players, embeddings.shape[1]).index_add_(0, owner, embeddings)
    old = model.identity_head.weight
    rows = F.normalize(means, dim=-1) * old.norm(dim=1).median().cpu()
    model.identity_head.weight = nn.Parameter(torch.cat([old, rows.to(old)]))


def _join(arrays: list[np.ndarray]) -> np.ndarray:
    return arrays[0] if len(arrays) == 1 else np.concatenate(arrays)


def prototype_loss(embeddings: torch.Tensor, per_player: int, temperature: float) -> torch.Tensor:
    """GE2E-style loss: each game against every player's mean of the batch.

    ``embeddings`` is ``(players * per_player, dim)`` with each player's games
    contiguous. A game is scored by cosine against the mean of its own player's
    *other* games (leave-one-out) and the mean of every other player's games,
    and the softmax over those ``players`` similarities must pick its own --
    the same shape as the test, a few games matched to unseen players' means.
    """
    if per_player < 2:
        raise ValueError("the prototype loss needs at least 2 games per player")
    e = F.normalize(embeddings.float(), dim=-1)
    players = e.shape[0] // per_player
    grouped = e.view(players, per_player, -1)
    total = grouped.sum(1)
    centroids = F.normalize(total, dim=-1)
    sim = e @ centroids.T  # (games, players)
    owner = torch.arange(players, device=e.device).repeat_interleave(per_player)
    own = F.normalize(total[owner] - e, dim=-1)
    sim = sim.scatter(1, owner[:, None], (e * own).sum(-1, keepdim=True))
    return F.cross_entropy(sim / temperature, owner)


class PlayerBatches:
    """Batches of ``players`` distinct players times ``per_player`` distinct games.

    By default players are drawn in proportion to their game count, so a game is
    about as likely to be in a batch as under the usual uniform shuffle; only
    the grouping changes. ``uniform=True`` draws every player equally often
    instead (a player-balanced pass for the long tail). Players with fewer than
    ``per_player`` games are left out. Yields positions into ``targets``.
    """

    def __init__(
        self, targets: np.ndarray, players: int, per_player: int, seed: int, uniform: bool = False
    ):
        order = np.argsort(targets, kind="stable")
        classes, starts, counts = np.unique(targets[order], return_index=True, return_counts=True)
        keep = counts >= per_player
        if keep.sum() < players:
            raise ValueError(f"only {keep.sum()} players have {per_player} games")
        self.order, self.starts, self.counts = order, starts[keep], counts[keep]
        self.weights = None if uniform else self.counts / self.counts.sum()
        self.players, self.per_player = players, per_player
        self.rng = np.random.default_rng(seed)

    def sample(self) -> np.ndarray:
        chosen = self.rng.choice(len(self.counts), self.players, replace=False, p=self.weights)
        picks = [
            self.starts[c] + self.rng.choice(self.counts[c], self.per_player, replace=False)
            for c in chosen
        ]
        return self.order[np.concatenate(picks)]


class WeightAverage:
    """Exponential moving average of a model's parameters.

    The decay ramps up as ``(1 + n) / (10 + n)`` over the first updates, so the
    average does not stay anchored to the random initialisation.
    """

    def __init__(self, model: nn.Module, decay: float):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"train.ema_decay must lie in (0, 1), got {decay}")
        self.decay = decay
        self.updates = 0
        self.model = copy.deepcopy(model).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        torch._foreach_lerp_(list(self.model.parameters()), list(model.parameters()), 1.0 - decay)
        for mine, theirs in zip(self.model.buffers(), model.buffers()):
            mine.copy_(theirs)


N_POINTS = 361


def next_move_logits(
    model: MoveSequenceModel,
    head: nn.Module,
    moves: torch.Tensor,
    black: torch.Tensor,
    handicap: torch.Tensor,
    features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits over the 361 points for every move after the first, and the moves played.

    The encoder runs with a causal mask, so the output at move ``t`` has seen moves
    ``0..t`` only; both players' moves are predicted.
    """
    hidden, _ = model.encode_tokens(moves, black, handicap, features, causal=True)
    target = moves[:, 1:]
    ok = (target != PAD) & (moves[:, :-1] != PAD)
    return head(hidden[:, :-1][ok]).float(), target[ok].long()


def train_moveseq(cfg) -> Path:
    log = get_logger()
    device = resolve_device(cfg.dotted("train.device", "auto"))
    seed = cfg.dotted("seed", 0)
    store = GameStore.open(cfg.get_path("data.store_dir"))
    meta = store.meta
    splits = load_splits(cfg.get_path("split.path"))
    train_players = np.sort(splits.loc[splits["split"] == "train", "player_idx"].to_numpy())
    classes = np.full(store.n_players, -1, dtype=np.int64)
    classes[train_players] = np.arange(len(train_players))
    player = meta["player_idx"].to_numpy()
    rows = np.flatnonzero((classes[player] >= 0) & within_handicap(cfg, store))
    limit = cfg.dotted("train.limit_games", None)
    if limit:
        rows = np.sort(np.random.default_rng(seed).choice(rows, min(limit, len(rows)), False))
    if not len(rows):
        raise ValueError("train split contains no games")
    rows, val_rows = split_holdout(rows, cfg.dotted("train.val_games", 2048), seed)
    extra = extra_games(cfg, len(train_players), seed)
    n_classes = len(train_players) + (extra.n_players if extra is not None else 0)

    model = build_model(cfg, n_classes).to(device)
    objective = cfg.dotted("train.objective", "arcface")
    if objective not in ("arcface", "nextmove", "playerpolicy"):
        raise ValueError(
            f"train.objective must be arcface, nextmove or playerpolicy, got {objective!r}"
        )
    next_head = vectors = None
    if objective in ("nextmove", "playerpolicy"):
        if cfg.dotted("train.proto.players", 0) or cfg.dotted("train.d4", False):
            raise ValueError(f"train.objective={objective} works without train.proto and train.d4")
        if cfg.dotted("train.ema_decay", None) is not None:
            raise ValueError(f"train.objective={objective} does not keep a weight average")
        dim = model.kwargs["dim"]
        next_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, N_POINTS)).to(device)
        head_init = cfg.dotted("train.init_next_head", None)
        if head_init is not None:
            saved = torch.load(
                cfg.get_path("train.init_next_head"), map_location="cpu", weights_only=False
            )
            if "next_head" not in saved:
                raise ValueError(f"{head_init} has no next_head; it predates saving it")
            next_head.load_state_dict(saved["next_head"])
            log.info("next-move head initialised from %s", head_init)
        if objective == "playerpolicy":
            if cfg.dotted("train.freeze_encoder", False):
                raise ValueError("train.objective=playerpolicy trains the encoder")
            vectors = PlayerVectors(n_classes, dim).to(device)
    elif cfg.dotted("train.init_next_head", None) or cfg.dotted("train.freeze_encoder", False):
        raise ValueError(
            "train.init_next_head and train.freeze_encoder need train.objective=nextmove"
        )
    freeze = next_head is not None and cfg.dotted("train.freeze_encoder", False)
    init = cfg.dotted("train.init_checkpoint", None)
    if init is not None:
        checkpoint = torch.load(
            cfg.get_path("train.init_checkpoint"), map_location="cpu", weights_only=False
        )
        if checkpoint.get("model") != model.kwargs:
            raise ValueError(
                f"{init} was trained with {checkpoint.get('model')}, not {model.kwargs}"
            )
        state = checkpoint["state"]
        skip_head = cfg.dotted("train.init_skip_head", False)
        if skip_head:
            state = {k: v for k, v in state.items() if not k.startswith("identity_head.")}
            missing, unexpected = model.load_state_dict(state, strict=False)
            if unexpected or any(not k.startswith("identity_head.") for k in missing):
                raise ValueError(f"{init} does not fit beyond the head: {missing} {unexpected}")
        else:
            model.load_state_dict(state)
        log.info("weights initialised from %s%s", init, " (fresh head)" if skip_head else "")
    max_moves, version = model.max_moves, model.exact_features
    embed_kwargs = {
        "batch_size": cfg.dotted("eval.embedding_batch_size", 256),
        "amp": cfg.dotted("train.amp", True),
    }
    enrolled = enrolment(cfg, version, max_moves)
    if enrolled is not None:
        if init is None:
            raise ValueError("train.enroll needs train.init_checkpoint to start from")
        if next_head is not None:
            raise ValueError("train.enroll works with train.objective=arcface only")
        add_enrolled_classes(model, enrolled, **embed_kwargs)
        log.info(
            "enrolled %d candidates (%d gallery games) of %s as classes %d..%d",
            enrolled.n_players,
            len(enrolled.owner),
            cfg.get_path("train.enroll"),
            n_classes,
            n_classes + enrolled.n_players - 1,
        )
    log.info(
        "move-sequence model: %d parameters, %d games of %d players, %d held out",
        sum(p.numel() for p in model.parameters()),
        len(rows),
        len(train_players),
        len(val_rows),
    )
    if extra is not None:
        log.info(
            "plus %d games of %d external players from %s",
            len(extra.rows),
            extra.n_players,
            extra.store.root,
        )

    per_epoch = cfg.dotted("train.extra_games_per_epoch", None) if extra is not None else None
    subset_rng = None
    if per_epoch:
        if not isinstance(per_epoch, int) or not 0 < per_epoch <= len(extra.rows):
            raise ValueError(
                f"train.extra_games_per_epoch must be 1..{len(extra.rows)}, got {per_epoch!r}"
            )
        if cfg.dotted("train.proto.players", 0):
            raise ValueError("train.extra_games_per_epoch does not work with train.proto")
        subset_rng = np.random.default_rng([seed, 49])
        log.info("drawing %d of the external games afresh every epoch", per_epoch)

    def extra_pick() -> np.ndarray:
        """Positions into ``extra.rows`` trained on this epoch (all without a subset)."""
        if subset_rng is None:
            return np.arange(len(extra.rows))
        return np.sort(subset_rng.choice(len(extra.rows), per_epoch, replace=False))

    # ---- training games, on the device -------------------------------------
    def pack(source: GameStore, game_rows: np.ndarray) -> np.ndarray:
        all_moves, offsets = np.asarray(source._moves), source.offsets
        return pad_games([all_moves[offsets[i] : offsets[i + 1]] for i in game_rows], max_moves)

    def colour_and_handicap(source: GameStore) -> tuple[np.ndarray, np.ndarray]:
        if "hd" not in source.meta.columns:
            raise SystemExit(f"{source.root} has no hd column; rebuild it")
        return (source.meta["color"] == "B").to_numpy(), (source.meta["hd"] == 1).to_numpy()

    is_black, is_handicap = colour_and_handicap(store)
    sources = [(store, rows, is_black[rows], is_handicap[rows], classes[player[rows]])]
    n_own = len(rows)
    pick = None
    if extra is not None:
        extra_black, extra_handicap = colour_and_handicap(extra.store)
        pick = extra_pick()
        chosen = extra.rows[pick]
        sources.append(
            (
                extra.store,
                chosen,
                extra_black[chosen],
                extra_handicap[chosen],
                extra.targets[pick],
            )
        )
    train_targets = _join([s[4] for s in sources])
    n_train = len(train_targets)
    moves = torch.from_numpy(_join([pack(s[0], s[1]) for s in sources])).to(device)
    black = torch.from_numpy(_join([s[2] for s in sources])).to(device)
    handicap = torch.from_numpy(_join([s[3] for s in sources])).to(device)
    target = torch.from_numpy(train_targets).to(device)
    val_moves = pack(store, val_rows)
    features = val_features = features_np = extra_features = None
    if version:
        started = time.time()
        used = np.concatenate([rows, val_rows])
        cache = _feature_cache(cfg, version)
        cached = store_features(store, used, version, max_moves, cache)
        # Into host memory: a batch gathers 128 random games, and page faults on a
        # memmap would stall the GPU.
        parts = [np.ascontiguousarray(cached[: len(rows)])]
        if extra is not None:
            extra_cache = None if cache is None else extra.store.root / cache.name
            extra_features = store_features(
                extra.store, extra.rows, version, max_moves, extra_cache
            )
            parts.append(
                np.ascontiguousarray(extra_features if subset_rng is None else extra_features[pick])
            )
        features_np = _join(parts)
        features = torch.from_numpy(features_np)
        val_features = np.ascontiguousarray(cached[len(rows) :])
        log.info("exact move features v%d ready in %.0fs", version, time.time() - started)

    # ---- mock evaluation set ------------------------------------------------
    eval_games = None
    eval_every = cfg.dotted("train.eval_every_epochs", 1)
    if eval_every:
        paths = LocalEvalSet.at(cfg.get_path("eval.out_dir"), cfg.dotted("eval.run_on", "val"))
        eval_games = EvalGames.load(paths, version, max_moves)

    def holdout_top1(model: MoveSequenceModel) -> float:
        if not len(val_rows):
            return float("nan")
        embeddings = embed_games(
            model,
            val_moves,
            is_black[val_rows],
            is_handicap[val_rows],
            val_features,
            **embed_kwargs,
        )
        with torch.no_grad():
            predicted = model.logits(torch.from_numpy(embeddings).to(device)).argmax(1)
        return float((predicted.cpu().numpy() == classes[player[val_rows]]).mean())

    def gallery_top1(model: MoveSequenceModel) -> float:
        """Share of gallery games the head gives to their own candidate (memorisation)."""
        embeddings = enrolled.games.embed(model, **embed_kwargs)
        with torch.no_grad():
            predicted = model.logits(torch.from_numpy(embeddings).to(device)).argmax(1)
        return float((predicted.cpu().numpy() == n_classes + enrolled.owner).mean())

    def holdout_next_move(model: MoveSequenceModel) -> float:
        """Top-1 accuracy of the next move on the held-out games."""
        if not len(val_rows):
            return float("nan")
        was_training = model.training
        model.eval()
        hit = total = 0
        batch = embed_kwargs["batch_size"]
        with torch.no_grad():
            for start in range(0, len(val_rows), batch):
                part = slice(start, start + batch)
                chunk = torch.from_numpy(val_moves[part]).to(device).long()
                length = int((chunk != PAD).sum(1).max())
                chunk_features = None
                if val_features is not None:
                    chunk_features = torch.from_numpy(val_features[part][:, :length]).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits, played = next_move_logits(
                        model,
                        next_head,
                        chunk[:, :length],
                        torch.from_numpy(is_black[val_rows][part]).to(device),
                        torch.from_numpy(is_handicap[val_rows][part]).to(device),
                        chunk_features,
                    )
                hit += int((logits.argmax(1) == played).sum())
                total += len(played)
        model.train(was_training)
        return hit / max(total, 1)

    def holdout_personal(model: MoveSequenceModel) -> dict:
        """Held-out own moves under the player's vector and under ``z_null``."""
        if not len(val_rows):
            return {}
        own = vectors(torch.from_numpy(classes[player[val_rows]]).to(device)).detach()
        null = vectors.table.weight[vectors.null].detach()
        args = (
            model,
            next_head,
            val_moves,
            is_black[val_rows],
            is_handicap[val_rows],
            val_features,
        )
        kwargs = {"batch_size": embed_kwargs["batch_size"], "amp": use_amp}
        mine, anyone = own_move_stats(*args, own, **kwargs), own_move_stats(*args, null, **kwargs)
        return {
            "own_top1": mine.top1(),
            "null_top1": anyone.top1(),
            "own_log_p": mine.mean_log_p(),
            "null_log_p": anyone.mean_log_p(),
        }

    def held_out(model: MoveSequenceModel) -> tuple[float, dict]:
        """``(top-1, extra checkpoint fields)`` of the next-move objectives."""
        if vectors is None:
            return holdout_next_move(model), {}
        personal = holdout_personal(model)
        return personal.get("own_top1", float("nan")), {
            "personal": personal,
            "player_vectors": vectors.table.weight.detach().cpu().clone(),
        }

    def describe(personal: dict) -> str:
        if not personal:
            return ""
        return (
            f" (own z top1 {personal['own_top1']:.4f} log p {personal['own_log_p']:.4f};"
            f" z_null top1 {personal['null_top1']:.4f} log p {personal['null_log_p']:.4f})"
        )

    # ---- optimisation -------------------------------------------------------
    batch_size = cfg.dotted("train.batch_size", 128)
    proto_players = cfg.dotted("train.proto.players", 0)
    proto_games = cfg.dotted("train.proto.games_per_player", 4)
    proto_temperature = cfg.dotted("train.proto.temperature", 0.05)
    arcface_weight = cfg.dotted("train.proto.arcface_weight", 1.0) if proto_players else 1.0
    proto_weight = cfg.dotted("train.proto.loss_weight", 1.0)
    sampling = cfg.dotted("train.proto.sampling", "games")
    if sampling not in ("games", "players"):
        raise ValueError(f"train.proto.sampling must be games or players, got {sampling!r}")
    sampler = None
    if proto_players:
        batch_size = proto_players * proto_games
        sampler = PlayerBatches(
            train_targets, proto_players, proto_games, seed, uniform=sampling == "players"
        )
        log.info(
            "player batches: %d players x %d games drawn by %s; prototype loss weight %g "
            "(temperature %g), ArcFace weight %g",
            proto_players,
            proto_games,
            sampling,
            proto_weight,
            proto_temperature,
            arcface_weight,
        )
    epochs = cfg.dotted("train.epochs", 12)
    steps_per_epoch = n_train // batch_size
    if enrolled is not None:
        if sampler is not None:
            raise ValueError("train.enroll does not work with train.proto")
        steps = cfg.dotted("train.steps", None)
        if not isinstance(steps, int) or steps <= 0:
            raise ValueError(f"train.enroll needs train.steps > 0, got {steps!r}")
        enroll_batch = cfg.dotted("train.enroll_batch", None) or batch_size // 2
        if not 0 < enroll_batch < batch_size:
            raise ValueError(f"train.enroll_batch must be 1..{batch_size - 1}, got {enroll_batch}")
        epochs, steps_per_epoch = 1, steps
        gallery_moves = torch.from_numpy(enrolled.games.moves).to(device)
        gallery_black = torch.from_numpy(enrolled.games.black).to(device)
        gallery_handicap = torch.from_numpy(enrolled.games.handicap).to(device)
        gallery_target = torch.from_numpy(n_classes + enrolled.owner).to(device)
        gallery_features = None
        if features is not None:
            gallery_features = torch.from_numpy(enrolled.games.features).to(device)
        counts = np.bincount(enrolled.owner, minlength=enrolled.n_players)
        gallery_start = torch.from_numpy(np.cumsum(counts) - counts).to(device)
        gallery_count = torch.from_numpy(counts).to(device)
        log.info(
            "%d steps of %d training + %d gallery games",
            steps,
            batch_size - enroll_batch,
            enroll_batch,
        )
    elif cfg.dotted("train.steps", None) is not None:
        raise ValueError("train.steps is only for train.enroll")
    if steps_per_epoch == 0:
        raise ValueError(f"{n_train} games do not fill one batch of {batch_size}")
    total_steps = steps_per_epoch * epochs
    parameters = [] if freeze else list(model.parameters())
    if freeze:
        model.requires_grad_(False)
    if next_head is not None:
        parameters += list(next_head.parameters())
    groups = [{"params": parameters}]
    null_rate = cfg.dotted("train.null_rate", 0.1)
    if vectors is not None:
        vector_lr = cfg.dotted("train.vector_learning_rate", 2.5e-3)
        groups.append({"params": list(vectors.parameters()), "lr": vector_lr, "weight_decay": 0.0})
        log.info(
            "player vectors: %d x %d at lr %g, z_null for %.0f%% of games",
            vectors.table.num_embeddings,
            vectors.table.embedding_dim,
            vector_lr,
            100 * null_rate,
        )
    optimizer = torch.optim.AdamW(
        groups,
        lr=cfg.dotted("train.learning_rate", 5e-4),
        weight_decay=cfg.dotted("train.weight_decay", 0.01),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: lr_factor(
            step,
            warmup=cfg.dotted("train.warmup_steps", 1000),
            total=total_steps,
            schedule=cfg.dotted("train.lr_schedule", "cosine"),
            min_factor=cfg.dotted("train.min_lr_factor", 0.02),
        ),
    )
    use_amp = cfg.dotted("train.amp", True) and device.type == "cuda"
    # nextmove only: stop after max_hours, or once the held-out next-move top-1
    # gained less than min_hourly_gain since the previous check (every checkpoint_hours).
    max_hours = cfg.dotted("train.max_hours", None)
    every_hours = cfg.dotted("train.checkpoint_hours", 1.0)
    min_gain = cfg.dotted("train.min_hourly_gain", None)
    use_d4 = cfg.dotted("train.d4", False)
    grad_clip = cfg.dotted("train.grad_clip", 1.0)
    log_every = cfg.dotted("train.log_every", 500)
    checkpoint_every = cfg.dotted("train.checkpoint_every_epochs", None)
    checkpoint_dir = cfg.get_path("train.checkpoint_dir", "runs/moveseq/checkpoints")
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    ema_decay = cfg.dotted("train.ema_decay", None)
    average = None if ema_decay is None else WeightAverage(model, ema_decay)
    if average is not None:
        log.info("keeping a weight average with decay %g", ema_decay)

    def redraw_extra() -> None:
        """Replace the external games of the training tensors by a fresh draw."""
        pick = extra_pick()
        chosen = extra.rows[pick]
        moves[n_own:] = torch.from_numpy(pack(extra.store, chosen)).to(device)
        black[n_own:] = torch.from_numpy(extra_black[chosen]).to(device)
        handicap[n_own:] = torch.from_numpy(extra_handicap[chosen]).to(device)
        target[n_own:] = torch.from_numpy(extra.targets[pick]).to(device)
        if features_np is not None:
            # mode="clip" writes straight into the buffer instead of a temporary copy.
            np.take(extra_features, pick, axis=0, out=features_np[n_own:], mode="clip")

    step = 0
    run_started = time.time()
    next_check, accuracies, stop = every_hours, [], False
    for epoch in range(1, epochs + 1):
        if subset_rng is not None and epoch > 1:
            started = time.time()
            redraw_extra()
            log.info("epoch %d: external games redrawn in %.0fs", epoch, time.time() - started)
        model.train(not freeze)
        order = torch.randperm(n_train, device=device, generator=generator)
        started = time.time()
        running = 0.0
        for i in range(steps_per_epoch):
            if enrolled is not None:
                index = torch.randint(
                    n_train, (batch_size - enroll_batch,), device=device, generator=generator
                )
                who = torch.randint(
                    enrolled.n_players, (enroll_batch,), device=device, generator=generator
                )
                within = torch.rand(enroll_batch, device=device, generator=generator)
                picked = gallery_start[who] + (within * gallery_count[who]).long()
                batch_moves = torch.cat([moves[index], gallery_moves[picked]]).long()
                batch_black = torch.cat([black[index], gallery_black[picked]])
                batch_handicap = torch.cat([handicap[index], gallery_handicap[picked]])
                batch_target = torch.cat([target[index], gallery_target[picked]])
            else:
                if sampler is None:
                    index = order[i * batch_size : (i + 1) * batch_size]
                else:
                    index = torch.from_numpy(sampler.sample()).to(device)
                batch_moves = moves[index].long()
                batch_black, batch_handicap = black[index], handicap[index]
                batch_target = target[index]
            length = int((batch_moves != PAD).sum(1).max())
            batch_moves = batch_moves[:, :length]
            batch_features = None
            if features is not None:
                batch_features = features[index.cpu()][:, :length].to(device)
                if enrolled is not None:
                    batch_features = torch.cat(
                        [batch_features, gallery_features[picked][:, :length]]
                    )
            d4 = torch.randint(8, (len(batch_moves),), device=device) if use_d4 else None
            if vectors is not None:
                who = torch.where(
                    torch.rand(len(batch_target), device=device, generator=generator) < null_rate,
                    vectors.null,
                    batch_target,
                )
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits, played, _ = own_move_logits(
                        model,
                        next_head,
                        batch_moves,
                        batch_black,
                        batch_handicap,
                        batch_features,
                        vectors(who),
                    )
                loss = criterion(logits, played)
            elif next_head is not None:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits, played = next_move_logits(
                        model, next_head, batch_moves, batch_black, batch_handicap, batch_features
                    )
                loss = criterion(logits, played)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    embeddings = model.encode(
                        batch_moves, batch_black, batch_handicap, batch_features, d4
                    )
                loss = arcface_weight * criterion(
                    model.logits(embeddings, batch_target), batch_target
                )
            if sampler is not None and proto_weight:
                loss = loss + proto_weight * prototype_loss(
                    embeddings, proto_games, proto_temperature
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                clipped = parameters if freeze else list(model.parameters())
                if vectors is not None:
                    clipped = parameters + list(vectors.parameters())
                nn.utils.clip_grad_norm_(clipped, grad_clip)
            optimizer.step()
            scheduler.step()
            if average is not None:
                average.update(model)
            step += 1
            running = loss.item() if i == 0 else 0.98 * running + 0.02 * loss.item()
            if log_every and step % log_every == 0:
                log.info(
                    "epoch %d step %d/%d loss %.3f lr %.2e %.1f it/s",
                    epoch,
                    i + 1,
                    steps_per_epoch,
                    running,
                    scheduler.get_last_lr()[0],
                    (i + 1) / (time.time() - started),
                )
            if next_head is None:
                continue
            hours = (time.time() - run_started) / 3600
            if every_hours and hours >= next_check:
                top1, fields = held_out(model)
                accuracies.append(top1)
                save_checkpoint(
                    checkpoint_dir / f"hour_{len(accuracies):02d}.pt",
                    model,
                    {
                        "epoch": epoch,
                        "step": step,
                        "objective": objective,
                        "next_move_top1": accuracies[-1],
                        "next_head": next_head.state_dict(),
                        **fields,
                    },
                )
                log.info(
                    "%.2fh step %d: held-out next-move top1 %.4f%s",
                    hours,
                    step,
                    accuracies[-1],
                    describe(fields.get("personal", {})),
                )
                next_check += every_hours
                if min_gain is not None and len(accuracies) >= 2:
                    stop = accuracies[-1] - accuracies[-2] < min_gain
                    if stop:
                        log.info(
                            "top1 gained less than %g since the last check: stopping", min_gain
                        )
            if max_hours is not None and hours >= max_hours:
                log.info("%.2fh reached train.max_hours=%g: stopping", hours, max_hours)
                stop = True
            if stop:
                break
        if next_head is not None:
            top1, fields = held_out(model)
            log.info(
                "epoch %d done in %.0fs: loss %.3f, held-out next-move top1 %.4f%s",
                epoch,
                time.time() - started,
                running,
                top1,
                describe(fields.get("personal", {})),
            )
            if stop:
                break
            continue
        scored = model if average is None else average.model
        line = f"epoch {epoch} done in {time.time() - started:.0f}s: loss {running:.3f}"
        line += f", holdout top1 {holdout_top1(scored):.4f}"
        if enrolled is not None:
            line += f", gallery top1 {gallery_top1(scored):.4f}"
        if eval_games is not None and (epoch % eval_every == 0 or epoch == epochs):
            result = eval_games.result(
                eval_games.scores(scored, embed=embed_kwargs, **backend_kwargs(cfg))
            )
            by_size = " ".join(
                f"{row['score']:.3f}" for _, row in sorted(result.by_query_size.items())
            )
            line += f", eval score {result.score:.4f} top1 {result.top1:.4f} ({by_size})"
        log.info(line)
        if checkpoint_every and epoch % checkpoint_every == 0 and epoch != epochs:
            save_checkpoint(checkpoint_dir / f"epoch_{epoch:03d}.pt", scored, {"epoch": epoch})

    out = cfg.get_path("train.checkpoint", "runs/moveseq/final.pt")
    final = model if average is None else average.model
    extra_info = {
        "epoch": epoch if next_head is not None else epochs,
        "objective": objective,
        "config": dict(cfg),
    }
    if enrolled is not None:
        extra_info["enrolled"] = enrolled.player_ids.tolist()
    if next_head is not None:
        extra_info["next_head"] = next_head.state_dict()
        top1, fields = held_out(model)
        extra_info["next_move_top1"] = top1
        extra_info.update(fields)
        log.info(
            "held-out next-move top1 of the saved model %.4f%s",
            top1,
            describe(fields.get("personal", {})),
        )
    save_checkpoint(out, final, extra_info)
    log.info("checkpoint written to %s", out)
    return out
