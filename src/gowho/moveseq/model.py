"""Transformer over the whole move list: one token per move, no board CNN.

Every token is the sum of embeddings for

* the point and whose move it is (the player's or the opponent's),
* the move number,
* the offset from the previous move and from the move before that,
* the game: the player's colour and whether it is an HD[1] game,
* optionally a (2R+1)^2 patch of the board around the point, rebuilt on the GPU
  from the earlier moves **without** captures (``approx_patch``),
* optionally the exact per-move features of :mod:`gowho.moveseq.features`.

The game embedding is the mean of the encoder outputs over the player's own
moves. Everything is derived on the GPU from a padded ``(batch, moves)`` matrix,
so training needs no DataLoader workers.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..models.heads import ArcFaceHead
from .features import MAX_MOVES, WINDOW

PAD = 361
"""Token id that fills a row past the end of its game."""


def _d4_points() -> torch.Tensor:
    """``(8, 362)``: where each point (and PAD) lands under the 8 board symmetries."""
    row, col = np.divmod(np.arange(361), 19)
    tables = []
    for k in range(8):
        r, c = row.copy(), col.copy()
        if k & 4:
            r, c = c, r
        if k & 1:
            r = 18 - r
        if k & 2:
            c = 18 - c
        tables.append(np.concatenate([r * 19 + c, [PAD]]))
    return torch.tensor(np.stack(tables), dtype=torch.long)


def _d4_window(width: int) -> torch.Tensor:
    """``(8, 2 * width^2)``: gather indices that apply a symmetry to two stacked windows."""
    half, cells = width // 2, width * width
    tables = []
    for k in range(8):
        perm = [0] * cells
        for dr in range(-half, half + 1):
            for dc in range(-half, half + 1):
                r, c = dr, dc
                if k & 4:
                    r, c = c, r
                if k & 1:
                    r = -r
                if k & 2:
                    c = -c
                perm[(r + half) * width + (c + half)] = (dr + half) * width + (dc + half)
        tables.append(perm + [p + cells for p in perm])
    return torch.tensor(tables, dtype=torch.long)


def _patch_tables(radius: int):
    """Lookup tables for the capture-free patch on a board padded by ``radius``.

    Returns the padded-board cell of every point, the cells of its window, a
    flag per cell for "off the board", and the number of cells including one
    dummy cell that PAD maps to.
    """
    width = 19 + 2 * radius
    row, col = np.divmod(np.arange(361), 19)
    centre = (row + radius) * width + (col + radius)
    offsets = np.array(
        [dr * width + dc for dr in range(-radius, radius + 1) for dc in range(-radius, radius + 1)]
    )
    dummy = width * width
    window = np.concatenate([centre[:, None] + offsets[None], np.full((1, len(offsets)), dummy)])
    centre = np.concatenate([centre, [dummy]])
    off_board = np.ones((width, width), dtype=np.float32)
    off_board[radius : radius + 19, radius : radius + 19] = 0
    off_board = np.concatenate([off_board.ravel(), [0.0]])
    return torch.tensor(centre), torch.tensor(window), torch.tensor(off_board), dummy + 1


class MoveSequenceModel(nn.Module):
    """Encode a game's move list into one embedding; ArcFace over training players."""

    def __init__(
        self,
        n_players: int,
        *,
        dim: int = 256,
        layers: int = 6,
        heads: int = 8,
        ffn: int = 1024,
        dropout: float = 0.1,
        approx_patch: bool = True,
        patch_radius: int = 3,
        exact_features: int = 1,
        token_dropout: float = 0.0,
        arcface_scale: float = 32.0,
        arcface_margin: float = 0.2,
        max_moves: int = MAX_MOVES,
    ) -> None:
        super().__init__()
        if exact_features not in (0, 1, 2):
            raise ValueError(f"exact_features must be 0, 1 or 2, got {exact_features}")
        self.kwargs = {
            "dim": dim,
            "layers": layers,
            "heads": heads,
            "ffn": ffn,
            "dropout": dropout,
            "approx_patch": approx_patch,
            "patch_radius": patch_radius,
            "exact_features": exact_features,
            "token_dropout": token_dropout,
            "arcface_scale": arcface_scale,
            "arcface_margin": arcface_margin,
            "max_moves": max_moves,
        }
        self.embedding_dim = dim
        self.max_moves = max_moves
        self.exact_features = exact_features
        self.token_dropout = token_dropout

        self.point = nn.Embedding(2 * 362, dim)  # (opponent / player) x point
        self.ply = nn.Embedding(max_moves, dim)
        self.rel1 = nn.Embedding(37 * 37 + 1, dim)
        self.rel2 = nn.Embedding(37 * 37 + 1, dim)
        self.game = nn.Embedding(4, dim)  # colour x handicap
        self.register_buffer("d4_points", _d4_points(), persistent=False)

        self.patch = None
        if approx_patch:
            centre, window, off_board, cells = _patch_tables(patch_radius)
            self.register_buffer("patch_centre", centre, persistent=False)
            self.register_buffer("patch_window", window, persistent=False)
            self.register_buffer("patch_off_board", off_board, persistent=False)
            self.patch_cells = cells
            k = (2 * patch_radius + 1) ** 2
            self.patch = nn.Sequential(nn.Linear(3 * k, dim), nn.GELU(), nn.Linear(dim, dim))

        self.exact = None
        if exact_features:
            width = WINDOW[exact_features]
            cells = width * width
            self.exact = nn.Sequential(nn.Linear(2 * cells, dim), nn.GELU(), nn.Linear(dim, dim))
            self.e_cap = nn.Embedding(8, dim)
            self.e_lib = nn.Embedding(16, dim)
            self.e_size = nn.Embedding(8, dim)
            self.e_atari = nn.Embedding(4, dim)
            if exact_features == 2:
                self.e_ownlib = nn.Embedding(8, dim)
                self.e_opplib = nn.Embedding(8, dim)
                self.e_ownadj = nn.Embedding(8, dim)
                self.e_oppadj = nn.Embedding(8, dim)
                self.e_ko = nn.Embedding(2, dim)
            # Version 1 packs both colours' windows into the first 50 bits of one word.
            n_bits = 2 * cells if exact_features == 1 else cells
            self.register_buffer("bits", torch.arange(n_bits), persistent=False)
            self.register_buffer("d4_window", _d4_window(width), persistent=False)

        self.in_norm = nn.LayerNorm(dim)
        layer = nn.TransformerEncoderLayer(
            dim, heads, ffn, dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(dim)
        self.identity_head = ArcFaceHead(dim, n_players, scale=arcface_scale, margin=arcface_margin)

    def _approx_patch(self, moves: torch.Tensor, mine: torch.Tensor, dtype) -> torch.Tensor:
        """Stones in the window before each move, ignoring captures: mover's, other's, off-board."""
        cell = self.patch_centre[moves]
        half = torch.float16 if moves.is_cuda else torch.float32
        one_hot = F.one_hot(cell, self.patch_cells).to(half)
        placed_mine = one_hot * mine[..., None]
        placed_theirs = one_hot * (~mine)[..., None]
        before_mine = placed_mine.cumsum(1) - placed_mine
        before_theirs = placed_theirs.cumsum(1) - placed_theirs
        window = self.patch_window[moves]
        mine_w, theirs_w = before_mine.gather(2, window), before_theirs.gather(2, window)
        mover_own = torch.where(mine[..., None], mine_w, theirs_w).clamp(max=1)
        mover_opp = torch.where(mine[..., None], theirs_w, mine_w).clamp(max=1)
        off_board = self.patch_off_board[window].to(mover_own.dtype)
        return torch.cat([mover_own, mover_opp, off_board], dim=-1).to(dtype)

    def _exact(self, features: torch.Tensor, d4: torch.Tensor | None, dtype) -> torch.Tensor:
        word_a = features[..., 0]
        if self.exact_features == 1:
            stones = (word_a[..., None] >> self.bits) & 1
        else:
            word_b = features[..., 1]
            stones = torch.cat(
                [(word_a[..., None] >> self.bits) & 1, (word_b[..., None] >> self.bits) & 1], -1
            )
        if d4 is not None:
            batch, length, width = stones.shape
            stones = stones.gather(2, self.d4_window[d4][:, None, :].expand(batch, length, width))
        out = self.exact(stones.to(dtype))
        out = out + self.e_cap((word_a >> 50) & 7) + self.e_lib((word_a >> 53) & 15)
        out = out + self.e_size((word_a >> 57) & 7) + self.e_atari((word_a >> 60) & 3)
        if self.exact_features == 2:
            out = out + self.e_ownlib((word_b >> 50) & 7) + self.e_opplib((word_b >> 53) & 7)
            out = out + self.e_ownadj((word_b >> 56) & 7) + self.e_oppadj((word_b >> 59) & 7)
            out = out + self.e_ko((word_b >> 62) & 1)
        return out

    def encode(
        self,
        moves: torch.Tensor,
        black: torch.Tensor,
        handicap: torch.Tensor,
        features: torch.Tensor | None = None,
        d4: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Game embeddings ``(batch, dim)``: the mean of :meth:`encode_tokens` over own moves.

        With a :class:`PoolTeacher` attached (:func:`attach_pool_teacher`) the mean
        is weighted by ``(1 - p_t) ** gamma`` per move instead.

        Arguments as in :meth:`encode_tokens`.
        """
        hidden, own = self.encode_tokens(moves, black, handicap, features, d4)
        teacher = self.__dict__.get("pool_teacher")
        if teacher is None:
            weight = own.to(hidden.dtype)[..., None]
            pooled = (hidden * weight).sum(1) / weight.sum(1).clamp_min(1)
        else:
            # ``moves``/``features`` are still untransformed here; ``d4`` acts inside.
            soft = own.float() * teacher.weights(moves, black, handicap, features)
            weight = soft.to(hidden.dtype)[..., None]
            pooled = (hidden * weight).sum(1) / weight.sum(1).clamp_min(1e-6)
        return self.out_norm(pooled)

    def encode_tokens(
        self,
        moves: torch.Tensor,
        black: torch.Tensor,
        handicap: torch.Tensor,
        features: torch.Tensor | None = None,
        d4: torch.Tensor | None = None,
        causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encoder outputs before pooling and which of them :meth:`encode` averages.

        Returns ``(hidden, own)``: ``(batch, length, dim)`` and a ``(batch, length)``
        bool mask of the identified player's real moves (minus dropped tokens).

        Args:
            moves: ``(batch, length)`` long, points 0..360 padded with :data:`PAD`.
            black: ``(batch,)`` bool, whether the player to identify held black.
            handicap: ``(batch,)`` bool, whether the game is HD[1].
            features: ``(batch, length, words)`` int64 from
                :func:`gowho.moveseq.features.move_features`; required when the
                model was built with ``exact_features``. Always computed on the
                **untransformed** game -- ``d4`` permutes the windows here.
            d4: ``(batch,)`` long in 0..7, a board symmetry per game, or None.
            causal: let each move attend only to itself and earlier moves.
        """
        batch, length = moves.shape
        if length > self.max_moves:
            raise ValueError(f"{length} moves exceed max_moves={self.max_moves}")
        if self.exact is not None and features is None:
            raise ValueError("this model needs the exact move features")
        if d4 is not None:
            moves = self.d4_points[d4[:, None].expand(batch, length), moves]
        valid = moves != PAD
        t = torch.arange(length, device=moves.device)
        # Black plays the even plies; ``mine`` marks the identified player's moves.
        mine = (t[None] % 2) == (~black).long()[:, None]
        x = self.point(moves + 362 * mine.long()) + self.ply(t)[None]
        row, col = moves // 19, moves % 19
        for lag, table in ((1, self.rel1), (2, self.rel2)):
            index = torch.full((batch, length), 37 * 37, device=moves.device, dtype=torch.long)
            d_row = row[:, lag:] - row[:, :-lag] + 18
            d_col = col[:, lag:] - col[:, :-lag] + 18
            both = valid[:, lag:] & valid[:, :-lag]
            index[:, lag:] = torch.where(both, d_row * 37 + d_col, index[:, lag:])
            x = x + table(index)
        x = x + self.game(black.long() * 2 + handicap.long())[:, None]
        if self.patch is not None:
            x = x + self.patch(self._approx_patch(moves, mine, x.dtype))
        if self.exact is not None:
            x = x + self._exact(features, d4, x.dtype)
        x = self.in_norm(x)

        keep = valid
        if self.training and self.token_dropout > 0:
            keep = valid & (torch.rand(batch, length, device=moves.device) > self.token_dropout)
        mask = None
        if causal:
            mask = torch.ones(length, length, dtype=torch.bool, device=moves.device).triu(1)
        hidden = self.tf(x, mask=mask, src_key_padding_mask=~keep)
        return hidden, keep & mine

    def logits(self, embeddings: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        """ArcFace logits over the training players; the margin applies only with ``targets``."""
        return self.identity_head(embeddings.float(), targets)


def pad_games(games, max_moves: int = MAX_MOVES) -> np.ndarray:
    """Stack move arrays into ``(n_games, max_moves)`` int16, truncated and padded with PAD."""
    out = np.full((len(games), max_moves), PAD, dtype=np.int16)
    for i, moves in enumerate(games):
        n = min(len(moves), max_moves)
        out[i, :n] = moves[:n]
    return out


class PoolTeacher:
    """Frozen next-move model whose ``p_t`` down-weights expected moves when pooling.

    ``p_t`` is the teacher's probability of the move actually played at ``t``
    given moves ``0..t-1`` (causal); the first move has no context and gets
    ``p_0 = 0``. Kept outside the student's module tree, so it is neither saved
    in nor trained with the student's state dict.
    """

    def __init__(
        self, encoder: MoveSequenceModel, head: nn.Module, gamma: float, source: str = ""
    ) -> None:
        self.encoder = encoder.eval().requires_grad_(False)
        self.source = str(source)
        self.head = head.eval().requires_grad_(False)
        self.gamma = float(gamma)

    @torch.no_grad()
    def probability(self, moves, black, handicap, features=None) -> torch.Tensor:
        """``(batch, length)`` float32 ``p_t``; 0 at the first move and on padding."""
        hidden, _ = self.encoder.encode_tokens(moves, black, handicap, features, causal=True)
        logp = torch.log_softmax(self.head(hidden[:, :-1]).float(), -1)
        target = moves[:, 1:]
        p = logp.gather(-1, target.clamp_max(PAD - 1)[..., None])[..., 0].exp()
        p = p * (target != PAD)
        return torch.cat([p.new_zeros(len(moves), 1), p], 1)

    def weights(self, moves, black, handicap, features=None) -> torch.Tensor:
        p = self.probability(moves, black, handicap, features)
        return (1 - p).clamp_min(0) ** self.gamma


def attach_pool_teacher(model: MoveSequenceModel, teacher: PoolTeacher | None) -> None:
    """Make ``model.encode`` pool with ``teacher``'s weights (None detaches)."""
    if teacher is not None and teacher.encoder.exact_features != model.exact_features:
        raise ValueError("the pool teacher needs the same exact_features as the model")
    object.__setattr__(model, "pool_teacher", teacher)
