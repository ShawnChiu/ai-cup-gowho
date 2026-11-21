"""Transformer over the whole move list: one token per move, no board CNN.

Every token is the sum of embeddings for

* the point and whose move it is (the player's or the opponent's),
* the move number,
* the offset from the previous move and from the move before that,
* the game: the player's colour and whether it is an HD[1] game,
* optionally a (2R+1)^2 patch of the board around the point, rebuilt on the GPU
  from the earlier moves **without** captures (``approx_patch``),
* optionally the exact per-move features of :mod:`gowho.moveseq.features`.

With ``spatial_bias`` every attention score also gets a learnt bias per head
looked up by the board offset (row, column) between the two moves, shared by
all layers and zero at the start, so a model with it loads the weights of one
without and computes the same thing until trained.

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


class _OffsetBias(torch.autograd.Function):
    """``table[:, index]`` as ``(batch, heads, L, L)`` in ``dtype`` with ``-inf``
    where ``blocked``; the gradient of ``table`` is summed with ``bincount``.

    ``table`` is ``(heads, offsets)``, ``index`` ``(batch, L, L)`` long and
    ``blocked`` a bool mask broadcastable to it. Same values and gradient as
    ``table[:, index].transpose(0, 1).masked_fill(blocked[:, None], -inf)``.
    """

    @staticmethod
    def forward(ctx, table, index, blocked, dtype):
        heads, offsets = table.shape
        batch, length, _ = index.shape
        blocked = blocked.expand(batch, length, length)
        # blocked pairs read and write one extra slot that holds -inf / is dropped
        index = index.masked_fill(blocked, offsets)
        lookup = torch.cat([table.detach(), table.new_full((heads, 1), float("-inf"))], 1)
        lookup = lookup.to(dtype)
        out = torch.empty(batch, heads, length, length, dtype=dtype, device=table.device)
        for h in range(heads):
            out[:, h] = lookup[h][index]
        ctx.save_for_backward(index)
        ctx.shape = (heads, offsets, table.dtype)
        return out

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        heads, offsets, dtype = ctx.shape
        flat = index.reshape(-1)
        rows = [
            torch.bincount(flat, weights=grad[:, h].reshape(-1).float(), minlength=offsets + 1)
            for h in range(heads)
        ]
        return torch.stack(rows)[:, :offsets].to(dtype), None, None, None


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
        spatial_bias: bool = False,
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
        if spatial_bias:  # only when on, so older checkpoints keep matching kwargs
            self.kwargs["spatial_bias"] = True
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
        self.heads = heads
        self.spatial = None
        if spatial_bias:
            # heads x (37 * 37 board offsets + 1 for a pair with a padded move)
            self.spatial = nn.Parameter(torch.zeros(heads, 37 * 37 + 1))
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

        Arguments as in :meth:`encode_tokens`.
        """
        hidden, own = self.encode_tokens(moves, black, handicap, features, d4)
        weight = own.to(hidden.dtype)[..., None]
        pooled = (hidden * weight).sum(1) / weight.sum(1).clamp_min(1)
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
        if self.spatial is None:
            hidden = self.tf(x, mask=mask, src_key_padding_mask=~keep)
        else:
            hidden = self.tf(x, mask=self._spatial_mask(row, col, valid, keep, mask, x.dtype))
        return hidden, keep & mine

    def _spatial_mask(self, row, col, valid, keep, causal, dtype) -> torch.Tensor:
        """Float attention mask ``(batch * heads, L, L)``: the offset bias, ``-inf``
        on dropped or padded keys and, when ``causal`` is given, on later moves.

        Built by :class:`_OffsetBias` straight in the dtype attention runs in, so
        autocast does not copy it again in every layer, and its backward sums the
        gradient per offset with ``bincount`` instead of the indexing backward,
        which serialises the millions of repeats of each of the 1,370 offsets.
        """
        batch, length = row.shape
        index = (row[:, :, None] - row[:, None, :] + 18) * 37 + (
            col[:, :, None] - col[:, None, :] + 18
        )
        index = torch.where(valid[:, :, None] & valid[:, None, :], index, 37 * 37)
        blocked = ~keep[:, None, :]
        if causal is not None:
            blocked = blocked | causal[None]
        if torch.is_autocast_enabled(row.device.type):
            dtype = torch.get_autocast_dtype(row.device.type)
        bias = _OffsetBias.apply(self.spatial, index, blocked, dtype)
        return bias.view(batch * self.heads, length, length)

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
