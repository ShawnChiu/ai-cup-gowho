"""Transformer sequence aggregation over sampled board snapshots."""

from __future__ import annotations

import torch
from torch import nn

from ..features import NUM_CHANNELS, PLY_SCALE
from .encoder import BoardEncoder


class GameEncoder(nn.Module):
    """Encode ``K`` snapshots from one game into one 256-d game embedding."""

    def __init__(
        self,
        *,
        in_channels: int = NUM_CHANNELS,
        cnn_channels: int = 128,
        cnn_blocks: int = 8,
        embedding_dim: int = 256,
        transformer_layers: int = 4,
        transformer_heads: int = 8,
        transformer_ffn: int = 1024,
        max_plies: int = 32,
        dropout: float = 0.1,
        channels_last: bool = False,
        use_real_move_positions: bool = False,
        sequence_pooling: str = "mean",
        board_projection: str = "flatten",
        global_pool: str = "mean_max",
        played_channel: int | None = None,
    ) -> None:
        super().__init__()
        if sequence_pooling not in {"mean", "attention"}:
            raise ValueError("sequence_pooling must be 'mean' or 'attention'")
        self.embedding_dim = embedding_dim
        self.max_plies = max_plies
        self.channels_last = channels_last
        self.use_real_move_positions = use_real_move_positions
        self.sequence_pooling = sequence_pooling
        self.board = BoardEncoder(
            in_channels,
            channels=cnn_channels,
            blocks=cnn_blocks,
            embedding_dim=embedding_dim,
            projection=board_projection,
            global_pool=global_pool,
            played_channel=played_channel,
        )
        self.position = nn.Parameter(torch.zeros(1, max_plies, embedding_dim))
        self.move_position = nn.Linear(1, embedding_dim) if use_real_move_positions else None
        self.attention_pool = (
            nn.Linear(embedding_dim, 1) if sequence_pooling == "attention" else None
        )
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=transformer_heads,
            dim_feedforward=transformer_ffn,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        # norm_first rules out the nested-tensor fast path anyway, and saying so
        # keeps torch from warning about it on every run.
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=transformer_layers, enable_nested_tensor=False
        )
        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        frames: torch.Tensor,
        move_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = self.transformer(self._embed(frames, move_positions))
        pooled, _ = self._pool(tokens)
        return self.output_norm(pooled)

    @torch.no_grad()
    def attention(
        self,
        frames: torch.Tensor,
        move_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Run :meth:`forward` layer by layer and keep the attention it used.

        Returns ``(layers, pool, embedding)``: ``layers`` is ``(n_layers, batch,
        heads, plies, plies)`` with queries on the second-last axis, ``pool``
        the ``(batch, plies)`` pooling weights or ``None`` under mean pooling,
        and ``embedding`` what ``forward`` would have returned. Eval mode only:
        dropout would make the weights differ from the ones inference uses.
        """
        if self.training:
            raise RuntimeError("attention() needs eval mode")
        tokens = self._embed(frames, move_positions)
        maps = []
        for layer in self.transformer.layers:
            # Mirrors a norm_first TransformerEncoderLayer, asking self_attn for
            # its per-head weights that the fused forward does not hand back.
            normed = layer.norm1(tokens)
            attended, weights = layer.self_attn(
                normed, normed, normed, need_weights=True, average_attn_weights=False
            )
            tokens = tokens + attended
            tokens = tokens + layer._ff_block(layer.norm2(tokens))
            maps.append(weights)
        pooled, pool_weights = self._pool(tokens)
        return torch.stack(maps), pool_weights, self.output_norm(pooled)

    def _embed(self, frames: torch.Tensor, move_positions: torch.Tensor | None) -> torch.Tensor:
        if frames.ndim != 5:
            raise ValueError(
                f"expected (batch, plies, channels, height, width), got {tuple(frames.shape)}"
            )
        batch, plies = frames.shape[:2]
        if plies > self.max_plies:
            raise ValueError(f"got {plies} plies but max_plies is {self.max_plies}")
        flat = frames.reshape(batch * plies, *frames.shape[2:])
        if self.channels_last:
            flat = flat.contiguous(memory_format=torch.channels_last)
        else:
            flat = flat.contiguous()
        tokens = self.board(flat).reshape(batch, plies, self.embedding_dim)
        tokens = tokens + self.position[:, :plies]
        if self.use_real_move_positions:
            if move_positions is None or move_positions.shape != (batch, plies):
                raise ValueError(
                    f"expected move_positions with shape {(batch, plies)}, "
                    f"got {None if move_positions is None else tuple(move_positions.shape)}"
                )
            positions = move_positions.to(dtype=tokens.dtype).unsqueeze(-1) / PLY_SCALE
            tokens = tokens + self.move_position(positions)
        return tokens

    def _pool(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.sequence_pooling == "mean":
            return tokens.mean(dim=1), None
        weights = torch.softmax(self.attention_pool(tokens).squeeze(-1), dim=1)
        return (tokens * weights.unsqueeze(-1)).sum(dim=1), weights
