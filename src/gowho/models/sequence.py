"""Transformer sequence aggregation over sampled board snapshots."""

from __future__ import annotations

import torch
from torch import nn

from ..features import NUM_CHANNELS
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
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_plies = max_plies
        self.channels_last = channels_last
        self.board = BoardEncoder(
            in_channels,
            channels=cnn_channels,
            blocks=cnn_blocks,
            embedding_dim=embedding_dim,
        )
        self.position = nn.Parameter(torch.zeros(1, max_plies, embedding_dim))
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

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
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
        tokens = self.transformer(tokens + self.position[:, :plies])
        return self.output_norm(tokens.mean(dim=1))
