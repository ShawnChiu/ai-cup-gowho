"""Full W3 model composed from the spatial, sequence and training heads."""

from __future__ import annotations

import torch
from torch import nn

from ..data import RANKS
from ..features import NUM_CHANNELS
from .heads import ArcFaceHead, RankHead
from .sequence import GameEncoder


class GoWhoModel(nn.Module):
    def __init__(
        self,
        *,
        n_players: int,
        in_channels: int = NUM_CHANNELS,
        embedding_dim: int = 256,
        cnn_channels: int = 128,
        cnn_blocks: int = 8,
        transformer_layers: int = 4,
        transformer_heads: int = 8,
        transformer_ffn: int = 1024,
        max_plies: int = 32,
        dropout: float = 0.1,
        arcface_scale: float = 32.0,
        arcface_margin: float = 0.2,
        n_ranks: int = len(RANKS),
        use_real_move_positions: bool = False,
        sequence_pooling: str = "mean",
        board_projection: str = "flatten",
        global_pool: str = "mean_max",
        played_channel: int | None = None,
    ) -> None:
        super().__init__()
        self.encoder = GameEncoder(
            in_channels=in_channels,
            cnn_channels=cnn_channels,
            cnn_blocks=cnn_blocks,
            embedding_dim=embedding_dim,
            transformer_layers=transformer_layers,
            transformer_heads=transformer_heads,
            transformer_ffn=transformer_ffn,
            max_plies=max_plies,
            dropout=dropout,
            use_real_move_positions=use_real_move_positions,
            sequence_pooling=sequence_pooling,
            board_projection=board_projection,
            global_pool=global_pool,
            played_channel=played_channel,
        )
        self.identity_head = ArcFaceHead(
            embedding_dim, n_players, scale=arcface_scale, margin=arcface_margin
        )
        self.rank_head = RankHead(embedding_dim, n_ranks)

    def set_channels_last(self, enabled: bool) -> None:
        """Switch the NHWC path on (CUDA) or off (CPU).

        Memory layout is a property of the run, not of the architecture, so it
        is set here rather than stored in the checkpoint's ``model_kwargs``.
        """
        self.encoder.channels_last = enabled
        self.to(memory_format=torch.channels_last if enabled else torch.contiguous_format)

    def encode(
        self,
        frames: torch.Tensor,
        move_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.encoder(frames, move_positions)

    def forward(
        self,
        frames: torch.Tensor,
        player_targets: torch.Tensor | None = None,
        move_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedding = self.encode(frames, move_positions)
        identity_logits = self.identity_head(embedding, player_targets)
        rank_logits = self.rank_head(embedding)
        return embedding, identity_logits, rank_logits
