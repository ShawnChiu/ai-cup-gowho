"""KataGo-shaped spatial encoder without spatial pooling."""

from __future__ import annotations

import torch
from torch import nn


class PreActResidualBlock(nn.Module):
    """Pre-activation residual block that preserves the 19x19 grid."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(channels)
        self.norm2 = nn.BatchNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(self.activation(self.norm1(x)))
        x = self.conv2(self.activation(self.norm2(x)))
        return residual + x


class BoardEncoder(nn.Module):
    """Encode one board snapshot into a fixed-size vector, with no pooling."""

    def __init__(
        self,
        in_channels: int,
        channels: int = 128,
        blocks: int = 8,
        embedding_dim: int = 256,
        board_size: int = 19,
    ) -> None:
        super().__init__()
        self.board_size = board_size
        self.stem = nn.Conv2d(in_channels, channels, 3, padding=1, bias=False)
        self.blocks = nn.Sequential(*(PreActResidualBlock(channels) for _ in range(blocks)))
        self.output_norm = nn.BatchNorm2d(channels)
        self.output_activation = nn.ReLU(inplace=True)
        self.projection = nn.Linear(channels * board_size * board_size, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected (batch, channels, height, width), got {tuple(x.shape)}")
        x = self.stem(x)
        x = self.blocks(x)
        x = self.output_activation(self.output_norm(x))
        return self.projection(x.flatten(start_dim=1))
