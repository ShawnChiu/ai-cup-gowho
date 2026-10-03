"""KataGo-shaped spatial encoder; the default projection does no spatial pooling."""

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


BOARD_PROJECTIONS = ("flatten", "bottleneck", "landing_point")
GLOBAL_POOLS = ("mean", "mean_max", "attention", "coarse")

#: 1x1 width the ``bottleneck`` projection squeezes the feature map to.
BOTTLENECK_CHANNELS = 16
#: Weight maps of the ``attention`` global pool.
ATTENTION_POOL_HEADS = 4
#: 1x1 width and grid of the ``coarse`` global pool.
COARSE_CHANNELS = 8
COARSE_GRID = 5


class GlobalPool(nn.Module):
    """Whole-board summary of a ``(batch, channels, H, W)`` map for ``landing_point``.

    ``mean``      board average                              -> channels
    ``mean_max``  board average and board maximum            -> 2 x channels
    ``attention`` 1x1 conv to 4 maps, each softmaxed over the board and used
                  to average the features                    -> 4 x channels
    ``coarse``    1x1 conv to 8 channels, adaptive-averaged to 5x5 -> 200
    """

    def __init__(self, kind: str, channels: int) -> None:
        super().__init__()
        if kind not in GLOBAL_POOLS:
            raise ValueError(f"model.global_pool must be one of {GLOBAL_POOLS}, got {kind!r}")
        self.kind = kind
        self.reduce = None
        if kind == "mean":
            self.out_dim = channels
        elif kind == "mean_max":
            self.out_dim = 2 * channels
        elif kind == "attention":
            self.reduce = nn.Conv2d(channels, ATTENTION_POOL_HEADS, 1)
            self.out_dim = ATTENTION_POOL_HEADS * channels
        else:
            self.reduce = nn.Conv2d(channels, COARSE_CHANNELS, 1)
            self.out_dim = COARSE_CHANNELS * COARSE_GRID * COARSE_GRID

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.flatten(start_dim=2)
        if self.kind == "mean":
            return flat.mean(dim=2)
        if self.kind == "mean_max":
            return torch.cat([flat.mean(dim=2), flat.amax(dim=2)], dim=1)
        if self.kind == "attention":
            weights = torch.softmax(self.reduce(x).flatten(start_dim=2), dim=2)
            # (B, heads, HW) x (B, HW, C) -> (B, heads, C)
            return torch.bmm(weights, flat.transpose(1, 2)).flatten(start_dim=1)
        pooled = nn.functional.adaptive_avg_pool2d(self.reduce(x), COARSE_GRID)
        return pooled.flatten(start_dim=1)


class BoardEncoder(nn.Module):
    """Encode one board snapshot into a fixed-size vector.

    ``projection`` picks how the final feature map becomes that vector:

    ``flatten``       Linear over the whole map; keeps every point's position.
    ``bottleneck``    1x1 conv to 16 channels first, then the same Linear,
                      which cuts the projection's weights by channels / 16.
    ``landing_point`` the features at the point that was played, joined with
                      a :class:`GlobalPool` summary, through a Linear, plus a
                      learned embedding of the point itself. Index 361 is a
                      pass, which has no features to read and gets zeros.

    The played point is read off the input's played-move plane
    (``played_channel``), so the encoder's call signature does not change.
    """

    def __init__(
        self,
        in_channels: int,
        channels: int = 128,
        blocks: int = 8,
        embedding_dim: int = 256,
        board_size: int = 19,
        projection: str = "flatten",
        global_pool: str = "mean_max",
        played_channel: int | None = None,
    ) -> None:
        super().__init__()
        if projection not in BOARD_PROJECTIONS:
            raise ValueError(
                f"model.board_projection must be one of {BOARD_PROJECTIONS}, got {projection!r}"
            )
        self.board_size = board_size
        self.projection_kind = projection
        self.played_channel = in_channels - 1 if played_channel is None else played_channel
        self.stem = nn.Conv2d(in_channels, channels, 3, padding=1, bias=False)
        self.blocks = nn.Sequential(*(PreActResidualBlock(channels) for _ in range(blocks)))
        self.output_norm = nn.BatchNorm2d(channels)
        self.output_activation = nn.ReLU(inplace=True)
        points = board_size * board_size
        # Named so that flatten checkpoints from before this option load unchanged.
        self.reduce = None
        self.global_pool = None
        self.point_embedding = None
        if projection == "flatten":
            self.projection = nn.Linear(channels * points, embedding_dim)
        elif projection == "bottleneck":
            self.reduce = nn.Conv2d(channels, BOTTLENECK_CHANNELS, 1)
            self.projection = nn.Linear(BOTTLENECK_CHANNELS * points, embedding_dim)
        else:
            self.global_pool = GlobalPool(global_pool, channels)
            self.projection = nn.Linear(channels + self.global_pool.out_dim, embedding_dim)
            self.point_embedding = nn.Embedding(points + 1, embedding_dim)

    def landing_points(self, x: torch.Tensor) -> torch.Tensor:
        """Played point per board from the input planes; ``H*W`` where none is marked (pass)."""
        played = x[:, self.played_channel].flatten(start_dim=1)
        value, index = played.max(dim=1)
        return torch.where(value > 0, index, torch.full_like(index, played.shape[1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected (batch, channels, height, width), got {tuple(x.shape)}")
        landing = self.landing_points(x) if self.projection_kind == "landing_point" else None
        x = self.stem(x)
        x = self.blocks(x)
        x = self.output_activation(self.output_norm(x))
        if self.projection_kind == "flatten":
            return self.projection(x.flatten(start_dim=1))
        if self.projection_kind == "bottleneck":
            return self.projection(self.reduce(x).flatten(start_dim=1))

        flat = x.flatten(start_dim=2)
        points = flat.shape[2]
        is_pass = landing == points
        # Clamp so a pass gathers a real point, then zero it out.
        gather_at = landing.clamp(max=points - 1)
        local = flat.gather(2, gather_at.view(-1, 1, 1).expand(-1, flat.shape[1], 1)).squeeze(2)
        local = local.masked_fill(is_pass.unsqueeze(1), 0.0)
        fused = torch.cat([local, self.global_pool(x)], dim=1)
        return self.projection(fused) + self.point_embedding(landing)
