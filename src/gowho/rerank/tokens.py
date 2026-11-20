"""Per-move vectors of the frozen move-sequence encoder."""

from __future__ import annotations

import numpy as np
import torch

from ..moveseq.model import PAD, MoveSequenceModel


@torch.no_grad()
def own_move_tokens(
    encoder: MoveSequenceModel,
    moves: np.ndarray,
    black: np.ndarray,
    handicap: np.ndarray,
    features: np.ndarray | None = None,
    *,
    batch_size: int = 128,
    amp: bool = True,
    to_cpu: bool = False,
    opponent: bool = False,
) -> list[torch.Tensor]:
    """One ``(own moves, dim)`` float16 tensor per padded game.

    These are the vectors :meth:`MoveSequenceModel.encode` averages (before its
    final LayerNorm). ``to_cpu`` moves them off the GPU, for whole mock sets.
    With ``opponent`` every real move is kept, own moves first, and a last
    column flags whose move it is (0 own, 1 opponent): ``(moves, dim + 1)``.
    """
    encoder.eval()
    device = next(encoder.parameters()).device
    use_amp = amp and device.type == "cuda"
    out: list[torch.Tensor] = []
    for start in range(0, len(moves), batch_size):
        stop = start + batch_size
        m = torch.as_tensor(np.asarray(moves[start:stop])).long().to(device)
        length = max(int((m != PAD).sum(1).max()), 1)
        m = m[:, :length]
        b = torch.as_tensor(np.asarray(black[start:stop])).to(device)
        h = torch.as_tensor(np.asarray(handicap[start:stop])).to(device)
        f = None
        if features is not None:
            f = torch.as_tensor(np.asarray(features[start:stop, :length])).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            hidden, own = encoder.encode_tokens(m, b, h, f)
        hidden = hidden.to(torch.float16)
        other = (m != PAD) & ~own
        if to_cpu:
            hidden, own, other = hidden.cpu(), own.cpu(), other.cpu()
        if not opponent:
            out.extend(hidden[i][own[i]] for i in range(len(m)))
            continue
        for i in range(len(m)):
            mine, theirs = hidden[i][own[i]], hidden[i][other[i]]
            out.append(
                torch.cat(
                    [
                        torch.cat([mine, mine.new_zeros(len(mine), 1)], 1),
                        torch.cat([theirs, theirs.new_ones(len(theirs), 1)], 1),
                    ]
                )
            )
    return out
