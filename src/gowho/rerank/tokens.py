"""Per-move vectors of a move-sequence encoder (frozen, or a stem trained with the reranker)."""

from __future__ import annotations

import numpy as np
import torch

from ..moveseq.model import PAD, MoveSequenceModel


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
    grad: bool = False,
) -> list[torch.Tensor]:
    """One ``(own moves, dim)`` float16 tensor per padded game.

    These are the vectors :meth:`MoveSequenceModel.encode` averages (before its
    final LayerNorm). ``to_cpu`` moves them off the GPU, for whole mock sets.
    ``grad`` runs the encoder in train mode with gradients and keeps float32,
    for a stem trained together with the reranker (``rerank.stem``).
    """
    with torch.set_grad_enabled(grad):
        return _own_move_tokens(
            encoder, moves, black, handicap, features, batch_size, amp, to_cpu, grad
        )


def _own_move_tokens(encoder, moves, black, handicap, features, batch_size, amp, to_cpu, grad):
    encoder.train(grad)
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
        hidden = hidden.float() if grad else hidden.to(torch.float16)
        if to_cpu:
            hidden, own = hidden.cpu(), own.cpu()
        out.extend(hidden[i][own[i]] for i in range(len(m)))
    return out
