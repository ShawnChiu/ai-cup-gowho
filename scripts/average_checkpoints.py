"""Write the weight average of several checkpoints of one run.

    python scripts/average_checkpoints.py \\
        runs/handicap_split2/checkpoints/step_00651636.pt \\
        runs/handicap_split2/checkpoints/step_00687838.pt \\
        runs/handicap_split2/checkpoints/step_00724040.pt \\
        --out runs/handicap_split2/avg_ep18_20.pt

Use the last few epochs, where the loss has flattened; the output loads like
any checkpoint (``predict_official.py --checkpoint``, ``cache_embeddings.py``).
See ``gowho.models.averaging`` for what is and is not averaged.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from gowho.models.averaging import average_checkpoints


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        averaged = average_checkpoints(args.checkpoints)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(averaged, args.out)
    print(f"averaged {len(args.checkpoints)} checkpoints -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
