"""Embed a question set with move-sequence checkpoints, for `ensemble-eval` / `ensemble-submit`.

`moveseq-eval` saves score matrices for the mock sets only; the official test sets
(pub2, priv2) need the raw embeddings so the ensemble can apply its own backend.
This writes one embedding ``.npz`` per (checkpoint, set) in the layout
`gowho.ensemble` reads (``G``, ``Q``, ``owner``, ``gblack``, ``qblack``, ``qidx``,
``cids``, ``qids``, ``nq``), with the same embedding settings as `moveseq-eval`
(batch 256, bf16 on CUDA, no TTA):

    python scripts/moveseq_embed.py --checkpoint runs/moveseq_s1/final.pt runs/moveseq_s2/final.pt \
        --name moveseq_s1 moveseq_s2 --sets local pub2 priv2 --out runs/b7_seq/emb

Output files are ``<out>/<name>_<set>.npz``. ``local`` and ``test`` are the v2 big
val/test mock sets, ``pub2``/``priv2`` the second-round official questions.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gowho.localeval import load_questions
from gowho.moveseq.evaluation import GameBatch
from gowho.moveseq.inference import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
MOCK = ROOT / "data/interim/v2/eval_v2_big"
OFFICIAL = ROOT / "data/raw_tests_20261108_extract/tests"
SETS = {
    "local": (MOCK / "val/questions.csv", MOCK / "val/candidates.csv"),
    "test": (MOCK / "test/questions.csv", MOCK / "test/candidates.csv"),
    "pub2": (
        OFFICIAL / "player_identification_test2_public.csv",
        OFFICIAL / "player_identification_candidates2_public.csv",
    ),
    "priv2": (
        OFFICIAL / "player_identification_test2_private.csv",
        OFFICIAL / "player_identification_candidates2_private.csv",
    ),
}


def load_set(name: str, limit: int = 0):
    """Gallery and query games plus the layout arrays, in sorted-candidate order."""
    questions_csv, candidates_csv = SETS[name]
    galleries = list(pd.read_csv(candidates_csv).groupby("player_id", sort=True))
    meta, question_sgfs, question_colors = load_questions(questions_csv)
    gallery = [s for _, g in galleries for s in g["sgf_content"]]
    gallery_colors = [c for _, g in galleries for c in g["color"]]
    queries = [s for games in question_sgfs for s in games]
    query_colors = [c for colors in question_colors for c in colors]
    layout = {
        "cids": np.array([p for p, _ in galleries]).astype(str),
        "owner": np.repeat(np.arange(len(galleries)), [len(g) for _, g in galleries]),
        "gblack": np.array([c == "B" for c in gallery_colors]),
        "qblack": np.array([c == "B" for c in query_colors]),
        "qidx": np.repeat(np.arange(len(question_sgfs)), [len(x) for x in question_sgfs]),
        "qids": meta["question_id"].to_numpy().astype(str),
        "nq": meta["num_games"].to_numpy(),
    }
    if limit:  # smoke test only: the layout no longer matches G/Q
        gallery, gallery_colors = gallery[:limit], gallery_colors[:limit]
        queries, query_colors = queries[:limit], query_colors[:limit]
    return layout, (gallery, gallery_colors), (queries, query_colors)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", nargs="+", type=Path, required=True)
    ap.add_argument("--name", nargs="+", required=True, help="one output prefix per checkpoint")
    ap.add_argument("--sets", nargs="+", default=["pub2", "priv2"], choices=sorted(SETS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: embed only the first N games")
    args = ap.parse_args()
    if len(args.checkpoint) != len(args.name):
        ap.error("--checkpoint and --name need the same number of entries")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    models = {n: load_checkpoint(p, device) for n, p in zip(args.name, args.checkpoint)}
    for set_name in args.sets:
        layout, gallery, queries = load_set(set_name, args.limit)
        for name, model in models.items():
            start = time.time()
            embeddings = {
                key: GameBatch.from_sgfs(sgfs, colors, model.exact_features, model.max_moves).embed(
                    model, batch_size=256
                )
                for key, (sgfs, colors) in (("G", gallery), ("Q", queries))
            }
            path = args.out / f"{name}_{set_name}.npz"
            np.savez(path, **layout, **embeddings)
            print(
                f"{name} {set_name}: G{embeddings['G'].shape} Q{embeddings['Q'].shape} "
                f"-> {path} ({time.time() - start:.0f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
