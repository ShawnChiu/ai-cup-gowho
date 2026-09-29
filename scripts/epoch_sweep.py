"""Score every epoch's checkpoint across the gallery/query-size knobs.

`cnn-eval` answers "how good is this checkpoint"; this answers "when did it stop
improving", which is the question that decides whether the next run needs more
epochs or a different model. It sweeps four knobs at once:

    epoch 1..10  x  gallery {30, 100}  x  query games {5, 10, 15, 20}  x  Top-{1,5}

and writes one tidy row per (epoch, gallery, query size) to a CSV.

Two things make the sweep affordable. First, the knobs are all *downstream* of
the embeddings, so a checkpoint is encoded once and every cell is re-sliced from
the same vectors. Second, `make-eval` draws the gallery by shuffling each
player's games and taking a prefix, so the gallery-30 pool is exactly the first
30 rows of the gallery-100 pool -- the script asserts this rather than assuming
it -- and both prototypes come out of a single 40,000-game encode. The question
sets do differ between the two (the leftover query pool is larger at gallery 30),
so those are encoded separately.

Per checkpoint that is ~50,000 game encodes, a few minutes on a GPU. Results are
flushed after every checkpoint, so an interrupted sweep keeps what it finished.

    python scripts/epoch_sweep.py --run runs/cnn_10ep

Checkpoints land every `checkpoint_every_steps`, which does not divide evenly
into an epoch, so each epoch is represented by the nearest saved step -- under 2%
of an epoch away in this run. The `step` column records what was actually loaded.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gowho.evaluate import top_k_accuracy
from gowho.localeval import LocalEvalSet, load_questions
from gowho.models.inference import encode_sgfs, load_checkpoint
from gowho.utils.device import resolve_device
from gowho.utils.logging import get_logger, setup_logging

DEFAULT_GALLERY_FULL = 100
DEFAULT_GALLERY_SMALL = 30


def epoch_boundaries(log_path: Path) -> dict[int, int]:
    """Last step logged under each epoch, read back from the training log."""
    pattern = re.compile(r"epoch=(\d+) step=(\d+)")
    ends: dict[int, int] = {}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.search(line)
        if match:
            ends[int(match.group(1))] = int(match.group(2))
    return ends


def pick_checkpoints(run_dir: Path) -> list[tuple[int, int, Path]]:
    """``(epoch, step, path)`` for the checkpoint nearest each epoch boundary."""
    ends = epoch_boundaries(run_dir / "train.log")
    if not ends:
        raise SystemExit(f"no 'epoch=N step=M' lines in {run_dir / 'train.log'}")
    saved = {
        int(re.search(r"(\d+)", path.stem).group(1)): path
        for path in (run_dir / "checkpoints").glob("step_*.pt")
    }
    final = run_dir / "final.pt"
    if final.exists():
        # The last epoch ends mid-interval, so its exact weights only exist here.
        # mmap leaves the tensors (weights plus AdamW moments) on disk: only the
        # step is needed now, and load_checkpoint reads the weights later.
        step = torch.load(final, map_location="cpu", weights_only=True, mmap=True)["step"]
        saved[int(step)] = final
    if not saved:
        raise SystemExit(f"no checkpoints under {run_dir}")

    picked = []
    for epoch in sorted(ends):
        step = min(saved, key=lambda s: abs(s - ends[epoch]))
        picked.append((epoch, step, saved[step]))
    return picked


def load_gallery(eval_dir: Path, split: str) -> tuple[np.ndarray, list[str], list[str], int]:
    """Candidate ids plus the flat game list backing them, grouped by player."""
    candidates = pd.read_csv(LocalEvalSet.at(eval_dir, split).candidates_csv)
    galleries = list(candidates.groupby("player_id", sort=True))
    sizes = {len(gallery) for _, gallery in galleries}
    if len(sizes) != 1:
        raise SystemExit(f"{eval_dir} has ragged galleries: {sorted(sizes)}")
    ids = np.array([player_id for player_id, _ in galleries])
    sgfs = [sgf for _, gallery in galleries for sgf in gallery["sgf_content"]]
    colors = [color for _, gallery in galleries for color in gallery["color"]]
    return ids, sgfs, colors, sizes.pop()


def load_query(eval_dir: Path, split: str) -> tuple[pd.DataFrame, list[str], list[str], np.ndarray]:
    """Question metadata plus the flat game list, with per-question game counts."""
    paths = LocalEvalSet.at(eval_dir, split)
    meta, question_sgfs, question_colors = load_questions(paths.questions_csv)
    answers = pd.read_csv(paths.answers_csv)
    truth = answers.set_index("question_id").loc[meta["question_id"], "player_id"].to_numpy()
    meta = meta.assign(truth=truth)
    sgfs = [sgf for games in question_sgfs for sgf in games]
    colors = [color for games in question_colors for color in games]
    return meta, sgfs, colors, np.array([len(games) for games in question_sgfs])


def normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True).clip(min=1e-12)


def group_means(embeddings: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Mean of each consecutive run of ``counts[i]`` rows, then re-normalized."""
    bounds = np.concatenate([[0], np.cumsum(counts)])
    if bounds[-1] != len(embeddings):
        raise ValueError(f"{len(embeddings)} embeddings do not split into {counts.sum()}")
    return normalize(np.stack([embeddings[a:b].mean(axis=0) for a, b in zip(bounds, bounds[1:])]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/cnn_10ep"))
    parser.add_argument("--eval-dir", type=Path, default=Path("data/interim/local_eval"))
    parser.add_argument("--eval-dir-small", type=Path, default=Path("data/interim/local_eval_g30"))
    parser.add_argument("--gallery-full", type=int, default=DEFAULT_GALLERY_FULL)
    parser.add_argument("--gallery-small", type=int, default=DEFAULT_GALLERY_SMALL)
    parser.add_argument("--split", default="val")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ply-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, nargs="+", default=None, help="only sweep these epochs")
    args = parser.parse_args()

    setup_logging("INFO")
    log = get_logger()
    out_path = args.out or args.run / f"epoch_sweep_{args.split}.csv"
    device = resolve_device("auto")

    GALLERY_FULL = args.gallery_full
    GALLERY_SMALL = args.gallery_small

    ids_full, gallery_sgfs, gallery_colors, size_full = load_gallery(args.eval_dir, args.split)
    ids_small, small_sgfs, _, size_small = load_gallery(args.eval_dir_small, args.split)
    if size_full != GALLERY_FULL or size_small != GALLERY_SMALL:
        raise SystemExit(f"expected galleries of {GALLERY_FULL}/{GALLERY_SMALL}, got {size_full}/{size_small}")
    if not np.array_equal(ids_full, ids_small):
        raise SystemExit("the two eval sets hold different candidates")
    # The whole point of encoding once: gallery 30 must be a prefix of gallery 100.
    prefix = [sgf for start in range(0, len(gallery_sgfs), size_full) for sgf in gallery_sgfs[start : start + size_small]]
    if prefix != small_sgfs:
        raise SystemExit(
            f"{args.eval_dir_small} is not a prefix of {args.eval_dir}; "
            "rebuild both with the same seed, or encode them separately"
        )

    queries = {
        GALLERY_FULL: load_query(args.eval_dir, args.split),
        GALLERY_SMALL: load_query(args.eval_dir_small, args.split),
    }
    checkpoints = pick_checkpoints(args.run)
    if args.epochs:
        checkpoints = [c for c in checkpoints if c[0] in set(args.epochs)]
    log.info(
        "%d checkpoints x (%d gallery + %d query games)",
        len(checkpoints),
        len(gallery_sgfs),
        sum(len(sgfs) for _, sgfs, _, _ in queries.values()),
    )

    rows: list[dict] = []
    for epoch, step, path in checkpoints:
        started = time.time()
        model, spec = load_checkpoint(path, device)
        encode_kwargs = {
            "spec": spec,
            "device": device,
            "batch_size": args.batch_size,
            "samples": args.ply_samples,
            "seed": args.seed,
        }

        gallery = encode_sgfs(model, gallery_sgfs, colors=gallery_colors, **encode_kwargs)
        gallery = gallery.reshape(len(ids_full), size_full, -1)
        prototypes = {
            GALLERY_FULL: normalize(gallery.mean(axis=1)),
            GALLERY_SMALL: normalize(gallery[:, :size_small].mean(axis=1)),
        }

        for gallery_size, (meta, sgfs, colors, counts) in queries.items():
            embeddings = group_means(encode_sgfs(model, sgfs, colors=colors, **encode_kwargs), counts)
            scores = embeddings @ prototypes[gallery_size].T
            sizes = meta["num_games"].to_numpy()
            result = top_k_accuracy(scores, ids_full, meta["truth"].to_numpy(), query_sizes=sizes)
            for query_size, cell in sorted(result.by_query_size.items()):
                rows.append(
                    {
                        "epoch": epoch,
                        "step": step,
                        "gallery": gallery_size,
                        "query_games": query_size,
                        "top1": cell["top1"],
                        "top5": cell["top5"],
                        "score": cell["score"],
                        "n": int(cell["n"]),
                    }
                )
            log.info("epoch %d gallery %d: %s", epoch, gallery_size, result)

        pd.DataFrame(rows).to_csv(out_path, index=False)
        log.info("epoch %d (step %d) done in %.1f min -> %s", epoch, step, (time.time() - started) / 60, out_path)

    log.info("wrote %d rows to %s", len(rows), out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
