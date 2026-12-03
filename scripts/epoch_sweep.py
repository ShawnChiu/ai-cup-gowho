"""Score every epoch's checkpoint across the gallery/query-size knobs.

`cnn-eval` answers "how good is this checkpoint"; this answers "when did it stop
improving", which is the question that decides whether the next run needs more
epochs or a different model. It sweeps four knobs at once:

    epoch 1..10  x  eval set (gallery size)  x  query games {5, 10, 15, 20}  x  Top-{1,5}, loss

and writes one tidy row per (epoch, eval set, query size) to a CSV. The loss is
`gowho.evaluate.retrieval_loss` on unseen candidates; plot it with
scripts/plot_sweep.py.

Two things make the sweep affordable. First, the knobs are all *downstream* of
the embeddings, so a checkpoint is encoded once and every cell is re-sliced from
the same vectors. Second, `make-eval` draws the gallery by shuffling each
player's games and taking a prefix, so every smaller gallery is exactly the first
N rows of the largest one -- the script asserts this rather than assuming it --
and every prototype comes out of a single encode of that gallery. The question sets
do differ between eval sets (the leftover query pool grows as the gallery
shrinks), so each is encoded separately.

With the default three sets that is ~42,000 game encodes per checkpoint (a
12,000-game g30 gallery plus 10,000 question games per set), a few minutes on a
GPU; each extra set adds only its questions. Results are flushed
after every checkpoint, so an interrupted sweep keeps what it finished.

    python scripts/epoch_sweep.py --run runs/cnn_10ep
    python scripts/epoch_sweep.py --run runs/cnn_10ep --eval-dirs data/interim/local_eval \
        data/interim/local_eval_g30 data/interim/local_eval_g10 data/interim/local_eval_g1

Besides the tidy CSV, every epoch logs the official score as a colour x
query-size table (`gowho.evaluate.score_table`: black / white / mixed
questions x 1 / 2 / 3 / 5 games) and appends it to `<out>_colour.csv`, because
on the added set white and one-game questions carry most of the loss and the
headline hides which cell an epoch moved.

By default the scores are cosines to mean prototypes, which ranks checkpoints
but is not what is submitted. `--rule` scores with a `gowho.scoring` rule
instead -- `--rule` alone is the submission's colour/hub rule, and any
`score_lab.py` tokens can follow (`--rule krecip_k=5`) -- so the score column
is the one the leaderboard would see. The loss column always comes from the
mean-prototype cosines, so it stays comparable across rules.

    python scripts/epoch_sweep.py --run runs/handicap_split2 --rule --ply-samples 4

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

from gowho.evaluate import colour_group, retrieval_loss, score_table, top_k_accuracy
from gowho.localeval import LocalEvalSet, load_questions
from gowho.models.inference import encode_sgfs, group_means, load_checkpoint, normalize
from gowho.scoring import ScoringInputs, describe_rules, parse_rule_tokens, score_by_size
from gowho.sgf import parse_handicap
from gowho.utils.device import resolve_device
from gowho.utils.logging import get_logger, setup_logging

# The second official test set (10-game mixed-colour galleries, 1-5 game
# questions) is where models still differ; the first sits near 99%. Runs trained
# on the first split (configs/local_eval_v1.yaml) must pass their own
# data/interim/local_eval_* sets instead -- these candidates are in their train set.
DEFAULT_EVAL_DIRS = [Path("data/interim/v2/eval_v2_big")]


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


def load_galleries(eval_dirs: list[Path], split: str) -> dict[Path, tuple]:
    """``load_gallery`` for each eval set, keyed by its directory."""
    names = [eval_dir.name for eval_dir in eval_dirs]
    if len(set(names)) != len(names):
        raise SystemExit(f"eval sets need distinct directory names, got {names}")
    return {eval_dir: load_gallery(eval_dir, split) for eval_dir in eval_dirs}


def shared_source(galleries: dict[Path, tuple]) -> Path:
    """The eval set with the largest gallery, checked to contain every other one.

    The whole point of encoding once: every smaller gallery must be a prefix of the largest.
    """
    source = max(galleries, key=lambda eval_dir: galleries[eval_dir][3])
    ids_full, gallery_sgfs, _, size_full = galleries[source]
    for eval_dir, (ids, sgfs, _, size) in galleries.items():
        if not np.array_equal(ids_full, ids):
            raise SystemExit(f"{eval_dir} and {source} hold different candidates")
        prefix = [
            sgf
            for start in range(0, len(gallery_sgfs), size_full)
            for sgf in gallery_sgfs[start : start + size]
        ]
        if prefix != sgfs:
            raise SystemExit(
                f"{eval_dir} is not a prefix of {source}; rebuild both with the same seed, or encode them separately"
            )
    return source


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


def hd_tags(sgfs: list[str]) -> np.ndarray:
    values = [parse_handicap(s) for s in sgfs]
    return np.array([-1 if v is None else v for v in values], dtype=np.int8)


def colour_groups(colors: list[str], counts: np.ndarray) -> np.ndarray:
    """``black``/``white``/``mixed`` per question from the flat per-game colours."""
    ends = np.cumsum(counts)
    return np.array([colour_group(colors[e - n : e]) for e, n in zip(ends, counts)])


def rule_inputs(
    gallery: np.ndarray,
    gallery_colors: np.ndarray,
    gallery_hd: np.ndarray,
    size: int,
    query_games: np.ndarray,
    colors: list[str],
    query_hd: np.ndarray,
    counts: np.ndarray,
) -> ScoringInputs:
    """The first ``size`` games of every gallery plus one question set, per game."""
    n_candidates, _, dim = gallery.shape
    return ScoringInputs(
        gallery=gallery[:, :size].reshape(-1, dim),
        owner=np.repeat(np.arange(n_candidates), size),
        gallery_black=(gallery_colors[:, :size] == "B").reshape(-1),
        queries=query_games,
        question=np.repeat(np.arange(len(counts)), counts),
        query_black=np.array([c == "B" for c in colors]),
        n_candidates=n_candidates,
        gallery_hd=gallery_hd[:, :size].reshape(-1),
        query_hd=query_hd,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/cnn_10ep"))
    parser.add_argument(
        "--eval-dirs",
        type=Path,
        nargs="+",
        default=DEFAULT_EVAL_DIRS,
        help="eval sets to score; the largest gallery is encoded, the rest must be its prefixes",
    )
    parser.add_argument("--split", default="val")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ply-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--epochs", type=int, nargs="+", default=None, help="only sweep these epochs"
    )
    parser.add_argument(
        "--rule",
        nargs="*",
        default=None,
        metavar="KEY=VALUE",
        help="score with a gowho.scoring rule (alone = the submission's colour/hub rule)",
    )
    parser.add_argument("--stratified", action="store_true", help="stratified ply draws")
    args = parser.parse_args()

    setup_logging("INFO")
    log = get_logger()
    out_path = args.out or args.run / f"epoch_sweep_{args.split}.csv"
    colour_path = out_path.with_name(f"{out_path.stem}_colour.csv")
    device = resolve_device("auto")

    galleries = load_galleries(args.eval_dirs, args.split)
    ids_full, gallery_sgfs, gallery_colors, size_full = galleries[shared_source(galleries)]

    gallery_sizes = {eval_dir.name: galleries[eval_dir][3] for eval_dir in args.eval_dirs}
    queries = {eval_dir.name: load_query(eval_dir, args.split) for eval_dir in args.eval_dirs}
    groups = {name: colour_groups(q[2], q[3]) for name, q in queries.items()}
    rules = None
    if args.rule is not None:
        sizes = sorted({int(s) for q in queries.values() for s in np.unique(q[3])})
        try:
            rules = parse_rule_tokens(args.rule, sizes)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if any(r.backend != "none" for r in rules.values()):
            raise SystemExit("epoch_sweep has no background embeddings; drop backend=")
        log.info("scoring rule: %s", describe_rules(rules))
        gallery_colors_grid = np.array(gallery_colors).reshape(len(ids_full), size_full)
        gallery_hd_grid = hd_tags(gallery_sgfs).reshape(len(ids_full), size_full)
        query_hd = {name: hd_tags(q[1]) for name, q in queries.items()}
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
    colour_rows: list[dict] = []
    for epoch, step, path in checkpoints:
        started = time.time()
        model, spec = load_checkpoint(path, device)
        encode_kwargs = {
            "spec": spec,
            "device": device,
            "batch_size": args.batch_size,
            "samples": args.ply_samples,
            "seed": args.seed,
            "stratified": args.stratified,
        }

        gallery = encode_sgfs(model, gallery_sgfs, colors=gallery_colors, **encode_kwargs)
        gallery = gallery.reshape(len(ids_full), size_full, -1)
        prototypes = {
            size: normalize(gallery[:, :size].mean(axis=1)) for size in set(gallery_sizes.values())
        }

        for name, (meta, sgfs, colors, counts) in queries.items():
            gallery_size = gallery_sizes[name]
            query_games = encode_sgfs(model, sgfs, colors=colors, **encode_kwargs)
            embeddings = group_means(query_games, counts)
            cosines = embeddings @ prototypes[gallery_size].T
            sizes = meta["num_games"].to_numpy()
            truth = meta["truth"].to_numpy()
            loss = retrieval_loss(cosines, ids_full, truth, model.identity_head.scale)
            scores = cosines
            if rules is not None:
                inputs = rule_inputs(
                    gallery,
                    gallery_colors_grid,
                    gallery_hd_grid,
                    gallery_size,
                    query_games,
                    colors,
                    query_hd[name],
                    counts,
                )
                scores = score_by_size([inputs], counts, rules)
            result = top_k_accuracy(scores, ids_full, truth, query_sizes=sizes, loss=loss)
            table = score_table(scores, ids_full, truth, sizes, groups[name])
            log.info(
                "epoch %d %s official score by colour x query games:\n%s",
                epoch,
                name,
                table.round(4).to_string(na_rep="-"),
            )
            counts_table = pd.crosstab(groups[name], sizes)
            for group, row in table.iterrows():
                for column, value in row.items():
                    if np.isnan(value):
                        continue
                    if group == "all" and column == "all":
                        n = len(sizes)
                    elif group == "all":
                        n = int((sizes == int(column)).sum())
                    elif column == "all":
                        n = int(counts_table.loc[group].sum())
                    else:
                        n = int(counts_table.loc[group, int(column)])
                    colour_rows.append(
                        {
                            "epoch": epoch,
                            "step": step,
                            "eval_set": name,
                            "colour": group,
                            "query_games": column,
                            "score": value,
                            "n": n,
                        }
                    )
            for query_size, cell in sorted(result.by_query_size.items()):
                rows.append(
                    {
                        "epoch": epoch,
                        "step": step,
                        "eval_set": name,
                        "gallery": gallery_size,
                        "query_games": query_size,
                        "top1": cell["top1"],
                        "top5": cell["top5"],
                        "score": cell["score"],
                        "loss": cell["loss"],
                        "n": int(cell["n"]),
                    }
                )
            log.info("epoch %d %s (gallery %d): %s", epoch, name, gallery_size, result)

        pd.DataFrame(rows).to_csv(out_path, index=False)
        pd.DataFrame(colour_rows).to_csv(colour_path, index=False)
        log.info(
            "epoch %d (step %d) done in %.1f min -> %s",
            epoch,
            step,
            (time.time() - started) / 60,
            out_path,
        )

    log.info("wrote %d rows to %s", len(rows), out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
