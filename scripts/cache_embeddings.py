"""Encode a mock evaluation set once and save every game's embeddings.

Scoring experiments (``scripts/score_lab.py``) then run in seconds on the saved
vectors instead of re-encoding thousands of games per try, which is what makes
them practical on a CPU. Each ply draw is kept separately, so the lab can
compare 1..``--draws`` draws without encoding again.

    python scripts/cache_embeddings.py \\
        --checkpoint runs/handicap_split2/checkpoints/step_00724040.pt \\
        --eval-dir data/interim/v2/eval_v2_big --draws 4 --stratified \\
        --out data/interim/v2/cache/split2_ep20_val.npz

``--limit-candidates N`` keeps the first N candidates and only the questions
they answer: a quick run to check the pipeline and time the encoder before
committing to the whole set.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gowho.localeval import LocalEvalSet, load_questions
from gowho.models.inference import encode_sgfs, load_checkpoint
from gowho.sgf import parse_handicap
from gowho.utils.device import resolve_device
from gowho.utils.logging import get_logger, setup_logging


def _hd(sgfs: list[str]) -> np.ndarray:
    values = [parse_handicap(s) for s in sgfs]
    return np.array([-1 if v is None else v for v in values], dtype=np.int8)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, default=Path("data/interim/v2/eval_v2_big"))
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--draws", type=int, default=4, help="ply draws kept per game")
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="draws walk through each game's plies without repeats (gowho.features)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit-candidates", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    setup_logging("INFO")
    log = get_logger()

    paths = LocalEvalSet.at(args.eval_dir, args.split)
    candidates = pd.read_csv(paths.candidates_csv)
    meta, question_sgfs, question_colors = load_questions(paths.questions_csv)
    answers = pd.read_csv(paths.answers_csv).set_index("question_id")["player_id"]
    truth = answers.loc[meta["question_id"]].to_numpy()

    candidate_ids = np.array(sorted(candidates["player_id"].unique()))
    if args.limit_candidates:
        candidate_ids = candidate_ids[: args.limit_candidates]
        keep = np.isin(truth, candidate_ids)
        meta = meta[keep].reset_index(drop=True)
        question_sgfs = [q for q, k in zip(question_sgfs, keep) if k]
        question_colors = [q for q, k in zip(question_colors, keep) if k]
        truth = truth[keep]
        candidates = candidates[candidates["player_id"].isin(candidate_ids)]
    candidates = candidates.sort_values("player_id", kind="stable")
    column = {pid: i for i, pid in enumerate(candidate_ids)}

    gallery_sgfs = candidates["sgf_content"].tolist()
    gallery_colors = candidates["color"].tolist()
    flat_sgfs = [s for q in question_sgfs for s in q]
    flat_colors = [c for q in question_colors for c in q]
    n_games = len(gallery_sgfs) + len(flat_sgfs)
    log.info(
        "%d candidates (%d games), %d questions (%d games), %d draws each%s",
        len(candidate_ids),
        len(gallery_sgfs),
        len(meta),
        len(flat_sgfs),
        args.draws,
        " (stratified)" if args.stratified else "",
    )

    device = resolve_device(args.device)
    torch.set_grad_enabled(False)
    model, spec = load_checkpoint(args.checkpoint, device)
    started = time.perf_counter()
    done = [0]

    def progress(offset: int):
        last = [0.0]

        def report(encoded: int) -> None:
            now = time.perf_counter()
            if now - last[0] >= 30 or offset + encoded == n_games:
                last[0] = now
                rate = (offset + encoded) / max(now - started, 1e-9)
                left = (n_games - offset - encoded) / max(rate, 1e-9)
                log.info(
                    "%d/%d games, %.1f games/s, ~%.0f min left",
                    offset + encoded,
                    n_games,
                    rate,
                    left / 60,
                )
            done[0] = offset + encoded

        return report

    kwargs = {
        "spec": spec,
        "device": device,
        "batch_size": args.batch_size,
        "samples": args.draws,
        "seed": args.seed,
        "stratified": args.stratified,
        "return_draws": True,
    }
    gallery = encode_sgfs(
        model, gallery_sgfs, colors=gallery_colors, progress=progress(0), **kwargs
    )
    queries = encode_sgfs(
        model, flat_sgfs, colors=flat_colors, progress=progress(len(gallery_sgfs)), **kwargs
    )
    elapsed = time.perf_counter() - started

    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts = [len(q) for q in question_sgfs]
    np.savez_compressed(
        args.out,
        gallery=gallery.astype(np.float16),
        gallery_owner=np.array([column[p] for p in candidates["player_id"]], dtype=np.int32),
        gallery_black=np.array([c == "B" for c in gallery_colors]),
        gallery_hd=_hd(gallery_sgfs),
        queries=queries.astype(np.float16),
        query_question=np.repeat(np.arange(len(counts)), counts).astype(np.int32),
        query_black=np.array([c == "B" for c in flat_colors]),
        query_hd=_hd(flat_sgfs),
        question_ids=meta["question_id"].to_numpy().astype(str),
        num_games=np.array(counts, dtype=np.int32),
        truth=np.array([column[p] for p in truth], dtype=np.int32),
        candidate_ids=candidate_ids.astype(str),
        info=np.array(
            [
                f"checkpoint={args.checkpoint}",
                f"eval_dir={args.eval_dir}",
                f"split={args.split}",
                f"draws={args.draws}",
                f"stratified={args.stratified}",
                f"seed={args.seed}",
            ]
        ),
    )
    log.info(
        "encoded %d games x %d draws in %.1f min (%.1f games/s) -> %s",
        n_games,
        args.draws,
        elapsed / 60,
        n_games / elapsed,
        args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
