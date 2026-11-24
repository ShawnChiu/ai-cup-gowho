"""Command line entry point.

All real work is reachable as ``python -m gowho.cli <command> --config <yaml>``
so every machine runs exactly the same commands regardless of platform;
the Makefile is only a local convenience wrapper.

The ``if __name__ == "__main__"`` guard at the bottom is load-bearing: Windows
spawns DataLoader workers rather than forking, and every worker re-imports the
entry module.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import META_FILE, RANKS, GameStore, build_store
from .evaluate import accuracy_by_group, retrieval_loss, top_k_accuracy
from .localeval import LocalEvalSet, build_local_eval, load_questions
from .splits import build_splits, load_splits, players_in
from .utils.config import load_config
from .utils.logging import get_logger, setup_logging
from .utils.paths import resolve
from .utils.seed import seed_everything


def cmd_build_dataset(cfg) -> None:
    """Pack the raw CSVs into the memmap store."""
    raw_dir = cfg.get_path("data.raw_dir")
    csv_paths = sorted(raw_dir.glob("train_*.csv"))
    if not csv_paths:
        raise SystemExit(f"no train_*.csv under {raw_dir}; run scripts/prepare_data.sh first")

    store = build_store(
        csv_paths,
        out_dir=cfg.get_path("data.store_dir"),
        chunk_size=cfg.dotted("data.chunk_size", 20_000),
        limit_per_file=cfg.dotted("data.limit_per_file", None),
    )
    log = get_logger()
    # meta["rank"], not meta.rank -- the latter is DataFrame.rank.
    log.info(
        "games=%d players=%d ranks=%d",
        len(store),
        store.n_players,
        store.meta["rank"].nunique(),
    )


def cmd_build_external(cfg) -> None:
    """Pack external Fox games into a store of extra training identities.

    Nicknames that also appear in the competition's val/test split or the
    official test files are dropped, so ``external.tests_dir`` is required;
    set it to null only for a dry run.
    """
    import json

    from .external import build_external_store

    sources = [resolve(path) for path in cfg.dotted("external.sources")]
    missing = [str(path) for path in sources if not path.exists()]
    if missing:
        raise SystemExit(
            f"external.sources not found: {missing}; download them first (docs/commands.md)"
        )
    tests_dir = None
    if cfg.dotted("external.tests_dir", None) is not None:
        tests_dir = cfg.get_path("external.tests_dir")
        if not tests_dir.is_dir():
            raise SystemExit(
                f"{tests_dir} missing; external.tests_dir must hold the official test CSVs"
            )
    report = build_external_store(
        sources,
        cfg.get_path("external.out_dir"),
        competition=GameStore.open(cfg.get_path("data.store_dir")),
        splits=load_splits(cfg.get_path("split.path")),
        tests_dir=tests_dir,
        min_moves=cfg.dotted("external.min_moves", 100),
        min_games=cfg.dotted("external.min_games", 20),
        max_games_per_player=cfg.dotted("external.max_games_per_player", 300),
        max_players=cfg.dotted("external.max_players", None),
        min_intact_chars=cfg.dotted("external.min_intact_chars", 2),
        match_moves=cfg.dotted("external.match_moves", 60),
        seed=cfg.dotted("external.seed", 0),
        sevenzip=cfg.dotted("external.sevenzip", "7z"),
        id_prefix=cfg.dotted("external.id_prefix", "fox"),
        exclude_names=cfg.dotted("external.exclude_names", None),
        min_rank=cfg.dotted("external.min_rank", None),
    )
    get_logger().info("build report:\n%s", json.dumps(report, ensure_ascii=False, indent=2))


def cmd_make_splits(cfg) -> None:
    """Assign every player to train/val/test, stratified on candidate eligibility.

    With ``split.n_heavy`` set the candidates come in two tiers and their counts
    and thresholds are read from ``split.*``; without it the single-tier layout
    derives them from the ``eval.*`` settings, as it always has.
    """
    store = GameStore.open(cfg.get_path("data.store_dir"))
    common = {
        "out_path": cfg.get_path("split.path"),
        "ratios": tuple(cfg.dotted("split.ratios", [8, 1, 1])),
        "seed": cfg.dotted("split.seed", 0),
        "return_fill_to_train": cfg.dotted("split.return_fill_to_train", False),
    }
    n_heavy = cfg.dotted("split.n_heavy", None)
    if n_heavy is None:
        build_splits(
            store,
            n_candidates=cfg.dotted("eval.n_candidates", 400),
            min_candidate_games=(
                cfg.dotted("eval.gallery_size", 100) + max(cfg.dotted("eval.query_sizes", [20]))
            ),
            black_only=cfg.dotted("eval.black_only", True),
            **common,
        )
        return
    build_splits(
        store,
        n_candidates=cfg.dotted("split.n_candidates", 600),
        min_candidate_games=cfg.dotted("split.min_candidate_games", 15),
        n_heavy=n_heavy,
        min_heavy_black_games=cfg.dotted("split.min_heavy_black_games", 120),
        require_both_colors=cfg.dotted("split.require_both_colors", True),
        **common,
    )


def cmd_make_eval(cfg) -> None:
    """Build the mock candidate pools and questions for val and test.

    ``eval.candidates`` picks the pool: ``all`` candidates of the split, or only
    its ``heavy`` tier (the first official test set needs 120 black games each).
    ``eval.max_handicap`` leaves out games above that ``HD[n]``, as the official
    sets have none past ``HD[1]``.
    """
    store = GameStore.open(cfg.get_path("data.store_dir"))
    splits = load_splits(cfg.get_path("split.path"))
    which = cfg.dotted("eval.candidates", "all")
    if which not in {"all", "heavy"}:
        raise SystemExit(f"eval.candidates must be 'all' or 'heavy', got {which!r}")

    for split in ("val", "test"):
        build_local_eval(
            store,
            out_dir=cfg.get_path("eval.out_dir"),
            candidate_players=players_in(
                splits, split, candidates_only=True, heavy_only=which == "heavy"
            ),
            split=split,
            gallery_size=cfg.dotted("eval.gallery_size"),
            query_sizes=tuple(cfg.dotted("eval.query_sizes")),
            questions_per_size=cfg.dotted("eval.questions_per_size"),
            black_only=cfg.dotted("eval.black_only", True),
            unique_answers=cfg.dotted("eval.unique_answers", False),
            seed=cfg.dotted("eval.seed", 0) + (0 if split == "val" else 1),
            max_handicap=cfg.dotted("eval.max_handicap", None),
        )


def _run_ngram(cfg, log) -> tuple[object, np.ndarray, np.ndarray, np.ndarray, str]:
    """Fit the n-gram baseline on the local eval set and score its questions.

    Shared by :func:`cmd_ngram` and :func:`cmd_rank_eval` so the two commands
    cannot drift apart; both report the same all-ranks headline.

    Returns the fitted matcher, the score matrix, the true ``player_id`` per
    question, the per-question query size, and the split that was used.
    """
    from .baselines.ngram import OpeningNgramMatcher
    from .matching import csls

    split = cfg.dotted("eval.run_on", "val")
    paths = LocalEvalSet.at(cfg.get_path("eval.out_dir"), split)
    if not paths.candidates_csv.exists():
        raise SystemExit(f"{paths.candidates_csv} missing; run `make eval-split` first")

    candidates = pd.read_csv(paths.candidates_csv)
    groups = list(candidates.groupby("player_id", sort=True))
    by_player = {pid: group["sgf_content"].tolist() for pid, group in groups}
    colors_by_player = {pid: group["color"].tolist() for pid, group in groups}
    log.info("fitting on %d candidates", len(by_player))

    matcher = OpeningNgramMatcher(
        n_opening=cfg.dotted("ngram.n_opening", 30),
        orders=tuple(cfg.dotted("ngram.orders", [1, 2, 3])),
        min_df=cfg.dotted("ngram.min_df", 2),
        sublinear_tf=cfg.dotted("ngram.sublinear_tf", True),
        own_moves=cfg.dotted("ngram.own_moves", False),
    ).fit(by_player, colors_by_player)

    meta, question_sgfs, question_colors = load_questions(paths.questions_csv)
    scores = matcher.score(
        question_sgfs,
        query_aggregation=cfg.dotted("ngram.query_aggregation", "mean"),
        question_colors=question_colors,
    )
    if cfg.dotted("ngram.csls", False):
        scores = csls(scores, k=cfg.dotted("ngram.csls_k", 10))

    answers = pd.read_csv(paths.answers_csv)
    truth = answers.set_index("question_id").loc[meta["question_id"], "player_id"].to_numpy()
    return matcher, scores, truth, meta["num_games"].to_numpy(), split


def _eval_set_digest(paths: LocalEvalSet) -> str:
    """Fingerprint the candidate pool and questions a score matrix belongs to.

    Question ids restart at ``q_000000`` in every eval set and the candidates of
    one split do not change with gallery size, so ids alone cannot tell a
    ``local_eval_g10`` matrix from a ``local_eval`` one of the same shape.
    """
    digest = hashlib.sha256()
    for path in (paths.candidates_csv, paths.questions_csv):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _save_ngram_scores(
    output: Path, scores: np.ndarray, candidate_ids: np.ndarray, paths: LocalEvalSet
) -> None:
    """Save n-gram scores with the row and column ids they were computed for."""
    question_ids = pd.read_csv(paths.questions_csv, usecols=["question_id"])["question_id"]
    output.parent.mkdir(parents=True, exist_ok=True)
    # a file handle keeps np.savez from appending .npz to the configured path
    with open(output, "wb") as handle:
        np.savez(
            handle,
            scores=scores,
            question_ids=question_ids.to_numpy(dtype=str),
            candidate_ids=np.asarray(candidate_ids, dtype=str),
            eval_digest=np.array(_eval_set_digest(paths)),
        )


def _load_ngram_scores(path: Path, paths: LocalEvalSet, question_ids, candidate_ids) -> np.ndarray:
    """Load scores saved by ``ngram``, refusing ones from a different eval set."""
    rerun = "rerun ngram with the same eval.out_dir and eval.run_on as this cnn-eval"
    saved = np.load(path)
    if not isinstance(saved, np.lib.npyio.NpzFile):
        raise SystemExit(f"{path} is a bare score matrix without ids; {rerun}")
    with saved:
        missing = {"scores", "question_ids", "candidate_ids", "eval_digest"} - set(saved.files)
        if missing:
            raise SystemExit(f"{path} lacks {sorted(missing)}; {rerun}")
        if str(saved["eval_digest"]) != _eval_set_digest(paths):
            raise SystemExit(f"{path} was scored on a different eval set; {rerun}")
        if not np.array_equal(saved["question_ids"], np.asarray(question_ids, dtype=str)):
            raise SystemExit(f"{path} rows are not this run's questions in order; {rerun}")
        if not np.array_equal(saved["candidate_ids"], np.asarray(candidate_ids, dtype=str)):
            raise SystemExit(f"{path} columns are not this run's candidates in order; {rerun}")
        return saved["scores"]


def cmd_ngram(cfg) -> None:
    """Run the opening-ngram baseline against the local eval set."""
    log = get_logger()
    matcher, scores, truth, query_sizes, split = _run_ngram(cfg, log)

    score_path = cfg.dotted("ensemble.ngram_scores_path", None)
    if score_path is not None:
        output = cfg.get_path("ensemble.ngram_scores_path")
        paths = LocalEvalSet.at(cfg.get_path("eval.out_dir"), split)
        _save_ngram_scores(output, scores, matcher.candidate_ids, paths)
        log.info("saved n-gram scores to %s", output)

    result = top_k_accuracy(scores, matcher.candidate_ids, truth, query_sizes=query_sizes)
    log.info("opening n-gram baseline [%s split]\n%s", split, result)


def _ranks_of(player_rank: pd.Series, player_ids, what: str) -> np.ndarray:
    """Look up each player's rank, naming the mismatch when the store is stale."""
    missing = [pid for pid in player_ids if pid not in player_rank.index]
    if missing:
        raise SystemExit(
            f"{len(missing)} {what} are absent from the game store "
            f"(first: {missing[0]}); data.store_dir and eval.out_dir are out of "
            "sync -- rebuild the eval set with `make eval-split`"
        )
    return np.asarray([player_rank[pid] for pid in player_ids])


def cmd_rank_eval(cfg) -> None:
    """Measure identification among players of the same rank."""
    log = get_logger()
    # ranks live in the store, so check both inputs before the six-second fit
    store_dir = cfg.get_path("data.store_dir")
    if not (store_dir / META_FILE).exists():
        raise SystemExit(f"{store_dir / META_FILE} missing; run `make dataset` first")

    matcher, scores, truth, query_sizes, split = _run_ngram(cfg, log)

    store = GameStore.open(store_dir)
    player_rank = store.meta.drop_duplicates("player_id").set_index("player_id")["rank"]
    candidate_ranks = _ranks_of(player_rank, matcher.candidate_ids, "candidates")
    truth_ranks = _ranks_of(player_rank, truth, "answers")

    all_result = top_k_accuracy(scores, matcher.candidate_ids, truth, query_sizes=query_sizes)
    log.info("opening n-gram baseline [%s split, all ranks]\n%s", split, all_result)

    grouped = accuracy_by_group(
        scores,
        matcher.candidate_ids,
        truth,
        candidate_ranks,
        truth_ranks,
        query_sizes=query_sizes,
    )
    for rank in RANKS:
        if rank in grouped:
            log.info("same-rank players [%s]\n%s", rank, grouped[rank])
        else:
            log.info("same-rank players [%s]: no questions or candidates", rank)


def cmd_train(cfg) -> None:
    from .models.training import train_model

    train_model(cfg)


def cmd_moveseq_train(cfg) -> None:
    from .moveseq.training import train_moveseq

    train_moveseq(cfg)


def cmd_moveseq_eval(cfg) -> None:
    """Evaluate a move-sequence checkpoint on the mock set; optionally save its scores."""
    from .moveseq.evaluation import EvalGames
    from .moveseq.inference import load_checkpoint
    from .moveseq.training import backend_kwargs
    from .utils.device import resolve_device

    log = get_logger()
    split = cfg.dotted("eval.run_on", "val")
    paths = LocalEvalSet.at(cfg.get_path("eval.out_dir"), split)
    model = load_checkpoint(
        cfg.get_path("train.checkpoint"), resolve_device(cfg.dotted("eval.device", "auto"))
    )
    games = EvalGames.load(paths, model.exact_features, model.max_moves)
    gallery, queries = games.embed(
        model,
        batch_size=cfg.dotted("eval.embedding_batch_size", 256),
        d4_tta=cfg.dotted("eval.d4_tta", False),
    )
    scores = games.scores_of(gallery, queries, **backend_kwargs(cfg))
    log.info("move-sequence evaluation [%s split]\n%s", split, games.result(scores))
    with_opponents = bool(cfg.dotted("eval.opponent_embeddings", False))
    if with_opponents and cfg.dotted("eval.embeddings_path", None) is None:
        raise SystemExit("eval.opponent_embeddings needs eval.embeddings_path")
    if cfg.dotted("eval.embeddings_path", None) is not None:
        opponents = None
        if with_opponents:
            opponents = games.embed_opponents(
                model, batch_size=cfg.dotted("eval.embedding_batch_size", 256)
            )
        out = cfg.get_path("eval.embeddings_path")
        out.parent.mkdir(parents=True, exist_ok=True)
        games.save_embeddings(out, gallery, queries, opponents)
        log.info("per-game embeddings%s written to %s", " (with opponents)" * with_opponents, out)
    if cfg.dotted("eval.scores_path", None) is not None:
        out = cfg.get_path("eval.scores_path")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            scores=scores,
            question_ids=games.question_ids.astype(str),
            candidate_ids=games.candidate_ids.astype(str),
        )
        log.info("scores written to %s", out)


def _handicaps(sgfs, label: str) -> list[int]:
    """The HD tag of every SGF; a record without one is an error, not a guess."""
    from .sgf import parse_handicap

    values = [parse_handicap(sgf) for sgf in sgfs]
    if any(value is None for value in values):
        raise SystemExit(
            f"{label}: an SGF has no HD tag; rebuild the eval set from an HD-aware store"
        )
    return values


def cmd_cnn_eval(cfg) -> None:
    """Evaluate a trained CNN/Transformer by prototype similarity."""
    import torch

    from .models.inference import encode_sgfs, group_means, load_checkpoint, normalize
    from .models.spec import FeatureSpec
    from .utils.device import resolve_device

    log = get_logger()
    split = cfg.dotted("eval.run_on", "val")
    paths = LocalEvalSet.at(cfg.get_path("eval.out_dir"), split)
    if not paths.candidates_csv.exists():
        raise SystemExit(f"{paths.candidates_csv} missing; run `make eval-split` first")

    device = resolve_device(cfg.dotted("eval.device", "auto"))
    model, spec = load_checkpoint(cfg.get_path("train.checkpoint"), device)
    config_spec = FeatureSpec.from_config(cfg)
    if spec != config_spec:
        log.warning(
            "checkpoint was trained with %s, config says %s; following the checkpoint",
            spec,
            config_spec,
        )
    encode_kwargs = {
        "spec": spec,
        "device": device,
        "batch_size": cfg.dotted("eval.embedding_batch_size", 32),
        "samples": cfg.dotted("eval.ply_samples", 1),
        "seed": cfg.dotted("seed", 0),
        "d4_tta": cfg.dotted("eval.d4_tta", False),
    }

    def encode_games(
        label: str, sgfs: list[list[str]], colors: list[list[str]], *, raw: bool = False
    ) -> np.ndarray:
        """One embedding per game, from a single encode over every group.

        One call per group would leave a part-filled batch at the end of every
        gallery and question; flattening keeps them all full. Games are seeded
        from their own contents, so the result does not depend on the batching.
        """
        flat_sgfs = [sgf for games in sgfs for sgf in games]
        flat_colors = [color for games in colors for color in games]
        step = max(len(flat_sgfs) // 10, 1)
        logged = 0

        def progress(done: int) -> None:
            nonlocal logged
            if done - logged >= step or done == len(flat_sgfs):
                log.info("  %s: %d/%d games", label, done, len(flat_sgfs))
                logged = done

        log.info("encoding %d %s (%d games)", len(sgfs), label, len(flat_sgfs))
        return encode_sgfs(
            model, flat_sgfs, colors=flat_colors, progress=progress, raw=raw, **encode_kwargs
        )

    # Encoding the pool is 400 x 100 games x k_plies board forwards, which is
    # tens of minutes even on a GPU, so it reports progress as it goes.
    candidates = pd.read_csv(paths.candidates_csv)
    galleries = list(candidates.groupby("player_id", sort=True))
    candidate_ids = np.array([player_id for player_id, _ in galleries])
    prototypes = group_means(
        encode_games(
            "candidate galleries",
            [gallery["sgf_content"].tolist() for _, gallery in galleries],
            [gallery["color"].tolist() for _, gallery in galleries],
        ),
        [len(gallery) for _, gallery in galleries],
    )

    meta, question_sgfs, question_colors = load_questions(paths.questions_csv)
    question_counts = [len(games) for games in question_sgfs]
    raw_questions = encode_games("questions", question_sgfs, question_colors, raw=True)
    query_embeddings = group_means(normalize(raw_questions), question_counts)
    scores = cosine_scores = query_embeddings @ prototypes.T
    ensemble_path = cfg.dotted("ensemble.ngram_scores_path", None)
    if ensemble_path is not None:
        from .matching import fuse_scores

        ngram_path = cfg.get_path("ensemble.ngram_scores_path")
        if not ngram_path.exists():
            raise SystemExit(
                f"{ngram_path} missing; run ngram with "
                "--set ensemble.ngram_scores_path=<path> first"
            )
        ngram_scores = _load_ngram_scores(ngram_path, paths, meta["question_id"], candidate_ids)
        scores = fuse_scores(
            ngram_scores,
            scores,
            ngram_weight=cfg.dotted("ensemble.ngram_weight", 0.5),
            cnn_weight=cfg.dotted("ensemble.cnn_weight", 0.5),
            normalize=cfg.dotted("ensemble.normalize", True),
        )
    hd_weight = cfg.dotted("eval.hd_prior_weight", 0.0)
    if hd_weight:
        from .matching import apply_handicap_prior, handicap_log_likelihood

        loglik = handicap_log_likelihood(
            [_handicaps(games, "questions") for games in question_sgfs],
            [_handicaps(gallery["sgf_content"], "candidates") for _, gallery in galleries],
            prior_strength=cfg.dotted("eval.hd_prior_strength", 2.0),
        )
        scores = apply_handicap_prior(scores, loglik, hd_weight)
    if cfg.dotted("eval.rank_filter", False):
        from .matching import filter_by_rank

        store = GameStore.open(cfg.get_path("data.store_dir"))
        player_rank = store.meta.drop_duplicates("player_id").set_index("player_id")["rank_idx"]
        candidate_rank = _ranks_of(player_rank, candidate_ids, "CNN candidates")
        # The rank head is a linear layer trained on the raw encoder output, so
        # it gets the raw mean; the unit-length queries are only for cosine.
        rank_queries = group_means(raw_questions, question_counts, renormalize=False)
        with torch.no_grad():
            rank_logits = model.rank_head(torch.from_numpy(rank_queries).to(device)).cpu().numpy()
        scores = filter_by_rank(
            scores,
            rank_logits,
            candidate_rank,
            tolerance=cfg.dotted("eval.rank_tolerance", 1),
        )
    answers = pd.read_csv(paths.answers_csv)
    truth = answers.set_index("question_id").loc[meta["question_id"], "player_id"].to_numpy()
    # The loss is always the plain CNN's: fused z-scores and filtered -inf
    # entries have no scale a softmax could be taken over.
    loss = retrieval_loss(cosine_scores, candidate_ids, truth, model.identity_head.scale)
    result = top_k_accuracy(
        scores,
        candidate_ids,
        truth,
        query_sizes=meta["num_games"].to_numpy(),
        loss=loss,
    )
    log.info("CNN/Transformer prototype evaluation [%s split]\n%s", split, result)


def cmd_attention_stats(cfg) -> None:
    """Where the Transformer's attention lands, bucketed by real ply and colour."""
    from .models.attention import PLY_BINS, attention_stats
    from .models.inference import load_checkpoint
    from .utils.device import resolve_device

    log = get_logger()
    device = resolve_device(cfg.dotted("eval.device", "auto"))
    checkpoint = cfg.get_path("train.checkpoint")
    model, spec = load_checkpoint(checkpoint, device)
    store = GameStore.open(cfg.get_path("data.store_dir"))
    split = cfg.dotted("attention.split", "val")
    players = players_in(load_splits(cfg.get_path("split.path")), split)
    per_color = cfg.dotted("attention.games_per_color", 1000)
    in_split = store.meta["player_idx"].isin(players).to_numpy()
    colors = store.meta["color"].to_numpy()
    rng = np.random.default_rng(cfg.dotted("seed", 0))
    rows = []
    for color in ("B", "W"):
        pool = np.flatnonzero(in_split & (colors == color))
        rows.append(rng.choice(pool, size=min(per_color, len(pool)), replace=False))
    rows = np.sort(np.concatenate(rows))
    log.info("attention over %d %s games, spec=%s", len(rows), split, spec)

    table = attention_stats(
        model,
        store,
        rows,
        spec=spec,
        device=device,
        batch_size=cfg.dotted("eval.embedding_batch_size", 32),
        seed=cfg.dotted("seed", 0),
        ply_bins=cfg.dotted("attention.ply_bins", PLY_BINS),
    )
    out = cfg.get_path("attention.out", str(checkpoint.with_name("attention.csv")))
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    for value in ("attention_share", "lift"):
        pivot = table.pivot_table(
            index=["color", "layer"], columns="ply_bin", values=value, sort=False
        )
        log.info("%s by ply\n%s", value, pivot.round(3).to_string())
    log.info("attention table written to %s", out)


def apply_run_name(cfg, explicit: set[str]) -> None:
    """Send a named run's outputs to ``runs/<name>/`` instead of the defaults.

    Without it every run writes to the one path the config names: they append
    into a shared log and overwrite each other's checkpoints. An explicit
    ``--set train.checkpoint=...`` still wins, so a name is a default, not a
    cage.
    """
    name = cfg.dotted("run.name", None)
    if not name:
        return
    defaults = {
        "train.log_file": f"runs/{name}/train.log",
        "train.checkpoint_dir": f"runs/{name}/checkpoints",
        "train.checkpoint": f"runs/{name}/final.pt",
    }
    train = cfg.setdefault("train", {})
    for key, value in defaults.items():
        if key not in explicit:
            train[key.split(".", 1)[1]] = value


def _ensemble_scores(cfg, tag: str, eval_only: bool):
    """Every configured member scored on file set ``tag``, mixed; plus the reference ids."""
    from .ensemble import Backend, combine, fuse_rerank, load_member, mix_rerank

    backend = Backend(**cfg.dotted("ensemble.backend", {}))
    groups = [
        g
        for g in cfg.dotted("ensemble.cnn_groups")
        if not (eval_only and not g.get("in_eval", True))
    ]
    first = dict(np.load(resolve(groups[0]["files"][0].format(set=tag))))
    qids, cids = first["qids"].astype(str), first["cids"].astype(str)

    def load(path_template: str) -> np.ndarray:
        path = resolve(path_template.format(set=tag))
        return load_member(path, qids, cids, backend, layout=first)

    cnn = [(float(g["weight"]), [load(f) for f in g["files"]]) for g in groups]
    seq = [load(f) for f in cfg.dotted("ensemble.seq_files", [])]
    scores = combine(cnn, seq, float(cfg.dotted("ensemble.seq_weight", 0.0)))
    save = cfg.dotted("ensemble.save_scores", None)
    if save:  # the mix before reranking: what rerank-score takes as eval.base_scores
        out = resolve(save.format(set=tag))
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, scores=scores, question_ids=qids, candidate_ids=cids)
    for stage in _rerank_stages(cfg):
        files = stage.get("files") or [stage["file"]]
        rerank = load(files[0]) if len(files) == 1 else fuse_rerank([load(f) for f in files])
        scores = mix_rerank(scores, rerank, float(stage["weight"]))
    weight = float(cfg.dotted("ensemble.rank_prior.weight", 0.0))
    if weight:
        sd = scores.std()
        rank, community = _rank_prior_terms(cfg, tag, qids, cids)
        scores = scores + weight * sd * rank
        if community is not None:
            scores = (
                scores + float(cfg.dotted("ensemble.rank_prior.community.weight")) * sd * community
            )
    return scores, qids, cids, first["nq"]


def _rerank_stages(cfg) -> list[dict]:
    """``ensemble.rerank`` as a list of ``{file | files, weight}``, applied in order.

    A single mapping is one stage. ``files`` lists rerankers scored on the same
    candidates; their z-scores are averaged (:func:`fuse_rerank`) before mixing.
    Stages with weight 0 are skipped.
    """
    rerank = cfg.dotted("ensemble.rerank", None)
    if not rerank:
        return []
    stages = [rerank] if isinstance(rerank, dict) else list(rerank)
    for stage in stages:
        if not (stage.get("file") or stage.get("files")):
            raise SystemExit("ensemble.rerank: every stage needs file or files")
    return [s for s in stages if float(s.get("weight", 0.0))]


def _rank_prior_terms(cfg, tag: str, qids: np.ndarray, cids: np.ndarray):
    """``ensemble.rank_prior``'s ``(rank term, community term or None)`` for file set ``tag``.

    Both come in the given id order. With neither ``extra_heads`` nor
    ``community`` this is :func:`pool_term` with the model's head (B126).
    """
    from .rankprior import RankPriorModel, heads_pool_terms, load_head, pool_term

    model = RankPriorModel.load(cfg.get_path("ensemble.rank_prior.model"))
    alpha = float(cfg.dotted("ensemble.rank_prior.alpha", 0.5))

    def read(template: str) -> dict:
        return dict(np.load(resolve(template.format(set=tag))))

    emb = read(cfg.dotted("ensemble.rank_prior.embeddings"))
    extra = list(cfg.dotted("ensemble.rank_prior.extra_heads", None) or [])
    community = cfg.dotted("ensemble.rank_prior.community", None)
    if community is not None and not float(community.get("weight", 0.0)):
        community = None
    wide = cfg.dotted("ensemble.rank_prior.wide_head", None)
    if not extra and community is None and not wide:
        rank, other = pool_term(emb, model, alpha), None
    else:
        embs, heads = [emb], [model.head]
        for item in extra:
            embs.append(read(item["embeddings"]))
            heads.append(load_head(resolve(item["head"]), len(model.class_rank)))
        for e in embs[1:]:
            if not (
                np.array_equal(e["qids"], emb["qids"]) and np.array_equal(e["cids"], emb["cids"])
            ):
                raise SystemExit(f"{tag}: rank_prior embedding files differ in qids/cids")
        graph = (
            None if community is None else _opponent_graph(cfg, community, len(model.class_rank))
        )
        rank, other = heads_pool_terms(
            embs,
            heads,
            model,
            alpha,
            graph,
            threshold=float(community.get("threshold", 0.5)) if community else 0.5,
            wide=_wide_head(cfg, read),
        )
    e_qids, e_cids = emb["qids"].astype(str), emb["cids"].astype(str)
    if set(e_qids) != set(qids) or set(e_cids) != set(cids):
        raise SystemExit(f"{tag}: rank-prior embeddings cover other questions or candidates")
    q_pos = {q: i for i, q in enumerate(e_qids)}
    c_pos = {c: i for i, c in enumerate(e_cids)}
    at = np.ix_([q_pos[q] for q in qids], [c_pos[c] for c in cids])
    return rank[at], None if other is None else other[at]


def _wide_head(cfg, read):
    """``ensemble.rank_prior.wide_head`` as ``heads_pool_terms``'s ``wide`` (or ``None``).

    ``head`` is a checkpoint whose identity head covers every player of
    ``store_dir`` in ``player_idx`` order (e.g. B80all, 8,007 classes);
    class ranks come from that store's ``meta.parquet``. B137.
    """
    from .rankprior import load_head

    item = cfg.dotted("ensemble.rank_prior.wide_head", None)
    if not item or not float(item.get("weight", 0.0)):
        return None
    meta = pd.read_parquet(resolve(item.get("store_dir", "data/processed/train")) / "meta.parquet")
    ranks = meta.groupby("player_idx")["rank_idx"].first().sort_index()
    if not (ranks.index.to_numpy() == np.arange(len(ranks))).all():
        raise SystemExit("wide_head: store player_idx is not 0..n-1")
    head = load_head(resolve(item["head"]), len(ranks))
    return read(item["embeddings"]), head, ranks.to_numpy(), float(item["weight"])


def _opponent_graph(cfg, community: dict, n_classes: int):
    """Who-played-whom graph of the training players for ``ensemble.rank_prior.community``.

    ``community.heads`` holds the head outputs on training games (``a_opp``,
    ``a_opp_rows``: what ``rank-prior`` saves, or ``runs/b120_opplabel/heads.npz``);
    classes are the ``class_splits`` players of ``splits`` in ``player_idx`` order,
    as in ``rank-prior``. Only training data is used.
    """
    from .rankprior import opponent_graph

    meta = pd.read_parquet(
        resolve(community.get("store_dir", "data/processed/train")) / "meta.parquet"
    )
    splits = load_splits(resolve(community.get("splits", "data/interim/splits_v2.csv")))
    class_splits = list(community.get("class_splits", ["train"]))
    players = np.sort(splits.loc[splits["split"].isin(class_splits), "player_idx"].to_numpy())
    if len(players) != n_classes:
        raise SystemExit(f"community: {len(players)} class players, the rank prior has {n_classes}")
    classes = np.full(int(meta["player_idx"].max()) + 1, -1, dtype=np.int64)
    classes[players] = np.arange(n_classes)
    saved = np.load(resolve(community["heads"]))
    rows = saved["a_opp_rows"]
    heads = saved["a_opp"]
    return opponent_graph(
        classes[meta["player_idx"].to_numpy()[rows]],
        heads[1].astype(np.int64),
        heads[0],
        n_classes,
        min_confidence=float(community.get("min_confidence", 0.9)),
    )


def _second_slot_penalty(cfg) -> float | None:
    penalty = cfg.dotted("ensemble.sinkhorn_second_slot", None)
    return None if penalty is None else float(penalty)


def cmd_ensemble_eval(cfg) -> None:
    """Score the configured mix on a mock set: full greedy and one-per-player Sinkhorn."""
    from .ensemble import official_points, one_per_player_samples, one_per_player_score

    log = get_logger()
    scores, qids, cids, sizes = _ensemble_scores(cfg, cfg.dotted("ensemble.eval.set"), True)
    answers = pd.read_csv(cfg.get_path("ensemble.eval.answers")).set_index("question_id")
    position = {c: i for i, c in enumerate(cids)}
    truth = np.array([position[p] for p in answers.loc[qids, "player_id"].astype(str)])
    full = official_points(scores, truth)
    samples = one_per_player_samples(
        sizes,
        truth,
        n_samples=cfg.dotted("ensemble.eval.n_samples", 40),
        seed=cfg.dotted("ensemble.eval.seed", 1),
    )
    balanced = one_per_player_score(
        scores,
        truth,
        samples,
        cfg.dotted("ensemble.sinkhorn_temperature", 0.05),
        _second_slot_penalty(cfg),
    )
    by_size = " ".join(f"{k}:{full[sizes == k].mean():.3f}" for k in (1, 2, 3, 5))
    log.info(
        "full greedy %.4f (%s) | one-per-player sinkhorn %.4f over %d samples",
        full.mean(),
        by_size,
        balanced.mean(),
        len(samples),
    )


def _local_rerank(cfg, tag: str, scores: np.ndarray, qids: np.ndarray, cids: np.ndarray):
    """:func:`top5_local_rerank` with the per-game embeddings of ``ensemble.local_rerank``.

    Scores are put in the embedding files' question/candidate order, which is
    returned with the new top-5 order.
    """
    from .ensemble import local_features, top5_local_rerank

    files = [
        dict(np.load(resolve(f.format(set=tag))))
        for f in cfg.dotted("ensemble.local_rerank.embeddings")
    ]
    first = files[0]
    for f in files[1:]:
        for key in ("qids", "cids", "gal_owner", "gal_black", "q_question", "q_black"):
            if not np.array_equal(f[key], first[key]):
                raise SystemExit(f"ensemble.local_rerank: embedding files differ in {key}")
    e_qids, e_cids = first["qids"].astype(str), first["cids"].astype(str)
    if set(e_qids) != set(qids) or set(e_cids) != set(cids):
        raise SystemExit(f"{tag}: embedding files cover other questions or candidates")
    q_pos = {q: i for i, q in enumerate(qids)}
    c_pos = {c: i for i, c in enumerate(cids)}
    scores = scores[np.ix_([q_pos[q] for q in e_qids], [c_pos[c] for c in e_cids])]
    order = top5_local_rerank(
        scores,
        local_features([f["fwd_gal"] for f in files], first["gal_black"]),
        first["gal_owner"],
        local_features([f["fwd_q"] for f in files], first["q_black"]),
        first["q_question"],
        weight=float(cfg.dotted("ensemble.local_rerank.weight")),
        c=float(cfg.dotted("ensemble.local_rerank.c", 0.03)),
    )
    return scores, e_qids, e_cids, order


def cmd_ensemble_submit(cfg) -> None:
    """Rank the configured mix on official question sets and write a submission CSV.

    Rows of ``ensemble.submit.base`` that belong to no configured set are kept
    unchanged (e.g. the first test round's questions).
    """
    from .ensemble import sinkhorn_two_slot

    log = get_logger()
    sub = pd.read_csv(cfg.get_path("ensemble.submit.base"), dtype=str).set_index("question_id")
    columns = list(sub.columns)
    temperature = cfg.dotted("ensemble.sinkhorn_temperature", 0.05)
    for tag in cfg.dotted("ensemble.submit.sets"):
        scores, qids, cids, _ = _ensemble_scores(cfg, tag, False)
        if temperature:
            scores = sinkhorn_two_slot(scores, temperature, _second_slot_penalty(cfg))
        if float(cfg.dotted("ensemble.local_rerank.weight", 0.0)):
            scores, qids, cids, order = _local_rerank(cfg, tag, scores, qids, cids)
            if len(columns) != 5:
                raise SystemExit("ensemble.local_rerank needs a 5-column submission")
            top = cids[order]
        else:
            top = cids[np.argsort(-scores, axis=1)[:, : len(columns)]]
        changed = int((top[:, 0] != sub.loc[qids, columns[0]].to_numpy()).sum())
        log.info("%s: %d questions, top-1 changed vs base on %d", tag, len(qids), changed)
        sub.loc[qids, columns] = top
    if not (sub.nunique(axis=1) == len(columns)).all():
        raise SystemExit("a row repeats a candidate")
    out = cfg.get_path("ensemble.submit.out")
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.reset_index().to_csv(out, index=False)
    log.info("wrote %d rows to %s", len(sub), out)


def cmd_rank_prior(cfg) -> None:
    """Fit the matchmaking kernel and save the head that ``ensemble.rank_prior`` uses.

    Opponents are recognised by ``rank_prior.encoder``'s ArcFace head over the
    players of ``rank_prior.class_splits`` (the classes ``moveseq-train`` builds
    first, in ``player_idx`` order). Games: those players' HD <= 1 games minus
    the encoder's holdout (``train.val_games`` and ``seed`` of its training run).
    """
    from .models.training import split_holdout
    from .moveseq.inference import load_checkpoint
    from .rankprior import GAME_TYPES, RankPriorModel, build_kernel, opponent_heads
    from .utils.device import resolve_device

    log = get_logger()
    store = GameStore.open(cfg.get_path("data.store_dir"))
    meta = store.meta
    if "hd" not in meta.columns:
        raise SystemExit("rank-prior needs the HD column (dataset v1.1)")
    splits = load_splits(cfg.get_path("split.path"))
    class_splits = list(cfg.dotted("rank_prior.class_splits", ["train"]))
    class_players = np.sort(splits.loc[splits["split"].isin(class_splits), "player_idx"].to_numpy())
    model = load_checkpoint(
        cfg.get_path("rank_prior.encoder"), resolve_device(cfg.dotted("rank_prior.device", "auto"))
    )
    n_classes = len(class_players)
    if model.identity_head.weight.shape[0] < n_classes:
        raise SystemExit(f"the encoder has fewer classes than the {n_classes} players")
    classes = np.full(store.n_players, -1, dtype=np.int64)
    classes[class_players] = np.arange(n_classes)
    hd = meta["hd"].to_numpy()
    rows = np.flatnonzero(classes[meta["player_idx"].to_numpy()] >= 0)
    _, holdout = split_holdout(rows, cfg.dotted("train.val_games", 2048), cfg.dotted("seed", 0))
    rows = rows[~np.isin(rows, holdout) & (hd[rows] <= 1)]
    limit = cfg.dotted("rank_prior.limit_games", None)
    if limit:
        rng = np.random.default_rng(cfg.dotted("seed", 0))
        rows = np.sort(rng.choice(rows, min(int(limit), len(rows)), replace=False))
    if cfg.dotted("rank_prior.heads", None) is not None:
        saved = np.load(cfg.get_path("rank_prior.heads"))
        position = np.searchsorted(saved["a_opp_rows"], rows)
        position = np.minimum(position, len(saved["a_opp_rows"]) - 1)
        if not np.array_equal(saved["a_opp_rows"][position], rows):
            raise SystemExit("rank_prior.heads does not cover these games")
        heads = saved["a_opp"][:, position]
        log.info("rank-prior: head outputs of %d games read from %s", len(rows), saved.fid.name)
    else:
        log.info("rank-prior: recognising the opponents of %d games", len(rows))
        heads = opponent_heads(
            model,
            store,
            rows,
            n_classes,
            batch_size=cfg.dotted("rank_prior.batch_size", 512),
            amp=cfg.dotted("train.amp", True),
            progress=lambda done: log.info("   %d / %d games", done, len(rows)),
        )
    rank = meta.groupby("player_idx")["rank_idx"].first()
    class_rank = rank.loc[class_players].to_numpy()
    min_confidence = float(cfg.dotted("rank_prior.min_confidence", 0.9))
    keep = heads[0] >= min_confidence
    counts, kernel = build_kernel(
        meta["rank_idx"].to_numpy()[rows][keep],
        class_rank[heads[1][keep].astype(np.int64)],
        (hd[rows] == 1)[keep],
        (meta["color"].to_numpy()[rows] == "B")[keep],
        pseudo_count=float(cfg.dotted("rank_prior.pseudo_count", 1.0)),
    )
    weight = model.identity_head.weight.detach().float().cpu().numpy()[:n_classes]
    out = cfg.get_path("rank_prior.out")
    out.parent.mkdir(parents=True, exist_ok=True)
    RankPriorModel(
        head=weight / np.linalg.norm(weight, axis=1, keepdims=True),
        class_rank=class_rank,
        scale=float(model.identity_head.scale),
        kernel=kernel,
        counts=counts,
        min_confidence=min_confidence,
    ).save(out, a_opp=heads, a_opp_rows=rows)
    centre = kernel.shape[1] // 2
    for t, name in enumerate(GAME_TYPES):
        mean = (counts[t] * (np.arange(kernel.shape[1]) - centre)).sum() / max(counts[t].sum(), 1)
        log.info(
            "rank-prior: %s %d games, P(d=-1,0,+1)=%s, mean d %+.2f",
            name,
            int(counts[t].sum()),
            np.round(kernel[t, centre - 1 : centre + 2], 3).tolist(),
            mean,
        )
    log.info(
        "rank-prior: %d of %d games above %.2f -> %s", keep.sum(), len(rows), min_confidence, out
    )


def cmd_rerank_train(cfg) -> None:
    from .rerank.training import train_reranker

    train_reranker(cfg)


def cmd_rerank_score(cfg) -> None:
    """Rerank the top of ``eval.base_scores`` on the mock set and save the reranker's scores."""
    from .moveseq.evaluation import EvalGames
    from .moveseq.inference import load_checkpoint
    from .rerank.scoring import rerank_scores
    from .rerank.training import load_reranker, load_stem
    from .utils.device import resolve_device

    log = get_logger()
    device = resolve_device(cfg.dotted("eval.device", "auto"))
    split = cfg.dotted("eval.run_on", "val")
    reranker = load_reranker(cfg.get_path("train.checkpoint"), device)
    # A reranker trained with rerank.stem reads the tokens of its own stem.
    encoder = load_stem(cfg.get_path("train.checkpoint"), device)
    if encoder is None:
        encoder = load_checkpoint(cfg.get_path("rerank.encoder"), device)
    games = EvalGames.load(
        LocalEvalSet.at(cfg.get_path("eval.out_dir"), split),
        encoder.exact_features,
        encoder.max_moves,
    )
    base_file = np.load(cfg.get_path("eval.base_scores"))
    rows = {q: i for i, q in enumerate(base_file["question_ids"].astype(str))}
    cols = {c: i for i, c in enumerate(base_file["candidate_ids"].astype(str))}
    base = base_file["scores"][
        np.ix_(
            [rows[q] for q in games.question_ids.astype(str)],
            [cols[c] for c in games.candidate_ids.astype(str)],
        )
    ]
    scores = rerank_scores(
        encoder,
        reranker,
        games,
        base,
        top_k=cfg.dotted("eval.top_k", 20),
        batch_size=cfg.dotted("eval.embedding_batch_size", 128),
    )
    out = cfg.get_path("eval.scores_path")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        scores=scores,
        question_ids=games.question_ids.astype(str),
        candidate_ids=games.candidate_ids.astype(str),
    )
    log.info(
        "reranker scores [%s split, top %d] written to %s", split, cfg.dotted("eval.top_k", 20), out
    )


COMMANDS = {
    "build-dataset": cmd_build_dataset,
    "build-external": cmd_build_external,
    "make-splits": cmd_make_splits,
    "make-eval": cmd_make_eval,
    "ngram": cmd_ngram,
    "rank-eval": cmd_rank_eval,
    "cnn-eval": cmd_cnn_eval,
    "attention-stats": cmd_attention_stats,
    "train": cmd_train,
    "moveseq-train": cmd_moveseq_train,
    "moveseq-eval": cmd_moveseq_eval,
    "ensemble-eval": cmd_ensemble_eval,
    "ensemble-submit": cmd_ensemble_submit,
    "rank-prior": cmd_rank_prior,
    "rerank-train": cmd_rerank_train,
    "rerank-score": cmd_rerank_score,
}

TRAIN_COMMANDS = ("train", "moveseq-train", "rerank-train")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gowho", description=__doc__)
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set eval.gallery_size=40;"
        " --set run.name=foo puts that run's log and checkpoints under runs/foo/",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    apply_run_name(cfg, {override.partition("=")[0].strip() for override in args.overrides})
    log_file = cfg.dotted("train.log_file", None) if args.command in TRAIN_COMMANDS else None
    setup_logging(args.log_level, cfg.get_path("train.log_file") if log_file else None)
    seed_everything(cfg.dotted("seed", 0))

    COMMANDS[args.command](cfg)
    return 0


if __name__ == "__main__":  # required on Windows (spawn), harmless elsewhere
    sys.exit(main())
