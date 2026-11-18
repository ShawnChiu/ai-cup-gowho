"""End-to-end check of the train -> checkpoint -> encode path on a tiny store."""

import logging
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from gowho.data import RANKS, GameStore  # noqa: E402
from gowho.features import num_channels  # noqa: E402
from gowho.models import training  # noqa: E402
from gowho.models.attention import attention_stats  # noqa: E402
from gowho.models.dataset import GameDataset  # noqa: E402
from gowho.models.inference import encode_sgfs, load_checkpoint  # noqa: E402
from gowho.models.spec import FeatureSpec, game_frames  # noqa: E402
from gowho.models.training import (  # noqa: E402
    LR_SCHEDULES,
    TRAIN_SAMPLINGS,
    lr_factor,
    sampling_weights,
    split_holdout,
    train_model,
)
from gowho.sgf import moves_to_sgf  # noqa: E402
from gowho.utils.config import Config  # noqa: E402
from gowho.utils.seed import seed_everything  # noqa: E402

N_GAMES = 6
N_MOVES = 40


def _moves(game: int) -> np.ndarray:
    """A legal-by-construction game: stones 7 points apart never touch."""
    return ((np.arange(N_MOVES) * 7 + game) % 361).astype(np.uint16)


@pytest.fixture
def store_dir(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    moves = np.concatenate([_moves(g) for g in range(N_GAMES)])
    offsets = np.arange(N_GAMES + 1, dtype=np.int64) * N_MOVES
    moves.tofile(root / "moves.u16")
    offsets.tofile(root / "offsets.i64")
    pd.DataFrame(
        {
            "player_id": [f"p{g % 2}" for g in range(N_GAMES)],
            "game_id": [f"g{g}" for g in range(N_GAMES)],
            "rank": ["1D"] * N_GAMES,
            "color": ["B" if g % 2 == 0 else "W" for g in range(N_GAMES)],
            "n_moves": [N_MOVES] * N_GAMES,
            "player_idx": [g % 2 for g in range(N_GAMES)],
            "rank_idx": [RANKS.index("1D")] * N_GAMES,
        }
    ).to_parquet(root / "meta.parquet", index=False)
    return root


@pytest.fixture
def cfg(tmp_path, store_dir):
    splits = tmp_path / "splits.csv"
    pd.DataFrame(
        {"player_idx": [0, 1], "split": ["train", "train"], "is_candidate": [False, False]}
    ).to_csv(splits, index=False)
    return Config(
        {
            "seed": 0,
            "data": {"store_dir": str(store_dir)},
            "split": {"path": str(splits)},
            "features": {
                "k_plies": 4,
                "opening_moves": 8,
                "opening_fraction": 0.5,
                "orientation": "none",
            },
            "model": {
                "embedding_dim": 16,
                "cnn_channels": 4,
                "cnn_blocks": 1,
                "transformer_layers": 1,
                "transformer_heads": 4,
                "transformer_ffn": 32,
            },
            "train": {
                "device": "cpu",
                "batch_size": 2,
                "num_workers": 0,
                "epochs": 1,
                "max_steps": 2,
                "amp": False,
                "channels_last": False,
                "log_every": 1,
                "warmup_steps": 1,
                "val_every_steps": 1,
                "val_games": 1,
                "checkpoint_every_steps": 0,
                "checkpoint_dir": str(tmp_path / "ckpt"),
                "checkpoint": str(tmp_path / "ckpt" / "model.pt"),
            },
        }
    )


def test_store_pickles_without_its_bytes(store_dir):
    """A DataLoader worker must not be handed the memmap through the spawn pipe.

    The real store is 444 MB of moves plus a 73 MB meta frame; pickling those
    per worker blows up the Windows pipe with EINVAL.
    """
    store = GameStore.open(store_dir)
    blob = pickle.dumps(store)

    assert len(blob) < 4096
    np.testing.assert_array_equal(pickle.loads(blob).moves(0), store.moves(0))


def test_train_writes_a_loadable_checkpoint(cfg):
    output = train_model(cfg)
    assert output.exists()

    model, spec = load_checkpoint(output, torch.device("cpu"))
    # The preprocessing has to survive the round trip, or inference silently
    # disagrees with training.
    assert spec == FeatureSpec(k_plies=4, opening_moves=8, opening_fraction=0.5, orientation="none")
    assert model.identity_head.weight.shape == (2, 16)


def test_encoding_does_not_depend_on_batching(cfg):
    model, spec = load_checkpoint(train_model(cfg), torch.device("cpu"))
    sgfs = [moves_to_sgf(_moves(g)) for g in range(3)]
    kwargs = {"spec": spec, "device": torch.device("cpu")}

    together = encode_sgfs(model, sgfs, batch_size=2, **kwargs)
    alone = np.concatenate([encode_sgfs(model, [sgf], **kwargs) for sgf in sgfs])

    assert together.shape == (3, 16)
    np.testing.assert_allclose(np.linalg.norm(together, axis=1), 1.0, atol=1e-5)
    # Loose: CPU conv kernels block differently at different batch sizes.
    np.testing.assert_allclose(together, alone, atol=1e-4)

    # samples=3 with batch_size=2 straddles batch boundaries, so a game's draws
    # land in different batches -- they still have to average back per game.
    averaged = encode_sgfs(model, sgfs, batch_size=2, samples=3, **kwargs)
    alone_averaged = np.concatenate(
        [encode_sgfs(model, [sgf], samples=3, **kwargs) for sgf in sgfs]
    )
    assert averaged.shape == (3, 16)
    np.testing.assert_allclose(averaged, alone_averaged, atol=1e-4)


@pytest.mark.parametrize("batch_size", [2, 3])
def test_encoding_progress_ends_at_every_game(cfg, batch_size):
    """batch_size=2 leaves a part-filled batch; 3 is filled exactly by the last frame."""
    model, spec = load_checkpoint(train_model(cfg), torch.device("cpu"))
    sgfs = [moves_to_sgf(_moves(g)) for g in range(3)]
    reported = []

    encode_sgfs(
        model,
        sgfs,
        batch_size=batch_size,
        spec=spec,
        device=torch.device("cpu"),
        progress=reported.append,
    )

    assert reported[-1] == 3


def test_encoding_can_return_the_raw_output_the_rank_head_was_trained_on(cfg):
    model, spec = load_checkpoint(train_model(cfg), torch.device("cpu"))
    sgfs = [moves_to_sgf(_moves(g)) for g in range(3)]
    kwargs = {"spec": spec, "device": torch.device("cpu"), "samples": 2}

    raw = encode_sgfs(model, sgfs, raw=True, **kwargs)
    unit = encode_sgfs(model, sgfs, **kwargs)

    # LayerNorm output: nowhere near unit length, which is the whole point.
    assert (np.linalg.norm(raw, axis=1) > 2.0).all()
    np.testing.assert_allclose(raw / np.linalg.norm(raw, axis=1, keepdims=True), unit, atol=1e-6)


def test_game_frames_can_return_the_real_sampled_plies():
    moves = _moves(0)
    spec = FeatureSpec(k_plies=4, opening_moves=8, opening_fraction=0.5)

    frames, plies = game_frames(
        moves,
        True,
        spec,
        np.random.default_rng(0),
        augment=False,
        return_plies=True,
    )

    assert frames.shape == (4, num_channels(spec.history_planes), 19, 19)
    assert plies.shape == (4,)
    assert (plies % 2 == 0).all()
    assert (plies >= 0).all() and (plies < len(moves)).all()


def test_encoding_d4_tta_averages_eight_symmetries(cfg):
    cfg["features"]["orientation"] = "random_d4"
    model, spec = load_checkpoint(train_model(cfg), torch.device("cpu"))
    sgf = moves_to_sgf(_moves(0))

    with (
        patch.object(model, "encode", wraps=model.encode) as encode,
        patch("gowho.models.inference.game_frames", wraps=game_frames) as frames,
    ):
        embedding = encode_sgfs(
            model,
            [sgf],
            batch_size=2,
            d4_tta=True,
            spec=spec,
            device=torch.device("cpu"),
        )

    assert encode.call_count == 4
    sampled_plies = [call.kwargs["plies_override"] for call in frames.call_args_list]
    assert len(sampled_plies) == 8
    assert all(np.array_equal(sampled_plies[0], plies) for plies in sampled_plies)
    assert embedding.shape == (1, 16)
    np.testing.assert_allclose(np.linalg.norm(embedding, axis=1), 1.0, atol=1e-5)


@pytest.mark.parametrize("orientation", ["none", "canonical"])
def test_encoding_d4_tta_refuses_models_not_trained_on_rotations(cfg, orientation):
    """The eight views are the whole D4 orbit: off-frame for canonical, habit-erasing for none."""
    cfg["features"]["orientation"] = orientation
    model, spec = load_checkpoint(train_model(cfg), torch.device("cpu"))

    with pytest.raises(ValueError, match="random_d4"):
        encode_sgfs(
            model,
            [moves_to_sgf(_moves(0))],
            d4_tta=True,
            spec=spec,
            device=torch.device("cpu"),
        )


def test_resume_continues_the_counters_and_the_optimizer(cfg):
    first = train_model(cfg)
    state = torch.load(first, map_location="cpu", weights_only=True)
    assert state["step"] == 2 and state["epoch"] == 1
    # Without the moments a resume is a warm start, not a continuation.
    assert "optimizer" in state

    cfg["train"]["resume"] = str(first)
    cfg["train"]["checkpoint"] = str(first.parent / "resumed.pt")
    resumed = torch.load(train_model(cfg), map_location="cpu", weights_only=True)

    # max_steps is 2 *more* steps, and the epoch counter moves on so the second
    # run draws different plies instead of replaying epoch 0.
    assert resumed["step"] == 4 and resumed["epoch"] == 2
    assert not torch.equal(
        resumed["model"]["identity_head.weight"], state["model"]["identity_head.weight"]
    )
    # The decayed LR in the restored param_groups must not become the new base.
    assert resumed["optimizer"]["param_groups"][0]["initial_lr"] == pytest.approx(3e-4)


def test_holdout_is_disjoint_and_capped():
    rows = np.arange(100, 200)

    train_rows, val_rows = split_holdout(rows, 10, seed=0)
    assert len(train_rows) == 90 and len(val_rows) == 10
    assert not set(train_rows) & set(val_rows)
    assert set(train_rows) | set(val_rows) == set(rows)
    # Same seed, same slice: successive validations have to be comparable.
    assert list(val_rows) == list(split_holdout(rows, 10, seed=0)[1])

    # Never more than a fifth, however greedy the config is.
    assert len(split_holdout(rows, 10_000, seed=0)[1]) == 20
    assert len(split_holdout(rows, 0, seed=0)[1]) == 0


def test_lr_factor_warms_up_then_decays():
    kwargs = {"warmup": 10, "total": 110, "schedule": "cosine", "min_factor": 0.05}

    assert lr_factor(0, **kwargs) == pytest.approx(0.1)
    assert lr_factor(9, **kwargs) == pytest.approx(1.0)
    assert lr_factor(10, **kwargs) == pytest.approx(1.0)
    assert lr_factor(60, **kwargs) == pytest.approx(0.525)
    assert lr_factor(110, **kwargs) == pytest.approx(0.05)
    # Past the planned end (an epoch that ran long) it stays at the floor
    # instead of turning back up.
    assert lr_factor(500, **kwargs) == pytest.approx(0.05)

    flat = {**kwargs, "schedule": "none"}
    assert lr_factor(60, **flat) == pytest.approx(1.0)
    # The warmup still applies; only the decay is off.
    assert lr_factor(0, **flat) == pytest.approx(0.1)


def test_an_unknown_lr_schedule_is_rejected():
    """A typo must not silently turn an overnight run's decay off."""
    assert LR_SCHEDULES == ("cosine", "none")

    with pytest.raises(ValueError, match="train.lr_schedule"):
        lr_factor(0, warmup=10, total=110, schedule="cosien")


def _train_and_collect_logs(cfg) -> list[str]:
    messages: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    log = logging.getLogger("gowho")
    log.addHandler(_Collect())
    log.setLevel(logging.INFO)
    try:
        train_model(cfg)
    finally:
        log.handlers.clear()
    return messages


def test_training_reports_held_out_numbers(cfg):
    """The validation path has to actually run, not be silently skipped."""
    messages = _train_and_collect_logs(cfg)

    assert any("holdout=1 " in message for message in messages)
    assert any(message.startswith("validation step=") for message in messages)


def test_held_out_dataset_is_not_augmented(store_dir):
    """random_d4 on the held-out set would score it on rotations inference never sees."""
    store = GameStore.open(store_dir)
    rows = np.arange(N_GAMES)
    classes = {0: 0, 1: 1}
    spec = FeatureSpec(k_plies=4, opening_moves=8, opening_fraction=0.5, orientation="random_d4")
    # sample_plies draws before the d4 transform does, so both datasets see the
    # same plies and only the orientation can differ. Game 2 is the first whose
    # draw is not the identity, which is what makes the second assert bite.
    game = 2
    rng = np.random.default_rng(game)
    expected = game_frames(store.moves(game), True, spec, rng, augment=False)

    plain = GameDataset(store, rows, classes, spec=spec, seed=0, augment=False)
    augmented = GameDataset(store, rows, classes, spec=spec, seed=0, augment=True)

    np.testing.assert_array_equal(plain[game][0].numpy(), expected)
    assert not np.array_equal(augmented[game][0].numpy(), expected)


def test_logged_lr_is_the_one_the_step_used(cfg):
    """The warmup curve is the ArcFace divergence check, so it must not be off by one."""
    cfg["train"]["warmup_steps"] = 4
    cfg["train"]["learning_rate"] = 4e-4

    messages = _train_and_collect_logs(cfg)
    logged = [m for m in messages if m.startswith("epoch=")]

    # lr_factor is (step + 1) / warmup on a 0-based step: 1/4 then 2/4 of base.
    assert "step=1 " in logged[0] and "lr=1.00e-04" in logged[0]
    assert "step=2 " in logged[1] and "lr=2.00e-04" in logged[1]


def test_training_needs_no_checkpoint_dir_without_periodic_checkpoints(cfg):
    """Every other optional train.* key has a default; this one used to raise."""
    del cfg["train"]["checkpoint_dir"]

    assert train_model(cfg).exists()


def test_epoch_checkpoints_land_on_the_epoch_boundaries(cfg):
    cfg["train"].update({"epochs": 2, "max_steps": None, "checkpoint_every_epochs": 1})
    final = torch.load(train_model(cfg), map_location="cpu", weights_only=True)

    saved = sorted(Path(cfg["train"]["checkpoint_dir"]).glob("step_*.pt"))
    states = [torch.load(path, map_location="cpu", weights_only=True) for path in saved]
    assert [state["epoch"] for state in states] == [1, 2]
    per_epoch = states[0]["step"]
    assert states[1]["step"] == 2 * per_epoch == final["step"]


def test_epoch_and_step_checkpoints_do_not_duplicate_a_step(cfg, caplog):
    cfg["train"].update({"epochs": 1, "max_steps": None, "checkpoint_every_epochs": 1})
    per_epoch = torch.load(train_model(cfg), map_location="cpu", weights_only=True)["step"]
    for path in Path(cfg["train"]["checkpoint_dir"]).glob("step_*.pt"):
        path.unlink()

    cfg["train"]["checkpoint_every_steps"] = per_epoch
    caplog.clear()  # only the second run's records count
    with caplog.at_level("INFO", logger="gowho"):
        train_model(cfg)
    messages = [record.getMessage() for record in caplog.records]
    assert any(message.startswith("periodic checkpoint written") for message in messages)
    assert not any(message.startswith("epoch 1 checkpoint written") for message in messages)


def test_encoding_a_model_left_in_train_mode(cfg):
    """train_model hands back a model in train mode; BatchNorm would then batch-couple."""
    model, spec = load_checkpoint(train_model(cfg), torch.device("cpu"))
    sgfs = [moves_to_sgf(_moves(g)) for g in range(3)]
    kwargs = {"spec": spec, "device": torch.device("cpu")}

    reference = encode_sgfs(model, sgfs, batch_size=2, **kwargs)
    model.train()
    np.testing.assert_allclose(encode_sgfs(model, sgfs, batch_size=2, **kwargs), reference)
    # And the caller's mode is left as it was found.
    assert model.training


def test_resumed_run_continues_the_lr_curve(cfg):
    """Stitching epochs with `resume` must not restart the warmup+cosine each time."""
    # 5 train games at batch_size 2 -> 3 steps per epoch, so the plan is 12 steps.
    cfg["train"]["schedule_epochs"] = 4
    cfg["train"]["warmup_steps"] = 2
    cfg["train"]["learning_rate"] = 4e-4

    first = train_model(cfg)
    cfg["train"]["resume"] = str(first)
    cfg["train"]["checkpoint"] = str(first.parent / "resumed.pt")
    logged = [m for m in _train_and_collect_logs(cfg) if m.startswith("epoch=")]

    # The resumed run starts at global step 2: warmup is over and the cosine is
    # at its start, rather than back at (0 + 1) / 2 of base.
    assert "step=3 " in logged[0] and "lr=4.00e-04" in logged[0]
    assert "step=4 " in logged[1] and "lr=3.91e-04" in logged[1]


def test_resumed_run_without_schedule_epochs_keeps_decaying(cfg):
    """schedule_epochs unset used to pin a resumed run at min_lr_factor for its whole length.

    schedule_steps was this invocation's step count while the curve was keyed on
    the global step, so a run resuming at step 2 of a 2-step plan was already
    past the end of its own cosine and trained entirely at the floor.
    """
    cfg["train"]["warmup_steps"] = 1
    cfg["train"]["learning_rate"] = 4e-4

    first = train_model(cfg)
    cfg["train"]["resume"] = str(first)
    cfg["train"]["checkpoint"] = str(first.parent / "resumed.pt")
    logged = [m for m in _train_and_collect_logs(cfg) if m.startswith("epoch=")]

    # The plan now runs to start_step + this run's steps = 4, so the resumed run
    # decays across its own two steps instead of sitting at 0.05 x 4e-4 = 2e-05.
    assert "step=3 " in logged[0] and "lr=3.05e-04" in logged[0]
    assert "step=4 " in logged[1] and "lr=1.15e-04" in logged[1]


def test_schedule_restart_warms_up_again_after_a_resume(cfg):
    """A fine-tune from a late checkpoint gets its own warmup and decay."""
    cfg["train"]["warmup_steps"] = 2
    cfg["train"]["learning_rate"] = 4e-4

    first = train_model(cfg)
    cfg["train"]["resume"] = str(first)
    cfg["train"]["checkpoint"] = str(first.parent / "resumed.pt")
    cfg["train"]["schedule_restart"] = True
    logged = [m for m in _train_and_collect_logs(cfg) if m.startswith("epoch=")]

    # The step counter carries on from the checkpoint, but the LR is back at
    # the first warmup step rather than past the end of the old curve.
    assert "step=3 " in logged[0] and "lr=2.00e-04" in logged[0]
    assert "step=4 " in logged[1] and "lr=4.00e-04" in logged[1]


def test_sampling_weights_share_out_players():
    players = np.array([7, 7, 7, 7, 3])
    assert sampling_weights(players, "game") is None
    sqrt = sampling_weights(players, "sqrt")
    # Per player: 4 x 1/2 = 2 against 1 x 1 = 1, i.e. sqrt(4) : sqrt(1).
    assert sqrt[players == 7].sum() / sqrt[players == 3].sum() == pytest.approx(2.0)
    flat = sampling_weights(players, "player")
    assert flat[players == 7].sum() == pytest.approx(flat[players == 3].sum())
    with pytest.raises(ValueError, match="train.sampling"):
        sampling_weights(players, "uniform")
    assert set(TRAIN_SAMPLINGS) == {"game", "sqrt", "player"}


@pytest.mark.parametrize("sampling", ["sqrt", "player"])
def test_weighted_sampling_keeps_the_epoch_length(cfg, sampling):
    plain = torch.load(train_model(cfg), map_location="cpu", weights_only=True)
    cfg["train"]["sampling"] = sampling
    cfg["train"]["checkpoint"] = str(Path(cfg["train"]["checkpoint"]).parent / "weighted.pt")
    weighted = torch.load(train_model(cfg), map_location="cpu", weights_only=True)
    assert weighted["step"] == plain["step"] and weighted["epoch"] == plain["epoch"]


def test_resume_reapplies_the_configured_weight_decay(cfg):
    """Only the LR used to be restored from the config; the rest came back from the checkpoint.

    Raising weight_decay for the next leg of a stitched run then did nothing,
    while the learning_rate next to it worked.
    """
    cfg["train"]["weight_decay"] = 1e-4
    first = train_model(cfg)

    cfg["train"]["weight_decay"] = 0.05
    cfg["train"]["resume"] = str(first)
    cfg["train"]["checkpoint"] = str(first.parent / "resumed.pt")
    resumed = torch.load(train_model(cfg), map_location="cpu", weights_only=True)

    assert resumed["optimizer"]["param_groups"][0]["weight_decay"] == pytest.approx(0.05)


def test_an_unexpected_colour_is_rejected(cfg):
    """Anything but B/W used to mean white, i.e. the game encoded from the opponent's seat.

    The question file's layout is unconfirmed, so "b" or "Black" is a live
    possibility, and the only symptom would have been a bad Top-5.
    """
    model, spec = load_checkpoint(train_model(cfg), torch.device("cpu"))
    sgfs = [moves_to_sgf(_moves(g)) for g in range(2)]
    kwargs = {"spec": spec, "device": torch.device("cpu")}

    with pytest.raises(ValueError, match="unexpected player colour"):
        encode_sgfs(model, sgfs, colors=["B", "Black"], **kwargs)
    # Case and stray whitespace are still read rather than refused.
    np.testing.assert_allclose(
        encode_sgfs(model, sgfs, colors=["b", " w "], **kwargs),
        encode_sgfs(model, sgfs, colors=["B", "W"], **kwargs),
    )


def test_resumed_run_does_not_replay_the_game_order(cfg, monkeypatch):
    """cli.py re-seeds torch per process, so the sampler needs its own epoch key.

    Without one the resumed run draws the *same* permutation as the first run's
    first epoch -- set_epoch only varies the ply sampling -- so stitching five
    runs together would walk the games in one order five times over.
    """
    cfg["train"]["val_every_steps"] = 0  # keep the val dataset out of the recording
    served: list[int] = []
    original = GameDataset.__getitem__

    def record(self, index):
        served.append(index)
        return original(self, index)

    monkeypatch.setattr(GameDataset, "__getitem__", record)

    seed_everything(0)  # what cli.py does at the start of every run
    first = train_model(cfg)
    run1 = list(served)

    served.clear()
    cfg["train"]["resume"] = str(first)
    cfg["train"]["checkpoint"] = str(first.parent / "resumed.pt")
    seed_everything(0)
    train_model(cfg)

    assert len(run1) == len(served) == 4
    assert run1 != served


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": {"board_projection": "bottleneck"}},
        {"model": {"board_projection": "landing_point", "global_pool": "attention"}},
        {"model": {"board_projection": "landing_point", "global_pool": "coarse"}},
        {"features": {"situation": "captures_influence"}},
        {
            "model": {"board_projection": "landing_point"},
            "features": {"situation": "captures"},
        },
        {"features": {"white_opening_fraction": 0, "white_opening_moves": 10}},
    ],
)
def test_new_options_survive_the_checkpoint_round_trip(cfg, overrides):
    for section, values in overrides.items():
        cfg[section].update(values)
    model, spec = load_checkpoint(train_model(cfg), torch.device("cpu"))

    assert spec.situation == cfg["features"].get("situation", "none")
    assert spec.white_opening_moves == cfg["features"].get("white_opening_moves")
    board = model.encoder.board
    assert board.projection_kind == cfg["model"].get("board_projection", "flatten")
    embeddings = encode_sgfs(
        model, [moves_to_sgf(_moves(0))], spec=spec, device=torch.device("cpu")
    )
    assert embeddings.shape == (1, 16)


def test_checkpoint_from_before_the_new_options_still_loads(cfg):
    output = train_model(cfg)
    checkpoint = torch.load(output, weights_only=True)
    for key in ("board_projection", "global_pool", "played_channel"):
        del checkpoint["model_kwargs"][key]
    del checkpoint["features"]["situation"]
    torch.save(checkpoint, output)

    model, spec = load_checkpoint(output, torch.device("cpu"))

    assert spec.situation == "none"
    assert model.encoder.board.projection_kind == "flatten"
    embeddings = encode_sgfs(
        model, [moves_to_sgf(_moves(0))], spec=spec, device=torch.device("cpu")
    )
    assert embeddings.shape == (1, 16)


def test_training_logs_the_parameter_counts(cfg, caplog):
    with caplog.at_level(logging.INFO, logger="gowho"):
        train_model(cfg)
    assert any("parameters total=" in record.getMessage() for record in caplog.records)


def test_white_games_can_use_their_own_opening_fraction():
    spec = FeatureSpec(k_plies=4, opening_moves=8, opening_fraction=0.5, white_opening_fraction=0)
    rng = np.random.default_rng(0)
    _, black = game_frames(_moves(0), True, spec, rng, augment=False, return_plies=True)
    _, white = game_frames(_moves(0), False, spec, rng, augment=False, return_plies=True)
    assert (black < 8).sum() == 2
    assert (white >= 8).all()
    # Checkpoints written before the field existed load as "same as black".
    assert FeatureSpec.from_dict({"k_plies": 4}).white_opening_fraction is None


def test_white_games_can_end_their_opening_earlier():
    spec = FeatureSpec(
        k_plies=8,
        opening_moves=20,
        opening_fraction=0.5,
        white_opening_fraction=0,
        white_opening_moves=10,
    )
    black_plies, white_plies = [], []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        black_plies.append(
            game_frames(_moves(0), True, spec, rng, augment=False, return_plies=True)[1]
        )
        white_plies.append(
            game_frames(_moves(0), False, spec, rng, augment=False, return_plies=True)[1]
        )
    white = np.concatenate(white_plies)
    # White skips only its first 10 plies, so 10..19 is still in play.
    assert (white >= 10).all()
    assert ((white >= 10) & (white < 20)).any()
    # Black keeps the 20-ply split: half of every draw from the opening.
    assert all((plies < 20).sum() == 4 for plies in black_plies)
    assert FeatureSpec.from_dict({"k_plies": 4}).white_opening_moves is None


def test_training_can_keep_only_black_games(cfg, monkeypatch):
    seen = []

    class Recording(GameDataset):
        def __init__(self, store, rows, *args, **kwargs):
            seen.append(store.meta["color"].to_numpy()[rows])
            super().__init__(store, rows, *args, **kwargs)

    monkeypatch.setattr(training, "GameDataset", Recording)
    cfg["train"]["colors"] = "black"
    train_model(cfg)
    assert all((colors == "B").all() for colors in seen)

    cfg["train"]["colors"] = "white"
    with pytest.raises(ValueError, match="train.colors"):
        train_model(cfg)


@pytest.mark.parametrize("pooling", ["mean", "attention"])
def test_attention_replays_the_forward_pass(cfg, pooling):
    cfg["model"]["sequence_pooling"] = pooling
    model, spec = load_checkpoint(train_model(cfg), torch.device("cpu"))
    frames = torch.from_numpy(
        np.stack(
            [
                game_frames(_moves(g), True, spec, np.random.default_rng(g), augment=False)
                for g in range(3)
            ]
        )
    )
    layers, pool, embedding = model.encoder.attention(frames)

    torch.testing.assert_close(embedding, model.encode(frames), atol=1e-5, rtol=1e-5)
    assert layers.shape == (1, 3, 4, 4, 4)
    torch.testing.assert_close(layers.sum(-1), torch.ones(1, 3, 4, 4))
    assert (pool is None) == (pooling == "mean")


def test_attention_stats_shares_add_up_per_colour_and_layer(cfg, store_dir):
    cfg["model"]["sequence_pooling"] = "attention"
    model, spec = load_checkpoint(train_model(cfg), torch.device("cpu"))
    table = attention_stats(
        model,
        GameStore.open(store_dir),
        np.arange(N_GAMES),
        spec=spec,
        device=torch.device("cpu"),
        batch_size=4,
        ply_bins=(0, 8, 20),
    )
    assert set(table["layer"]) == {"0", "pool"}
    assert set(table["color"]) == {"B", "W"}
    sums = table.groupby(["color", "layer"])[["attention_share", "token_share"]].sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-5)


def _with_hd(store_dir, hd):
    meta = pd.read_parquet(store_dir / "meta.parquet")
    meta["hd"] = np.asarray(hd, dtype=np.int8)
    meta.to_parquet(store_dir / "meta.parquet", index=False)


def test_handicap_plane_trains_and_encodes(cfg, store_dir):
    _with_hd(store_dir, [1, 0, 0, 1, 3, 0])
    cfg["features"]["handicap_plane"] = True
    model, spec = load_checkpoint(train_model(cfg), torch.device("cpu"))

    assert spec.handicap_plane
    kwargs = {"spec": spec, "device": torch.device("cpu")}
    even = encode_sgfs(model, [moves_to_sgf(_moves(0), handicap=0)], **kwargs)
    given = encode_sgfs(model, [moves_to_sgf(_moves(0), handicap=1)], **kwargs)
    assert even.shape == (1, 16)
    assert not np.allclose(even, given)
    # No tag is not the same as HD[0]: the model would be told a guess.
    with pytest.raises(ValueError, match="HD"):
        encode_sgfs(model, [moves_to_sgf(_moves(0))], **kwargs)


def test_handicap_plane_needs_the_store_hd_column(cfg):
    cfg["features"]["handicap_plane"] = True
    with pytest.raises(ValueError, match="hd column"):
        train_model(cfg)


def test_handicap_plane_refuses_untagged_store_rows(store_dir):
    _with_hd(store_dir, [1, 0, -1, 0, 0, 0])
    store = GameStore.open(store_dir)
    spec = FeatureSpec(k_plies=4, opening_moves=8, handicap_plane=True)
    with pytest.raises(ValueError, match="no HD tag"):
        GameDataset(store, np.arange(N_GAMES), {0: 0, 1: 1}, spec=spec)


def test_handicap_frames_follow_the_store(store_dir):
    _with_hd(store_dir, [1, 0, 0, 0, 0, 0])
    store = GameStore.open(store_dir)
    spec = FeatureSpec(k_plies=4, opening_moves=8, handicap_plane=True)
    dataset = GameDataset(store, np.arange(2), {0: 0, 1: 1}, spec=spec, augment=False)

    assert dataset[0][0].shape[1] == num_channels(handicap_plane=True)
    assert bool((dataset[0][0][:, -1] == 1).all())
    assert bool((dataset[1][0][:, -1] == 0).all())


def test_old_spec_dicts_load_without_the_handicap_plane():
    assert FeatureSpec.from_dict({"k_plies": 4}).handicap_plane is False


def test_training_can_leave_out_handicap_games(cfg, store_dir, monkeypatch):
    _with_hd(store_dir, [0, 1, 2, 0, 3, 1])
    seen = []

    class Recording(GameDataset):
        def __init__(self, store, rows, *args, **kwargs):
            seen.append(store.meta["hd"].to_numpy()[rows])
            super().__init__(store, rows, *args, **kwargs)

    monkeypatch.setattr(training, "GameDataset", Recording)
    cfg["train"]["max_handicap"] = 1
    train_model(cfg)
    assert seen and all((hd <= 1).all() for hd in seen)
    assert sum(len(hd) for hd in seen) == 4


def test_max_handicap_needs_the_store_hd_column(cfg):
    cfg["train"]["max_handicap"] = 1
    with pytest.raises(ValueError, match="hd column"):
        train_model(cfg)


def test_episode_training_runs_and_logs_its_loss(cfg, caplog):
    cfg["train"]["episode"] = {"players": 2, "support": 1, "query_sizes": [1, 2]}
    cfg["train"]["val_every_steps"] = 0
    with caplog.at_level(logging.INFO, logger="gowho"):
        path = train_model(cfg)
    assert path.exists()
    assert any("episode=" in record.getMessage() for record in caplog.records)


def test_episode_training_refuses_weighted_sampling(cfg):
    cfg["train"]["episode"] = {"players": 2, "support": 1, "query_sizes": [1]}
    cfg["train"]["sampling"] = "sqrt"
    with pytest.raises(ValueError, match="train.episode"):
        train_model(cfg)


def test_encoding_can_return_each_stratified_draw(cfg):
    model, spec = load_checkpoint(train_model(cfg), torch.device("cpu"))
    sgfs = [moves_to_sgf(_moves(g)) for g in range(3)]
    kwargs = {"spec": spec, "device": torch.device("cpu"), "samples": 3, "stratified": True}

    draws = encode_sgfs(model, sgfs, return_draws=True, raw=True, **kwargs)
    assert draws.shape == (3, 3, 16)
    averaged = encode_sgfs(model, sgfs, raw=True, **kwargs)
    np.testing.assert_allclose(draws.mean(axis=1), averaged, atol=1e-5)
    unit = encode_sgfs(model, sgfs, return_draws=True, **kwargs)
    np.testing.assert_allclose(np.linalg.norm(unit, axis=-1), 1.0, atol=1e-5)
    # The draws differ from one another, and from the independent sampler's.
    assert not np.allclose(draws[:, 0], draws[:, 1])
    independent = encode_sgfs(
        model, sgfs, raw=True, spec=spec, device=torch.device("cpu"), samples=3
    )
    assert not np.allclose(independent, averaged)


def test_training_writes_its_curves_next_to_the_checkpoint(cfg, tmp_path):
    from gowho.models.curves import CURVES_PNG, HISTORY_CSV

    cfg["train"]["log_every"] = 1
    path = train_model(cfg)
    png, csv = path.parent / CURVES_PNG, path.parent / HISTORY_CSV
    assert png.exists() and png.stat().st_size > 0
    rows = pd.read_csv(csv)
    assert set(rows["kind"]) == {"train", "validation"}
    train = rows[rows["kind"] == "train"]
    assert list(train["step"]) == [1, 2]
    assert train["episode"].isna().all()
    assert (rows.loc[rows["kind"] == "validation", "val_top1"].between(0, 1)).all()


def test_curves_can_be_turned_off(cfg):
    from gowho.models.curves import CURVES_PNG

    cfg["train"]["plot_every_epochs"] = 0
    path = train_model(cfg)
    assert not (path.parent / CURVES_PNG).exists()


def test_a_failing_plot_does_not_stop_training(cfg, monkeypatch, caplog):
    from gowho.models import curves

    def broken(*args, **kwargs):
        raise RuntimeError("no display")

    monkeypatch.setattr(curves, "plot_curves", broken)
    with caplog.at_level(logging.WARNING, logger="gowho"):
        path = train_model(cfg)
    assert path.exists()
    assert "could not write training curves" in caplog.text


def test_episode_loss_is_kept_in_the_history(cfg):
    from gowho.models.curves import HISTORY_CSV

    cfg["train"]["episode"] = {"players": 2, "support": 1, "query_sizes": [1, 2]}
    cfg["train"]["val_every_steps"] = 0
    path = train_model(cfg)
    rows = pd.read_csv(path.parent / HISTORY_CSV)
    assert rows.loc[rows["kind"] == "train", "episode"].notna().all()


def test_a_resumed_run_continues_the_same_curves(cfg):
    from gowho.models.curves import HISTORY_CSV

    first = train_model(cfg)
    cfg["train"]["resume"] = str(first)
    cfg["train"]["max_steps"] = 1
    train_model(cfg)
    train = pd.read_csv(first.parent / HISTORY_CSV).query("kind == 'train'")
    assert list(train["step"]) == [1, 2, 3]


def test_colour_episode_and_alignment_terms_train(cfg, caplog):
    cfg["train"]["episode"] = {
        "players": 2,
        "support": 1,
        "query_sizes": [1, 2],
        "colour_shrinkage": 5.0,
        "align_weight": 0.1,
    }
    cfg["train"]["val_every_steps"] = 0
    with caplog.at_level(logging.INFO, logger="gowho"):
        path = train_model(cfg)
    assert path.exists()
    assert "colour_shrinkage=5.0" in caplog.text


def test_the_is_black_plane_is_where_training_reads_it(cfg):
    from gowho.features import played_channel
    from gowho.models.spec import FeatureSpec, game_frames

    spec = FeatureSpec.from_config(cfg)
    channel = played_channel(spec.history_planes) - 1
    moves = np.array(_moves(0), dtype=np.int16)
    black = game_frames(moves, True, spec, np.random.default_rng(0), augment=False)
    white = game_frames(moves, False, spec, np.random.default_rng(0), augment=False)
    assert black[:, channel].min() == 1.0 and white[:, channel].max() == 0.0


def _external_cnn_store(root, n_players=3, games_each=2, illegal=()):
    """A build-external-shaped store (no ranks); games in ``illegal`` open with a suicide.

    White walls off the 1-1 point and black plays into it, as some servers allow.
    """
    root.mkdir()
    n = n_players * games_each
    games = [_moves(g + 10) for g in range(n)]
    for g in illegal:
        games[g] = games[g].copy()
        games[g][:5] = [5 * 19 + 5, 1, 5 * 19 + 7, 19, 0]
    np.concatenate(games).tofile(root / "moves.u16")
    (np.arange(n + 1, dtype=np.int64) * N_MOVES).tofile(root / "offsets.i64")
    pd.DataFrame(
        {
            "player_id": [f"ogs:p{g // games_each}" for g in range(n)],
            "game_id": [f"x:{g}" for g in range(n)],
            "rank": ["?"] * n,
            "color": ["B" if g % 2 == 0 else "W" for g in range(n)],
            "hd": [0] * n,
            "n_moves": [N_MOVES] * n,
            "player_idx": [g // games_each for g in range(n)],
            "rank_idx": [-1] * n,
        }
    ).to_parquet(root / "meta.parquet", index=False)
    return root


def test_external_players_become_extra_cnn_classes(cfg, tmp_path, caplog):
    cfg["train"].update(
        {
            "extra_store": str(_external_cnn_store(tmp_path / "ogs", illegal=(1,))),
            "extra_players": 2,
            "extra_seed": 0,
        }
    )
    with caplog.at_level(logging.INFO):
        output = train_model(cfg)
    model, _ = load_checkpoint(output, torch.device("cpu"))
    assert model.identity_head.weight.shape == (4, 16)
    ids = torch.load(output, map_location="cpu", weights_only=True)["player_indices"]
    assert ids[:2].tolist() == [0, 1] and (ids[2:] < 0).all()
    assert "dropped as illegal" in caplog.text


def test_legal_rows_drops_records_that_cannot_be_replayed(tmp_path):
    store = GameStore.open(_external_cnn_store(tmp_path / "ogs", illegal=(2, 4)))
    np.testing.assert_array_equal(training.legal_rows(store, np.arange(6)), [0, 1, 3, 5])


def test_rank_loss_ignores_unknown_ranks():
    logits = torch.randn(3, len(RANKS))
    target = torch.tensor([2, -1, 5])
    expected = torch.nn.functional.cross_entropy(logits[[0, 2]], target[[0, 2]])
    torch.testing.assert_close(training.masked_rank_loss(logits, target), expected)
    assert training.masked_rank_loss(logits, torch.full((3,), -1)).item() == 0.0


def test_init_checkpoint_grows_the_identity_head(cfg):
    first = train_model(cfg)
    old = torch.load(first, map_location="cpu", weights_only=True)["model"]
    model = training.build_model(cfg, 5)
    training._load_init(first, model)
    grown = model.state_dict()
    head = "identity_head.weight"
    assert grown[head].shape == (5, 16)
    torch.testing.assert_close(grown[head][:2], old[head])
    for key in old:
        if key != head:
            torch.testing.assert_close(grown[key], old[key])


def test_init_checkpoint_trains_with_extra_players(cfg, tmp_path):
    first = train_model(cfg)
    cfg["train"].update(
        {
            "extra_store": str(_external_cnn_store(tmp_path / "ogs")),
            "extra_players": 3,
            "init_checkpoint": str(first),
            "checkpoint": str(tmp_path / "grown.pt"),
        }
    )
    model, _ = load_checkpoint(train_model(cfg), torch.device("cpu"))
    assert model.identity_head.weight.shape == (5, 16)
