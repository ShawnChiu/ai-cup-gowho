"""End-to-end check of the train -> checkpoint -> encode path on a tiny store."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from gowho.data import RANKS  # noqa: E402
from gowho.models.inference import encode_sgfs, load_checkpoint  # noqa: E402
from gowho.models.spec import FeatureSpec  # noqa: E402
from gowho.models.training import train_model  # noqa: E402
from gowho.sgf import moves_to_sgf  # noqa: E402
from gowho.utils.config import Config  # noqa: E402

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
                "checkpoint_every_steps": 0,
                "checkpoint_dir": str(tmp_path / "ckpt"),
                "checkpoint": str(tmp_path / "ckpt" / "model.pt"),
            },
        }
    )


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
