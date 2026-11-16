"""Checkpoint weight averaging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gowho.features import NUM_CHANNELS  # noqa: E402
from gowho.models.averaging import average_checkpoints  # noqa: E402
from gowho.models.inference import encode_sgfs, load_checkpoint  # noqa: E402
from gowho.models.model import GoWhoModel  # noqa: E402
from gowho.models.spec import FeatureSpec  # noqa: E402

KWARGS = {
    "in_channels": NUM_CHANNELS,
    "embedding_dim": 16,
    "cnn_channels": 8,
    "cnn_blocks": 1,
    "transformer_layers": 1,
    "transformer_heads": 4,
    "transformer_ffn": 32,
    "max_plies": 4,
}


@pytest.fixture
def base(tmp_path) -> Path:
    torch.manual_seed(0)
    model = GoWhoModel(n_players=5, **KWARGS)
    path = tmp_path / "base.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_kwargs": KWARGS,
            "features": FeatureSpec(k_plies=4).as_dict(),
            "player_indices": torch.arange(5),
            "step": 1,
            "epoch": 1,
            "optimizer": {},
        },
        path,
    )
    return path


def _shifted(base: Path, tmp_path: Path, name: str, delta: float) -> Path:
    checkpoint = torch.load(base, map_location="cpu", weights_only=True)
    checkpoint["model"] = {
        k: v + delta if v.is_floating_point() else v for k, v in checkpoint["model"].items()
    }
    path = tmp_path / name
    torch.save(checkpoint, path)
    return path


def test_average_is_the_mean_and_loads(base, tmp_path):
    a = _shifted(base, tmp_path, "a.pt", 0.0)
    b = _shifted(base, tmp_path, "b.pt", 0.02)
    averaged = average_checkpoints([a, b])
    original = torch.load(base, map_location="cpu", weights_only=True)["model"]
    for key, value in averaged["model"].items():
        if value.is_floating_point():
            torch.testing.assert_close(value, original[key] + 0.01)
        else:
            assert torch.equal(value, original[key])
    assert "optimizer" not in averaged and len(averaged["averaged_from"]) == 2
    out = tmp_path / "avg.pt"
    torch.save(averaged, out)
    model, spec = load_checkpoint(out, torch.device("cpu"))
    sgf = "(;SZ[19]HD[0];B[pd];W[dp];B[pp];W[dd];B[fq];W[cn])"
    emb = encode_sgfs(model, [sgf], spec=spec, device=torch.device("cpu"))
    assert np.isfinite(emb).all()


def test_mismatched_checkpoints_are_refused(base, tmp_path):
    a = _shifted(base, tmp_path, "a.pt", 0.0)
    other = torch.load(a, map_location="cpu", weights_only=True)
    other["player_indices"] = other["player_indices"][:-1]
    b = tmp_path / "b.pt"
    torch.save(other, b)
    with pytest.raises(ValueError):
        average_checkpoints([a, b])
    with pytest.raises(ValueError):
        average_checkpoints([a])
