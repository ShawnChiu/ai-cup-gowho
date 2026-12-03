"""Config plumbing that lives in the CLI rather than in a command."""

from gowho.cli import apply_run_name
from gowho.utils.config import Config


def _cfg() -> Config:
    return Config(
        {
            "run": {"name": "baseline-01"},
            "train": {
                "log_file": "data/processed/checkpoints/baseline_cnn.log",
                "checkpoint_dir": "data/processed/checkpoints/baseline_cnn",
                "checkpoint": "data/processed/checkpoints/baseline_cnn.pt",
            },
        }
    )


def test_run_name_redirects_every_output():
    cfg = _cfg()
    apply_run_name(cfg, explicit=set())

    assert cfg["train"]["log_file"] == "runs/baseline-01/train.log"
    assert cfg["train"]["checkpoint_dir"] == "runs/baseline-01/checkpoints"
    assert cfg["train"]["checkpoint"] == "runs/baseline-01/final.pt"


def test_an_explicit_override_beats_the_run_name():
    cfg = _cfg()
    cfg["train"]["checkpoint"] = "/tmp/mine.pt"
    apply_run_name(cfg, explicit={"train.checkpoint"})

    assert cfg["train"]["checkpoint"] == "/tmp/mine.pt"
    # The keys that were not overridden still follow the name.
    assert cfg["train"]["log_file"] == "runs/baseline-01/train.log"


def test_no_run_name_leaves_the_config_alone():
    cfg = _cfg()
    del cfg["run"]
    apply_run_name(cfg, explicit=set())

    assert cfg["train"]["checkpoint"] == "data/processed/checkpoints/baseline_cnn.pt"
