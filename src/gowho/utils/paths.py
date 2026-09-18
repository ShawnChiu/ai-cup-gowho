"""Repository paths.

Everything is derived from the repo root rather than the working directory so
the same config files work on the Linux laptop and the Windows training box.
"""

from __future__ import annotations

from pathlib import Path

#: <repo>/src/gowho/utils/paths.py -> <repo>
REPO_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
CONFIG_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"


def resolve(path: str | Path) -> Path:
    """Resolve a config-supplied path, treating relative ones as repo-relative."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)
