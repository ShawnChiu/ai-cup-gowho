#!/usr/bin/env bash
# Extract the competition archive into data/raw/.
#
#   bash scripts/prepare_data.sh ~/Downloads/aicup2026_go_training\(1\).tar.xz
#
# The archive was authored on macOS, so it carries AppleDouble ._* sidecar files
# that we drop. Expected result: data/raw/training/train_{A,B,C,D,1D..6D}.csv,
# ten files, ~1.36 GB total.
set -euo pipefail

ARCHIVE="${1:?usage: prepare_data.sh <archive.tar.xz>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="$REPO_ROOT/data/raw"

if [[ ! -s "$ARCHIVE" ]]; then
    echo "error: $ARCHIVE is missing or empty (is the download still running?)" >&2
    exit 1
fi

mkdir -p "$RAW_DIR"
echo "extracting $ARCHIVE -> $RAW_DIR"
tar -xf "$ARCHIVE" -C "$RAW_DIR" --exclude '._*' 2>/dev/null

n=$(find "$RAW_DIR/training" -maxdepth 1 -name 'train_*.csv' | wc -l)
echo "done: $n csv files"
[[ "$n" -eq 10 ]] || echo "warning: expected 10 files, found $n" >&2
du -sh "$RAW_DIR/training"
