#!/usr/bin/env bash
# Push the packed store and the local eval sets to the training box.
#
#   bash scripts/sync_to_trainer.sh user@windows-box [remote-repo-path]
#
# Only the packed data moves (~440 MB + ~120 MB of mock eval sets); the raw CSVs
# stay on the machine that packed them. Code travels through git, not this script.
set -euo pipefail

REMOTE="${1:?usage: sync_to_trainer.sh <user@host> [remote-repo-path]}"
REMOTE_PATH="${2:-ai_cup_gowho}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

for dir in data/processed/train data/interim; do
    [[ -d "$REPO_ROOT/$dir" ]] || { echo "missing $dir -- run 'make dataset' first" >&2; exit 1; }
done

echo "syncing packed data -> $REMOTE:$REMOTE_PATH"
rsync -avh --progress \
    "$REPO_ROOT/data/processed/train" \
    "$REMOTE:$REMOTE_PATH/data/processed/"
rsync -avh --progress \
    "$REPO_ROOT/data/interim/" \
    "$REMOTE:$REMOTE_PATH/data/interim/"

echo "done. on the training box:  python -m gowho.cli train --config configs/baseline_cnn.yaml"
