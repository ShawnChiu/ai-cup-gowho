#!/usr/bin/env bash
# Autonomous desktop Arch-WSL controller for Plan B Resume (step 9842 -> 24842 full cosine decay).
# Zero desktop GPU usage; keeps Colab kernel BUSY; auto-downloads outputs and auto-stops VM on exit!
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

WORK="$HOME/gowho_colab"
DESK="/mnt/d/Project/ai-cup-gowho"
OUT="$WORK/out_b25k"
SESS="desk-b25k"
SSHKEY="$HOME/.ssh/id_ed25519_colab"
mkdir -p "$OUT"
[[ -f "$SSHKEY" ]] || ssh-keygen -t ed25519 -N "" -f "$SSHKEY" >/dev/null

cleanup() {
  echo "[$(date '+%H:%M:%S')] Stopping Colab session $SESS..."
  colab stop -s "$SESS" || true
}
trap cleanup EXIT

echo "[$(date '+%H:%M:%S')] Provisioning Colab GPU ($SESS: L4 preferred, fallback T4 high-mem)..."
colab new -s "$SESS" --gpu L4 || colab new -s "$SESS" --gpu T4 --high-mem

echo "[$(date '+%H:%M:%S')] Uploading code & checkpoints from $WORK..."
tar -cf - -C "$WORK" \
  pyproject.toml src configs \
  data/interim/splits_v2.csv data/interim/v2/eval_v2_big data/interim/official2 \
  runs/b160_dualrerank runs/b135_bundle \
  runs/b84_head/nexthead/final.pt runs/moveseq_nextmove_arc12/final.pt runs/moveseq_nextmove_hd1/final.pt \
| colab ssh -i "$SSHKEY" -s "$SESS" -- "mkdir -p /content/gowho && tar -xf - -C /content/gowho"

echo "[$(date '+%H:%M:%S')] Uploading raw train & ogs stores (read-only from $DESK)..."
tar -cf - -C "$DESK" \
  data/processed/train/meta.parquet data/processed/train/moves.u16 data/processed/train/offsets.i64 \
  data/processed/ogs/meta.parquet data/processed/ogs/moves.u16 data/processed/ogs/offsets.i64 \
| colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -xf - -C /content/gowho && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"

echo "[$(date '+%H:%M:%S')] Running Plan B 25k resume in foreground BUSY kernel..."
colab exec -s "$SESS" --timeout 3600 -f "$WORK/runs/b160_dualrerank/colab_runner_b25k.py"

echo "[$(date '+%H:%M:%S')] Downloading Plan B 25k outputs to $OUT..."
colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -cf - -C /content/gowho/runs/b160_dualrerank_25k dualrr_val.npz dualrr_test.npz dualrr_pub2.npz dualrr_priv2.npz final.pt train.log" \
| tar -xf - -C "$OUT"
ls -lh "$OUT"
echo "[$(date '+%H:%M:%S')] PLAN B 25K COMPLETE & SAVED TO $OUT!"
