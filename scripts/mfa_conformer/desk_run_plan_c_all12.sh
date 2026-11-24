#!/usr/bin/env bash
# Autonomous desktop Arch-WSL controller for Plan C ALL-8007-Player 12-Epoch + Enroll (pub2, priv2).
# Zero desktop GPU usage; fresh 12-24h Colab TPU v5e-1 uptime clock; auto-backup + auto-stop!
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

WORK="$HOME/gowho_colab"
DESK="/mnt/d/Project/ai-cup-gowho"
OUT="$WORK/out_c_all12"
SESS="desk-tpu-all12"
SSHKEY="$HOME/.ssh/id_ed25519_colab"
mkdir -p "$OUT"
[[ -f "$SSHKEY" ]] || ssh-keygen -t ed25519 -N "" -f "$SSHKEY" >/dev/null

cleanup() {
  echo "[$(date '+%H:%M:%S')] Attempting final rescue download before stopping $SESS..."
  colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -cf - -C /content/gowho/runs/c1_mfaconformer/out_all12 ." 2>/dev/null | tar -xf - -C "$OUT" 2>/dev/null || true
  echo "[$(date '+%H:%M:%S')] Stopping Colab session $SESS..."
  colab stop -s "$SESS" || true
}
trap cleanup EXIT

echo "[$(date '+%H:%M:%S')] Provisioning fresh Colab TPU V5E1 ($SESS)..."
colab new -s "$SESS" --tpu V5E1

echo "[$(date '+%H:%M:%S')] Uploading code & pretrain_final.pkl from $WORK..."
tar -cf - -C "$WORK" \
  pyproject.toml src configs \
  data/interim/splits_v2.csv data/interim/v2/eval_v2_big data/interim/official2 \
  runs/c1_mfaconformer/jax_mfa.py runs/c1_mfaconformer/out_v1/pretrain/pretrain_final.pkl \
| colab ssh -i "$SSHKEY" -s "$SESS" -- "mkdir -p /content/gowho && tar -xf - -C /content/gowho"

echo "[$(date '+%H:%M:%S')] Uploading raw train & ogs stores (read-only from $DESK)..."
tar -cf - -C "$DESK" \
  data/processed/train/meta.parquet data/processed/train/moves.u16 data/processed/train/offsets.i64 \
  data/processed/ogs/meta.parquet data/processed/ogs/moves.u16 data/processed/ogs/offsets.i64 \
| colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -xf - -C /content/gowho"

# Background periodic backup of arcface_latest.pkl every 75 min while training runs
(
  while sleep 4500; do
    colab ssh -i "$SSHKEY" -s "$SESS" -- "cat /content/gowho/runs/c1_mfaconformer/out_all12/arcface_latest.pkl" > "$OUT/arcface_latest.pkl.tmp" 2>/dev/null \
      && mv "$OUT/arcface_latest.pkl.tmp" "$OUT/arcface_latest.pkl" \
      && echo "[$(date '+%H:%M:%S')] Backed up arcface_latest.pkl to $OUT" || true
  done
) &
BKP_PID=$!

echo "[$(date '+%H:%M:%S')] Running Plan C ALL-12 in foreground BUSY kernel..."
colab exec -s "$SESS" --timeout 3600 -f "$WORK/runs/c1_mfaconformer/colab_runner_plan_c_all12.py"

kill "$BKP_PID" 2>/dev/null || true
echo "[$(date '+%H:%M:%S')] Downloading all Plan C ALL-12 outputs to $OUT..."
colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -cf - -C /content/gowho/runs/c1_mfaconformer/out_all12 ." | tar -xf - -C "$OUT"
ls -lh "$OUT" "$OUT/enrolled" 2>/dev/null || true
echo "[$(date '+%H:%M:%S')] PLAN C ALL-12 COMPLETE & SAVED TO $OUT!"
