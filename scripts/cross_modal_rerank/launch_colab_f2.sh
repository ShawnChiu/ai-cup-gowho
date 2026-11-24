#!/usr/bin/env bash
# Autonomous Colab GPU controller for Issue #198 F2 (Cross-Modal MFA+B63c+B80+Entropy Reranker).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

ROOT="${GOWHO_ROOT:-/home/shawn/Projects/ai_cup_gowho}"
OUT="$ROOT/runs/f2_cm_rerank/out_v1"
SESS="plan-f2-cmrr"
SSHKEY="$HOME/.ssh/id_ed25519_colab_f2"
mkdir -p "$OUT"
[[ -f "$SSHKEY" ]] || ssh-keygen -t ed25519 -N "" -f "$SSHKEY" >/dev/null

cleanup() {
  echo "[$(date '+%H:%M:%S')] Rescue-downloading Plan F2 outputs before stopping $SESS..."
  colab ssh -i "$SSHKEY" -s "$SESS" -- \
    "tar -cf - -C /content/gowho/runs/f2_cm_rerank/out_v1 . && true" 2>/dev/null \
    | tar -xf - -C "$OUT" 2>/dev/null || true
  colab ssh -i "$SSHKEY" -s "$SESS" -- \
    "cat /content/gowho/runs/f2_cm_rerank/plan_f2.log" > "$ROOT/runs/f2_cm_rerank/colab_plan_f2.log" 2>/dev/null || true
  echo "[$(date '+%H:%M:%S')] Stopping Colab session $SESS..."
  colab stop -s "$SESS" || true
}
trap cleanup EXIT

echo "[$(date '+%H:%M:%S')] Provisioning Colab GPU ($SESS: A100 preferred, fallback L4)..."
colab new -s "$SESS" --gpu A100 || colab new -s "$SESS" --gpu L4

echo "[$(date '+%H:%M:%S')] Uploading code, eval pools & frozen teachers to $SESS..."
tar -cf - -C "$ROOT" \
  pyproject.toml src configs \
  data/interim/splits_v2.csv data/interim/v2/eval_v2_big data/interim/official2 \
  runs/f2_cm_rerank/mfa_pytorch.py runs/f2_cm_rerank/model_cm_rerank.py \
  runs/f2_cm_rerank/train_cm_rerank.py runs/f2_cm_rerank/colab_runner_f2.py \
  runs/b135_bundle runs/final_grand/cand_pool_tier2 \
  runs/b84_head/nexthead/final.pt runs/moveseq_nextmove_arc12/final.pt runs/moveseq_nextmove_hd1/final.pt \
  runs/c1_mfaconformer/out_v1/arcface/arcface_final.pkl \
| colab ssh -i "$SSHKEY" -s "$SESS" -- "mkdir -p /content/gowho && tar -xf - -C /content/gowho"

echo "[$(date '+%H:%M:%S')] Uploading raw train & ogs GameStores to $SESS..."
tar -cf - -C "$ROOT" \
  data/processed/train/meta.parquet data/processed/train/moves.u16 data/processed/train/offsets.i64 \
  data/processed/ogs/meta.parquet data/processed/ogs/moves.u16 data/processed/ogs/offsets.i64 \
| colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -xf - -C /content/gowho && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"

echo "[$(date '+%H:%M:%S')] Running Plan F2 in foreground BUSY kernel..."
colab exec -s "$SESS" --timeout 7200 -f "$ROOT/runs/f2_cm_rerank/colab_runner_f2.py"

echo "[$(date '+%H:%M:%S')] Downloading Plan F2 outputs to $OUT..."
colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -cf - -C /content/gowho/runs/f2_cm_rerank/out_v1 ." | tar -xf - -C "$OUT"
colab ssh -i "$SSHKEY" -s "$SESS" -- "cat /content/gowho/runs/f2_cm_rerank/plan_f2.log" > "$ROOT/runs/f2_cm_rerank/colab_plan_f2.log" || true
ls -lh "$OUT"
echo "[$(date '+%H:%M:%S')] PLAN F2 COMPLETE & SAVED TO $OUT!"
