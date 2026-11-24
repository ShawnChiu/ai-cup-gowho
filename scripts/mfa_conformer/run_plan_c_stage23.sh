#!/usr/bin/env bash
set -euo pipefail
[[ -f /content/tpu.env ]] && source /content/tpu.env
cd /content/gowho

OUT=/content/gowho/runs/c1_mfaconformer/out_v1
CACHE=/content/mfa_cache
mkdir -p "$OUT/arcface" "$CACHE"

echo "=== [2/3] Stage 2: Bidirectional MFA + ASP (Mean+Std) + ArcFace (7 epochs cosine -> full convergence by 08:50) ==="
python3 -u runs/c1_mfaconformer/jax_mfa.py \
  --stage arcface \
  --data-root /content/gowho/data \
  --out-dir "$OUT/arcface" \
  --cache-dir "$CACHE" \
  --init-ckpt "$OUT/pretrain/pretrain_final.pkl" \
  --dim 320 --layers 8 --heads 8 --ffn 1280 --mfa-dim 512 --emb-dim 320 \
  --epochs 7 --batch-size 128 --lr 3e-4 --warmup 800 \
  --extra-per-epoch 874297 --seed 42

echo "=== [3/3] Stage 3: Per-Pool Gallery Enrollment (S=300 on val, test, pub2, priv2) ==="
python3 -u runs/c1_mfaconformer/jax_mfa.py \
  --stage enroll \
  --data-root /content/gowho/data \
  --out-dir "$OUT/arcface" \
  --cache-dir "$CACHE" \
  --init-ckpt "$OUT/arcface/arcface_final.pkl" \
  --dim 320 --layers 8 --heads 8 --ffn 1280 --mfa-dim 512 --emb-dim 320 \
  --batch-size 128 --enroll-steps 300 --enroll-pools val test pub2 priv2 --seed 42

echo "=== PLAN C COMPLETE ==="
