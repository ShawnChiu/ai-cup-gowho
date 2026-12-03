#!/usr/bin/env bash
# B171 S8（autopilot state/plan.md）：MFA-Conformer v1 拿掉 OGS，三階段都在 Colab TPU v5e-1 跑。
# 在桌機 Arch WSL 執行：wsl -d archlinux -- bash /mnt/d/Project/ai-cup-gowho/runs/b171/colab_mfa.sh
# 照 scripts/mfa_conformer/desk_run_plan_c_all12.sh 的做法（前景 BUSY kernel、定時備份、結束時救回輸出並停掉 session），
# 差別：只上傳官方 train store，不上傳 data/processed/ogs（jax_mfa.py:657 只要 ogs 目錄存在就會載入 OGS）。
# 輸出拉回 /mnt/d/Project/ai-cup-gowho/runs/b171/mfa_v1/（pretrain/、arcface/、arcface/enrolled/）。
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

DESK="/mnt/d/Project/ai-cup-gowho"
OUT="$DESK/runs/b171/mfa_v1"
SESS="b171-mfa-noogs"
SSHKEY="$HOME/.ssh/id_ed25519_colab"
mkdir -p "$OUT"
[[ -f "$SSHKEY" ]] || ssh-keygen -t ed25519 -N "" -f "$SSHKEY" >/dev/null

pull() {
  colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -cf - -C /content/gowho/runs/b171/mfa_v1 ." 2>/dev/null | tar -xf - -C "$OUT" 2>/dev/null || true
  colab ssh -i "$SSHKEY" -s "$SESS" -- "cat /content/gowho/runs/b171/mfa_noogs.log" > "$DESK/runs/b171/mfa_noogs.log.tmp" 2>/dev/null \
    && mv "$DESK/runs/b171/mfa_noogs.log.tmp" "$DESK/runs/b171/mfa_noogs.log" || true
}
cleanup() {
  echo "[$(date '+%H:%M:%S')] 停 session 前最後一次拉回輸出..."
  pull
  echo "[$(date '+%H:%M:%S')] 停掉 Colab session $SESS..."
  colab stop -s "$SESS" || true
}
trap cleanup EXIT

echo "[$(date '+%H:%M:%S')] 開 Colab TPU V5E1（$SESS）..."
colab new -s "$SESS" --tpu V5E1

echo "[$(date '+%H:%M:%S')] 上傳程式與評分集..."
tar -cf - -C "$DESK" \
  pyproject.toml src configs \
  data/interim/splits_v2.csv data/interim/v2/eval_v2_big data/interim/official2 \
  scripts/mfa_conformer/jax_mfa.py runs/b171/mfa/colab_runner_noogs.py \
| colab ssh -i "$SSHKEY" -s "$SESS" -- "mkdir -p /content/gowho && tar -xf - -C /content/gowho"

echo "[$(date '+%H:%M:%S')] 上傳官方 train store（不含 ogs）..."
tar -cf - -C "$DESK" \
  data/processed/train/meta.parquet data/processed/train/moves.u16 data/processed/train/offsets.i64 \
| colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -xf - -C /content/gowho && test ! -e /content/gowho/data/processed/ogs && echo 'ogs 不存在（OK）'"

# 每 75 分鐘把目前的輸出（含 *_latest.pkl）拉回本機
( while sleep 4500; do pull; echo "[$(date '+%H:%M:%S')] 已備份到 $OUT"; done ) &
BKP_PID=$!

echo "[$(date '+%H:%M:%S')] 前景 kernel 執行三階段..."
colab exec -s "$SESS" --timeout 3600 -f "$DESK/runs/b171/mfa/colab_runner_noogs.py"

kill "$BKP_PID" 2>/dev/null || true
pull
ls -lh "$OUT" "$OUT/arcface" "$OUT/arcface/enrolled" 2>/dev/null || true
if grep -q "^OGS extra:" "$DESK/runs/b171/mfa_noogs.log"; then echo "錯誤：log 有 OGS extra"; exit 1; fi
grep -q "B171 MFA NOOGS COMPLETE" "$DESK/runs/b171/mfa_noogs.log"
echo "[$(date '+%H:%M:%S')] B171 S8 完成，輸出在 $OUT"
