#!/usr/bin/env bash
# B171 S9a（autopilot state/plan.md）：雙流重排器 25k 拿掉 OGS，兩段訓練都在 Colab L4 跑（不打分）。
# 在桌機 Arch WSL 執行：wsl -d archlinux -- bash /mnt/d/Project/ai-cup-gowho/runs/b171/colab_dualrr.sh
# 照 scripts/dual_rerank/desk_run_plan_b25k.sh 的做法（前景 BUSY kernel、結束時救回輸出並停掉 session），差別：
#   - 不上傳 data/processed/ogs，runner 不加 --use-ogs；
#   - 凍結的三個編碼器上傳 b171 版，放在 train_dual_rerank.py:364-367 寫死的原路徑；
#   - 先等桌機 chain_1 的 S4 完成（S2 老師、S3 B63c、S4 B80 都在）才開 session。
# 輸出拉回 /mnt/d/Project/ai-cup-gowho/runs/b171/{dualrr_s1,dualrr}/。
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

DESK="/mnt/d/Project/ai-cup-gowho"
JOBLOG="/mnt/d/Project/gowho-autopilot/jobs/b171-s1-s5/log.txt"
SESS="b171-dualrr-noogs"
SSHKEY="$HOME/.ssh/id_ed25519_colab"
R="$DESK/runs/b171"
[[ -f "$SSHKEY" ]] || ssh-keygen -t ed25519 -N "" -f "$SSHKEY" >/dev/null

echo "[$(date '+%m-%d %H:%M:%S')] 等 chain_1 的 S4 完成（$JOBLOG 出現 '=== S4 done'）..."
for _ in $(seq 1 240); do
  if grep -q '^=== S4 done' "$JOBLOG" 2>/dev/null && [[ -f $R/nexthead/final.pt && -f $R/b63c/final.pt && -f $R/b80/final.pt ]]; then break; fi
  sleep 240
done
grep -q '^=== S4 done' "$JOBLOG" || { echo "等了 16 小時 S4 還沒完成，放棄"; exit 1; }
echo "[$(date '+%m-%d %H:%M:%S')] S4 已完成，開始"
md5sum $R/nexthead/final.pt $R/b63c/final.pt $R/b80/final.pt | tee "$R/dualrr_upload_md5.txt"

pull() {
  for d in dualrr_s1 dualrr; do
    mkdir -p "$R/$d"
    colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -cf - -C /content/gowho/runs/b171/$d ." 2>/dev/null | tar -xf - -C "$R/$d" 2>/dev/null || true
  done
  colab ssh -i "$SSHKEY" -s "$SESS" -- "cat /content/gowho/runs/b171/dualrr_noogs.log" > "$R/dualrr_noogs.log.tmp" 2>/dev/null \
    && mv "$R/dualrr_noogs.log.tmp" "$R/dualrr_noogs.log" || true
}
cleanup() {
  echo "[$(date '+%m-%d %H:%M:%S')] 停 session 前最後一次拉回輸出..."
  pull
  echo "[$(date '+%m-%d %H:%M:%S')] 停掉 Colab session $SESS..."
  colab stop -s "$SESS" || true
}

echo "[$(date '+%m-%d %H:%M:%S')] 開 Colab GPU（$SESS：L4，原配方也是 L4）..."
# 不退到 T4（T4 沒有 bf16，後端會和原版不同）；L4 拿不到就每 10 分重試，最多 12 次
for i in $(seq 1 12); do
  colab new -s "$SESS" --gpu L4 && break
  [[ $i == 12 ]] && { echo "L4 拿不到，放棄"; exit 1; }
  echo "[$(date '+%m-%d %H:%M:%S')] L4 第 $i 次沒拿到，10 分後重試"; sleep 600
done
trap cleanup EXIT

echo "[$(date '+%m-%d %H:%M:%S')] 上傳程式、切分與 b171 編碼器（放在原路徑）..."
tar -cf - -C "$DESK" \
  --transform 's#^runs/b171/nexthead/#runs/b84_head/nexthead/#' \
  --transform 's#^runs/b171/b63c/#runs/moveseq_nextmove_arc12/#' \
  --transform 's#^runs/b171/b80/#runs/moveseq_nextmove_hd1/#' \
  pyproject.toml src configs data/interim/splits_v2.csv \
  scripts/dual_rerank/train_dual_rerank.py scripts/dual_rerank/model_dual_rerank.py \
  runs/b171/dualrr/colab_runner_noogs_train.py \
  runs/b171/nexthead/final.pt runs/b171/b63c/final.pt runs/b171/b80/final.pt \
| colab ssh -i "$SSHKEY" -s "$SESS" -- "mkdir -p /content/gowho && tar -xf - -C /content/gowho"
colab ssh -i "$SSHKEY" -s "$SESS" -- "cd /content/gowho/runs && md5sum b84_head/nexthead/final.pt moveseq_nextmove_arc12/final.pt moveseq_nextmove_hd1/final.pt" | tee "$R/dualrr_remote_md5.txt"
paste <(awk '{print $1}' "$R/dualrr_upload_md5.txt") <(awk '{print $1}' "$R/dualrr_remote_md5.txt") | awk '$1!=$2{exit 1}' \
  || { echo "錯誤：上傳的編碼器 md5 不符"; exit 1; }

echo "[$(date '+%m-%d %H:%M:%S')] 上傳官方 train store（不含 ogs）..."
tar -cf - -C "$DESK" \
  data/processed/train/meta.parquet data/processed/train/moves.u16 data/processed/train/offsets.i64 \
| colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -xf - -C /content/gowho && test ! -e /content/gowho/data/processed/ogs && echo 'ogs 不存在（OK）' && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"

( while sleep 4500; do pull; echo "[$(date '+%m-%d %H:%M:%S')] 已備份"; done ) &
BKP_PID=$!

echo "[$(date '+%m-%d %H:%M:%S')] 前景 kernel 執行兩段訓練..."
colab exec -s "$SESS" --timeout 3600 -f "$R/dualrr/colab_runner_noogs_train.py"

kill "$BKP_PID" 2>/dev/null || true
pull
ls -lh "$R/dualrr_s1" "$R/dualrr" || true
if grep -q "OGS players" "$R/dualrr_noogs.log"; then echo "錯誤：log 有 OGS players"; exit 1; fi
grep -q "B171 DUALRR NOOGS TRAIN COMPLETE" "$R/dualrr_noogs.log"
echo "[$(date '+%m-%d %H:%M:%S')] B171 S9a 完成，輸出在 $R/dualrr"
