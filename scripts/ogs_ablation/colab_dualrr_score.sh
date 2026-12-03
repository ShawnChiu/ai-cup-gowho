#!/usr/bin/env bash
# B171 S9b（autopilot state/plan.md）：雙流重排器 --score-only，Colab L4（和原版打分同一種後端）。
# 前提：S9a 的 runs/b171/dualrr/final.pt、chain_2 與 build_sbase 產生的 runs/b171/pipe/b135_bundle/{ens135,sbase}_{val,test}.npz。
# 在桌機 Arch WSL 執行：wsl -d archlinux -- bash /mnt/d/Project/ai-cup-gowho/runs/b171/colab_dualrr_score.sh
# 輸出：自我檢查 runs/b171/dualrr_selfcheck/dualrr_val.npz（對原 runs/b160_dualrerank_25k/dualrr_val.npz），
#       無 OGS 版 runs/b171/pipe/b160_dualrerank_25k/dualrr_{val,test}.npz（eval165 經 map.json 讀這裡）。
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

DESK="/mnt/d/Project/ai-cup-gowho"
R="$DESK/runs/b171"
SESS="b171-dualrr-score"
SSHKEY="$HOME/.ssh/id_ed25519_colab"
NEED=(runs/b171/dualrr/final.pt runs/b171/nexthead/final.pt runs/b171/b63c/final.pt runs/b171/b80/final.pt
      runs/b171/pipe/b135_bundle/ens135_val.npz runs/b171/pipe/b135_bundle/ens135_test.npz
      runs/b171/pipe/b135_bundle/sbase_val.npz runs/b171/pipe/b135_bundle/sbase_test.npz)
for f in "${NEED[@]}"; do [[ -f "$DESK/$f" ]] || { echo "缺 $f"; exit 1; }; done

pull() {
  mkdir -p "$R/dualrr_selfcheck" "$R/pipe/b160_dualrerank_25k"
  colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -cf - -C /content/b171/selfcheck ." 2>/dev/null | tar -xf - -C "$R/dualrr_selfcheck" 2>/dev/null || true
  colab ssh -i "$SSHKEY" -s "$SESS" -- "tar -cf - -C /content/b171/out ." 2>/dev/null | tar -xf - -C "$R/pipe/b160_dualrerank_25k" 2>/dev/null || true
  colab ssh -i "$SSHKEY" -s "$SESS" -- "cat /content/b171/dualrr_score.log" > "$R/dualrr_score.log.tmp" 2>/dev/null \
    && mv "$R/dualrr_score.log.tmp" "$R/dualrr_score.log" || true
}
cleanup() { pull; colab stop -s "$SESS" || true; }

for i in $(seq 1 12); do
  colab new -s "$SESS" --gpu L4 && break
  [[ $i == 12 ]] && { echo "L4 拿不到，放棄"; exit 1; }
  echo "[$(date '+%m-%d %H:%M:%S')] L4 第 $i 次沒拿到，10 分後重試"; sleep 600
done
trap cleanup EXIT

echo "[$(date '+%m-%d %H:%M:%S')] 上傳程式、評分集、原版自我檢查用的檔..."
tar -cf - -C "$DESK" \
  pyproject.toml src configs data/interim/v2/eval_v2_big \
  scripts/dual_rerank/train_dual_rerank.py scripts/dual_rerank/model_dual_rerank.py runs/b171/dualrr/colab_runner_noogs_score.py \
  runs/b160_dualrerank_25k/final.pt runs/b84_head/nexthead/final.pt runs/moveseq_nextmove_arc12/final.pt runs/moveseq_nextmove_hd1/final.pt \
  runs/b135_bundle/ens135_val.npz runs/b135_bundle/sbase_val.npz \
| colab ssh -i "$SSHKEY" -s "$SESS" -- "mkdir -p /content/gowho && tar -xf - -C /content/gowho"

echo "[$(date '+%m-%d %H:%M:%S')] 上傳 b171 的模型與候選池到 /content/b171（編碼器放在原相對路徑）..."
tar -cf - -C "$DESK" \
  --transform 's#^runs/b171/nexthead/#runs/b84_head/nexthead/#' \
  --transform 's#^runs/b171/b63c/#runs/moveseq_nextmove_arc12/#' \
  --transform 's#^runs/b171/b80/#runs/moveseq_nextmove_hd1/#' \
  --transform 's#^runs/b171/dualrr/#dualrr/#' \
  --transform 's#^runs/b171/pipe/b135_bundle/#b135_bundle/#' \
  "${NEED[@]}" \
| colab ssh -i "$SSHKEY" -s "$SESS" -- "mkdir -p /content/b171 && tar -xf - -C /content/b171 && find /content/b171 -type f | sort && nvidia-smi --query-gpu=name --format=csv,noheader"

colab exec -s "$SESS" --timeout 3600 -f "$R/dualrr/colab_runner_noogs_score.py"
pull
grep -q "B171 DUALRR SCORE COMPLETE" "$R/dualrr_score.log"
ls -l "$R/dualrr_selfcheck" "$R/pipe/b160_dualrerank_25k"
echo "[$(date '+%m-%d %H:%M:%S')] B171 S9b 完成"
