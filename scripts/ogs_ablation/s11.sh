#!/bin/bash
# B171 S11（autopilot state/plan.md S11，只描述）：舊題格式上無 OGS 的 B63c'（S3）、B80'（S4）。
#  (a) eval_old val／test（configs/eval_old.yaml：50 選 1、黑棋 100 盤 gallery、題目 5／10／15／20 盤）：
#      無 OGS 兩個模型＋原版有 OGS 兩個模型（moveseq_nextmove_arc12、moveseq_nextmove_hd1）同一支 moveseq-eval 打分，結果看 log 的 Score 行。
#  (b) 官方舊題 pub_／priv_：照 origin/dev scripts/final_assembly/run_old_questions.sh，只把權重換成 S3／S4、
#      B80' 的分池微調拿掉 OGS（原版 HD1 含 train.extra_store=data/processed/ogs）；build_old_questions.py 出 800 列，
#      cmp_old.py 算和 Tier-3 上傳檔舊題列的第 1 名相同比例（不用任何答案；official1 的 answers.csv 只是佔位，log 裡的分數不看）。
# 輸出 runs/b171/old/，已存在的步驟跳過。
set -euo pipefail
cd /d/Project/ai-cup-gowho
PY=/c/Users/Shawn/miniforge3/envs/gowho/python.exe
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONPATH=/d/Project/ai-cup-gowho/src
R=runs/b171
O=$R/old
mkdir -p $O
MS="--config configs/moveseq.yaml"
HD1="--set seed=12 --set train.max_handicap=1 --set train.feature_cache=data/processed/moveseq_features_hd1.npy"
TIER3=runs/submissions/20261124_grand_tier3_f1ppr2.csv

ev() {  # 標籤 checkpoint out_dir run_on 輸出
  if [ -f "$5" ]; then echo "== skip $5"; return; fi
  echo "== eval $1 $3 $4 $(date)"
  $PY -m gowho.cli moveseq-eval $MS --set train.checkpoint=$2 --set eval.out_dir=$3 --set eval.run_on=$4 \
    --set eval.scores_path=$5.tmp.npz
  mv $5.tmp.npz $5
}

echo "=== S11a start $(date)"
for s in val test; do
  ev b63c_noogs $R/b63c/final.pt data/interim/v2/eval_old $s $O/evold_b63c_noogs_$s.npz
  ev b80_noogs $R/b80/final.pt data/interim/v2/eval_old $s $O/evold_b80_noogs_$s.npz
  ev b63c_ogs runs/moveseq_nextmove_arc12/final.pt data/interim/v2/eval_old $s $O/evold_b63c_ogs_$s.npz
  ev b80_ogs runs/moveseq_nextmove_hd1/final.pt data/interim/v2/eval_old $s $O/evold_b80_ogs_$s.npz
done
echo "=== S11a done $(date)"

echo "=== S11b start $(date)"
[ -f data/interim/official1/priv/answers.csv ] || { echo "缺 data/interim/official1（先跑 prep_official1.py）"; exit 1; }
for s in pub priv; do
  ev b63c_noogs $R/b63c/final.pt data/interim/official1 $s $O/b63c_$s.npz
  en=$R/old_b80_${s}_s300
  if [ -f $en/final.pt ]; then echo "== skip enroll $en"; else
    echo "== enroll $en $(date)"
    $PY -m gowho.cli moveseq-train $MS $HD1 --set run.name=b171/old_b80_${s}_s300 \
      --set train.learning_rate=0.0001 --set train.warmup_steps=200 --set train.lr_schedule=none \
      --set train.eval_every_epochs=0 --set train.log_every=100 \
      --set train.init_checkpoint=$R/b80/final.pt --set train.enroll=data/interim/official1/$s/candidates.csv \
      --set train.steps=300 --set train.checkpoint=$en/final.pt
  fi
  ev b80enr_noogs $en/final.pt data/interim/official1 $s $O/b80_enr_$s.npz
done
$PY $R/build_old_questions.py --b63c "$O/b63c_{pool}.npz" --b80 "$O/b80_enr_{pool}.npz" \
  --base-csv $TIER3 --out $O/old_noogs.csv
$PY $R/cmp_old.py $O/old_noogs.csv $TIER3 | tee $O/cmp_old.txt
echo "=== S11b done $(date)"
