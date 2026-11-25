#!/bin/bash
# 第一輪測試題（pub_、priv_）的 800 列：從權重重跑兩個序列成員的分數，再用 build_old_questions.py 出檔。
# GPU 約 30 分（B63c 推論、B80 在兩池各微調 300 步再推論）。在專案根目錄跑。
#
#   bash scripts/final_assembly/run_old_questions.sh <分數輸出目錄> <base-csv> <輸出 csv> [對照 csv]
#
# 環境變數：PY（預設 python）、ENROLL_PREFIX（微調權重的 run 名稱前綴，預設 b82_b80_off；
# runs/<前綴><pool>_s300/final.pt 已存在就跳過微調，直接推論）。
set -eo pipefail
OUT=${1:?分數輸出目錄}; BASE=${2:?base-csv}; CSV=${3:?輸出 csv}; REF=${4:-}
PY=${PY:-python}
PREFIX=${ENROLL_PREFIX:-b82_b80_off}
EO="--set eval.out_dir=data/interim/official1"
HD1="--set seed=12 --set train.max_handicap=1 --set train.extra_store=data/processed/ogs --set train.extra_players=6807 --set train.extra_seed=8 --set train.feature_cache=data/processed/moveseq_features_hd1.npy"

mkdir -p "$OUT"
[ -f data/interim/official1/priv/answers.csv ] || $PY scripts/final_assembly/prep_official1.py
for s in pub priv; do
  echo "== B63c $s $(date)"
  [ -f "$OUT/b63c_$s.npz" ] || $PY -m gowho.cli moveseq-eval --config configs/moveseq.yaml --set run.name=moveseq_nextmove_arc12 \
    --set train.checkpoint=runs/moveseq_nextmove_arc12/final.pt $EO --set eval.run_on=$s --set eval.scores_path="$OUT/b63c_$s.npz"
  name=${PREFIX}${s}_s300
  if [ ! -f runs/$name/final.pt ]; then
    echo "== 微調 $name $(date)"
    $PY -m gowho.cli moveseq-train --config configs/moveseq.yaml --set run.name=$name $HD1 \
      --set train.init_checkpoint=runs/moveseq_nextmove_hd1/final.pt --set train.enroll=data/interim/official1/$s/candidates.csv \
      --set train.steps=300 --set train.learning_rate=0.0001 --set train.warmup_steps=200 --set train.lr_schedule=none \
      --set train.eval_every_epochs=0 --set train.log_every=100 --set train.checkpoint=runs/$name/final.pt
  fi
  echo "== B80_enr $s $(date)"
  [ -f "$OUT/b80_enr_$s.npz" ] || $PY -m gowho.cli moveseq-eval --config configs/moveseq.yaml --set run.name=$name \
    --set train.checkpoint=runs/$name/final.pt $EO --set eval.run_on=$s --set eval.scores_path="$OUT/b80_enr_$s.npz"
done
$PY scripts/final_assembly/build_old_questions.py --b63c "$OUT/b63c_{pool}.npz" --b80 "$OUT/b80_enr_{pool}.npz" \
  --base-csv "$BASE" --out "$CSV" ${REF:+--ref "$REF"}
