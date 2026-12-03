#!/bin/bash
# B171 S10 正式版：等網格各自跑完 972 組（tsv 973 行且 log 有 exit 0），再跑 test171 → stages171；兩邊都好了跑 compare171。
# 輸出已存在的步驟跳過，可重跑接續。log：runs/b171/test/final.log
set -euo pipefail
cd /d/Project/ai-cup-gowho
exec >> runs/b171/test/final.log 2>&1
trap 'echo "exit $?"' EXIT
export PYTHONIOENCODING=utf-8 PYTHONPATH=src CUDA_VISIBLE_DEVICES=-1
PY=/c/Users/Shawn/miniforge3/envs/gowho/python.exe
T=runs/b171/test
G=runs/b171/grid

wait_grid() {  # $1 = ogs|noogs
  until [ "$(wc -l < $G/$1_val.tsv)" -ge 973 ] && grep -q '^exit 0' $G/$1_val.log; do sleep 300; done
  echo "=== 網格 $1 跑完 $(date '+%m-%d %H:%M')"
}

run_side() {  # $1 = ogs|noogs
  local pre=()
  [ "$1" = noogs ] && pre=(runs/b171/pathmap.py map runs/b171/map.json)
  if [ ! -f $T/$1.npz ]; then
    echo "=== test171 $1 start $(date '+%m-%d %H:%M')"
    $PY "${pre[@]}" runs/b171/test171.py $G/$1_val.tsv $T/$1.npz
    echo "=== test171 $1 done $(date '+%m-%d %H:%M')"
  fi
  if [ ! -f $T/stages_$1.txt ]; then
    echo "=== stages171 $1 start $(date '+%m-%d %H:%M')"
    $PY "${pre[@]}" runs/b171/stages171.py $G/$1_val.tsv $T/stages_$1.txt --ref $T/$1.npz
    echo "=== stages171 $1 done $(date '+%m-%d %H:%M')"
  fi
}

wait_grid ogs
run_side ogs
wait_grid noogs
run_side noogs
if [ ! -f $T/compare171.txt ]; then
  $PY runs/b171/compare171.py $T/ogs.npz $T/noogs.npz > $T/compare171.tmp
  mv $T/compare171.tmp $T/compare171.txt
fi
echo "=== B171 S10 FINAL COMPLETE $(date '+%m-%d %H:%M')"
