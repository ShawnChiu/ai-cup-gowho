#!/bin/bash
# B171 chain_1（autopilot state/plan.md S1–S5）：拿掉 OGS 的預訓練與三個序列成員。
# 和原指令（runs/b63_nextmove/run.sh、run_b63c.sh、runs/b84_head/run0.sh、runs/b80_nextmove_hd1/run_b80.sh、
# runs/b90_wpool/run_b90.sh）的唯一差別：拿掉 train.extra_store／extra_players／extra_games_per_epoch／extra_seed。
# seed、lr、epoch 數、時間上限、停止規則、feature_cache 都照原樣（feature_cache 只存官方 store 的特徵，
# OGS 的快取另放在 extra_store 底下，所以這兩個檔不含 OGS）。每個 epoch 的步數約為原本的一半（plan.md D5）。
# 輸出一律在 runs/b171/<名稱>/，不覆蓋原檔。輸出檔已存在的步驟跳過；身分訓練開 train.resume_dir，當機後重跑從斷點接。
# 試跑：DRY=1 CUDA_VISIBLE_DEVICES=-1 bash runs/b171/chain_1.sh（小資料、1 epoch，輸出到 runs/b171_dry/）
set -euo pipefail
cd /d/Project/ai-cup-gowho
PY=/c/Users/Shawn/miniforge3/envs/gowho/python.exe
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONPATH=/d/Project/ai-cup-gowho/src
$PY -c "import gowho, inspect, gowho.moveseq.training as t; s = inspect.getsource(t); assert 'ai-cup-gowho' in gowho.__file__, gowho.__file__; assert all(k in s for k in ('init_skip_head', 'pool_weight_teacher', 'freeze_encoder', 'add_enrolled_classes', 'resume_dir', 'min_hourly_gain')); print('code', gowho.__file__)"

DRY=${DRY:-0}
if [ "$DRY" = 1 ]; then
  O=b171_dry
  T="--set train.limit_games=3000 --set train.epochs=1 --set train.eval_every_epochs=0 --set train.val_games=64"
  STEPS=5
  EVQ="--set eval.questions_per_size=5"
else
  O=b171
  T=""
  STEPS=300
  EVQ=""
fi
R=runs/$O
EV=data/interim/v2/eval_v2_big
mkdir -p $R
FC=data/processed/moveseq_features; [ "$DRY" = 1 ] && FC=$R/feat
X30K="--set seed=8 --set train.feature_cache=${FC}_x30k.npy"
HD1="--set seed=12 --set train.max_handicap=1 --set train.feature_cache=${FC}_hd1.npy"
MS="--config configs/moveseq.yaml"

score() {  # 模型目錄 run_on 輸出前綴（scores_<set>.npz 與 games_<set>.npz）
  local out=$1/scores_$2.npz
  if [ -f "$out" ]; then echo "== skip eval $out"; return; fi
  echo "== eval $1 on $2 $(date)"
  $PY -m gowho.cli moveseq-eval $MS --set train.checkpoint=$1/final.pt --set eval.run_on=$2 $EVQ \
    --set eval.scores_path=$out.tmp.npz --set eval.embeddings_path=$1/games_$2.npz
  mv $out.tmp.npz $out
}

# ---- S1 下一手預訓練（原：runs/b63_nextmove/run.sh；nextmove 不支援 resume，當機就從頭）
echo "=== S1 start $(date)"
if [ -f $R/pre/final.pt ]; then echo "== skip S1（已有 final.pt）"; else
  $PY -m gowho.cli moveseq-train $MS $X30K $T --set run.name=$O/pre --set train.objective=nextmove \
    --set train.epochs=$([ "$DRY" = 1 ] && echo 1 || echo 7) --set train.max_hours=4 --set train.checkpoint_hours=1 --set train.min_hourly_gain=0.005
fi
echo "=== S1 done $(date)"

# ---- S2 B84 下一手頭（凍結 S1 編碼器；原：runs/b84_head/run0.sh）
echo "=== S2 start $(date)"
if [ -f $R/nexthead/final.pt ]; then echo "== skip S2"; else
  $PY -m gowho.cli moveseq-train $MS $X30K $T --set run.name=$O/nexthead --set train.objective=nextmove \
    --set train.init_checkpoint=$R/pre/final.pt --set train.freeze_encoder=true \
    --set train.learning_rate=0.001 --set train.warmup_steps=200 --set train.epochs=1 --set train.max_hours=0.6 \
    --set train.checkpoint_hours=10
fi
echo "=== S2 done $(date)"

# ---- S3 B63c 無 OGS（原：runs/b63_nextmove/run_b63c.sh）
echo "=== S3 start $(date)"
if [ -f $R/b63c/final.pt ]; then echo "== skip S3 train"; else
  $PY -m gowho.cli moveseq-train $MS $X30K $T --set run.name=$O/b63c --set train.learning_rate=0.00025 \
    --set train.init_checkpoint=$R/pre/final.pt --set train.resume_dir=$R/b63c/resume
fi
score $R/b63c val
score $R/b63c test
echo "=== S3 done $(date)"

# ---- S4 B80 無 OGS（hd1、max_handicap=1；原：runs/b80_nextmove_hd1/run_b80.sh）＋val／test 分池微調 300 步
echo "=== S4 start $(date)"
if [ -f $R/b80/final.pt ]; then echo "== skip S4 train"; else
  $PY -m gowho.cli moveseq-train $MS $HD1 $T --set run.name=$O/b80 --set train.learning_rate=0.00025 \
    --set train.init_checkpoint=$R/pre/final.pt --set train.init_skip_head=true --set train.resume_dir=$R/b80/resume
fi
score $R/b80 val
score $R/b80 test
for s in val test; do
  en=$R/b80_${s}_s300
  if [ -f $en/final.pt ]; then echo "== skip enroll $en"; else
    echo "== enroll $en $(date)"
    $PY -m gowho.cli moveseq-train $MS $HD1 $T --set run.name=$O/b80_${s}_s300 \
      --set train.learning_rate=0.0001 --set train.warmup_steps=200 --set train.lr_schedule=none \
      --set train.eval_every_epochs=0 --set train.log_every=100 \
      --set train.init_checkpoint=$R/b80/final.pt --set train.enroll=$EV/$s/candidates.csv --set train.steps=$STEPS
  fi
  score $en $s
done
echo "=== S4 done $(date)"

# ---- S5 B90 無 OGS（池化用 S2 的老師加權；原：runs/b90_wpool/run_b90.sh）
echo "=== S5 start $(date)"
if [ -f $R/b90/final.pt ]; then echo "== skip S5 train"; else
  $PY -m gowho.cli moveseq-train $MS $X30K $T --set run.name=$O/b90 --set train.learning_rate=0.00025 \
    --set train.init_checkpoint=$R/pre/final.pt --set train.resume_dir=$R/b90/resume \
    --set train.pool_weight_teacher=$R/nexthead/final.pt --set train.pool_gamma=1.0
fi
score $R/b90 val
score $R/b90 test
echo "=== S5 done $(date)"
echo "chain_1 done $(date)"
