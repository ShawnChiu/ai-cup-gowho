#!/bin/bash
# B171 chain_2（autopilot state/plan.md S7＋S6）：無 OGS 流程的分池微調、對手 embedding、對手頭、段位配對核與三個重排器。
# 依賴 chain_1 的輸出：runs/b171/{b63c,b80,b80_val_s300,b80_test_s300}/final.pt 與 scores_<s>.npz。
# 和原指令的差別都只有「拿掉 OGS」與「換成無 OGS 的編碼器」：
#   S7a B112' ＝ runs/b112_b63cenr/run_b112.sh 的 enroll（原版的 X30K 含 train.extra_store=OGS，這裡拿掉），init＝S3 B63c'
#   S7b 對手 embedding ＝ runs/b71_pool/embed_pool.py eval（經 embed_pool_noogs.py 換輸出目錄）
#   S7c 對手頭 ＝ runs/b120_opplabel/step0.py embed（經 heads_noogs.py 換編碼器，斷言沒有 OGS 類別）
#   S7d 段位配對核 ＝ rank-prior 讀 S7c 的頭輸出（docs/commands.md:349 的最後流程做法），編碼器＝S3
#   S7e 序列混合 ens10（CPU，seqmix.py；S6 打分的 base）
#   S6a B78'  ＝ runs/b78_rerank/run_b78.sh（rerank_b63c，seed 照預設 0），編碼器＝S3 → 在 ens10 前 20 名打分＝rr10
#   S6b B110' ＝ runs/b110_rerank2/run_b110.sh（rerank_b80），編碼器＝S4 → 在 ens10 前 20 名打分 → fuse_rf.py 得 rf
#   S6c B131' ＝ runs/b131_ogsrr/run_b131.sh 拿掉 OGS（train.extra_*），編碼器＝S3，seed 131（plan.md D4：換 seed 的獨立模型）
# 輸出：模型在 runs/b171/<名稱>/，eval165 會讀的檔在 runs/b171/pipe/<原目錄>/<原檔名>。輸出已存在的步驟跳過。
# 試跑：DRY=1 CUDA_VISIBLE_DEVICES=-1 bash runs/b171/chain_2.sh（用 runs/b171_dry 的模型、小資料，輸出到 runs/b171_dry/）
set -euo pipefail
cd /d/Project/ai-cup-gowho
PY=/c/Users/Shawn/miniforge3/envs/gowho/python.exe
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONPATH=/d/Project/ai-cup-gowho/src
$PY -c "import gowho, inspect, gowho.rerank.training as t; assert 'ai-cup-gowho' in gowho.__file__, gowho.__file__; assert 'max_handicap' in inspect.getsource(t); print('code', gowho.__file__)"

DRY=${DRY:-0}
if [ "$DRY" = 1 ]; then
  O=b171_dry
  T="--set train.limit_games=3000 --set train.epochs=1 --set train.eval_every_epochs=0 --set train.val_games=64"
  STEPS=5
  EVQ="--set eval.questions_per_size=5"
  # 重排器每人至少要 gallery_size+max(query_sizes)=15 盤；試跑只取 40 位玩家（dry_rr_players.py）
  RRT="--set train.steps=20 --set train.max_minutes=3 --set train.max_games_per_player=15 --set train.players=runs/b171_dry/rr_players.npy --set train.neighbours=20"
  RRFC=runs/b171_dry/feat_rr; HEADLIM="--limit 200"; RPLIM="--set rank_prior.limit_games=300"
  EMBSETS_VAL="val"; EMBSETS_TEST=""
  export EMB_DEVICE=cpu
else
  O=b171
  T=""
  STEPS=300
  EVQ=""
  RRT="--set train.steps=60000 --set train.max_minutes=160"
  RRFC=data/processed/rerank; HEADLIM=""; RPLIM=""
  EMBSETS_VAL="val"; EMBSETS_TEST="test"
fi
R=runs/$O
P=$R/pipe
EV=data/interim/v2/eval_v2_big
FC=data/processed/moveseq_features; [ "$DRY" = 1 ] && FC=$R/feat
X30K="--set seed=8 --set train.feature_cache=${FC}_x30k.npy"
MS="--config configs/moveseq.yaml"
RC="--config configs/rerank.yaml"
for f in $R/b63c/final.pt $R/b80/final.pt $R/b80_val_s300/final.pt $R/b80_test_s300/final.pt \
         $R/b63c/scores_val.npz $R/b80_val_s300/scores_val.npz $R/b80_test_s300/scores_test.npz; do
  test -f $f || { echo "缺 chain_1 輸出 $f"; exit 1; }
done

score() {  # 模型目錄 run_on（同 chain_1）
  local out=$1/scores_$2.npz
  if [ -f "$out" ]; then echo "== skip eval $out"; return; fi
  echo "== eval $1 on $2 $(date)"
  $PY -m gowho.cli moveseq-eval $MS --set train.checkpoint=$1/final.pt --set eval.run_on=$2 $EVQ \
    --set eval.scores_path=$out.tmp.npz --set eval.embeddings_path=$1/games_$2.npz
  mv $out.tmp.npz $out
}

# ---- S7a B112'：B63c' 在 val／test 池各自分池微調 300 步（原：runs/b112_b63cenr/run_b112.sh，拿掉 OGS）
echo "=== S7a start $(date)"
for s in val test; do
  en=$R/b112_${s}_s300
  if [ -f $en/final.pt ]; then echo "== skip enroll $en"; else
    echo "== enroll $en $(date)"
    $PY -m gowho.cli moveseq-train $MS $X30K $T --set run.name=$O/b112_${s}_s300 \
      --set train.learning_rate=0.0001 --set train.warmup_steps=200 --set train.lr_schedule=none \
      --set train.eval_every_epochs=0 --set train.log_every=100 \
      --set train.init_checkpoint=$R/b63c/final.pt --set train.enroll=$EV/$s/candidates.csv --set train.steps=$STEPS
  fi
  score $en $s
done
echo "=== S7a done $(date)"

# ---- S7b 評分集的本人／反色逐盤 embedding（eval165 讀 runs/b71_pool/emb/eval_<tag>_<set>.npz）
echo "=== S7b start $(date)"
emb() {  # tag 編碼器目錄 sets...
  local tag=$1 enc=$2; shift 2
  for s in "$@"; do
    local out=$P/b71_pool/emb/eval_${tag}_${s}.npz
    if [ -f $out ]; then echo "== skip $out"; continue; fi
    echo "== emb $tag $s $(date)"
    EMB_OUT=$P/b71_pool/emb $PY runs/b171/embed_pool_noogs.py eval --enc $enc/final.pt --tag $tag --sets $s --ref $s=$enc/scores_$s.npz
  done
}
emb b63c $R/b63c $EMBSETS_VAL $EMBSETS_TEST
emb b80raw $R/b80 $EMBSETS_VAL $EMBSETS_TEST
emb b80val $R/b80_val_s300 val
[ "$DRY" = 1 ] || emb b80test $R/b80_test_s300 test
echo "=== S7b done $(date)"

# ---- S7c 對手頭輸出（原：runs/b120_opplabel/heads.npz，編碼器 B63c → S3）
echo "=== S7c start $(date)"
if [ -f $P/b120_opplabel/heads.npz ]; then echo "== skip heads"; else
  $PY runs/b171/heads_noogs.py --enc $R/b63c/final.pt --out $P/b120_opplabel/heads.npz $HEADLIM
fi
echo "=== S7c done $(date)"

# ---- S7d 段位配對核（原：runs/b126_opprank/rank_prior.npz）
echo "=== S7d start $(date)"
if [ -f $P/b126_opprank/rank_prior.npz ]; then echo "== skip rank-prior"; else
  mkdir -p $P/b126_opprank
  if [ "$DRY" = 1 ]; then RPH=""; else RPH="--set rank_prior.heads=$P/b120_opplabel/heads.npz"; fi
  $PY -m gowho.cli rank-prior --config configs/rank_prior.yaml --set rank_prior.encoder=$R/b63c/final.pt $RPH $RPLIM \
    --set rank_prior.out=$P/b126_opprank/rank_prior.npz
fi
echo "=== S7d done $(date)"

# ---- S7e 序列混合 ens10（CPU；S6 打分的 base）
echo "=== S7e start $(date)"
if [ -f $P/b94_seqonly/ens10_test.npz ]; then echo "== skip ens10"; else
  CUDA_VISIBLE_DEVICES=-1 $PY runs/b171/seqmix.py --out $P --src $R --only ens10
fi
echo "=== S7e done $(date)"

# ---- S6 三個重排器
rrtrain() {  # 名稱 編碼器 其他旗標...
  local name=$1 enc=$2; shift 2
  if [ -f $R/$name/final.pt ]; then echo "== skip train $name"; return; fi
  echo "== train $name enc=$enc $(date)"
  $PY -m gowho.cli rerank-train $RC --set run.name=$O/$name --set rerank.encoder=$enc $RRT "$@" \
    --set train.log_file=$R/$name/train.log --set train.checkpoint_dir=$R/$name/checkpoints --set train.checkpoint=$R/$name/final.pt
}
rrscore() {  # 名稱 編碼器 split 輸出
  if [ -f $4 ]; then echo "== skip $4"; return; fi
  echo "== score $1 $3 $(date)"
  mkdir -p $(dirname $4)
  $PY -m gowho.cli rerank-score $RC --set run.name=$O/$1 --set rerank.encoder=$2 \
    --set train.checkpoint=$R/$1/final.pt --set eval.out_dir=$EV --set eval.run_on=$3 \
    --set eval.base_scores=$P/b94_seqonly/ens10_$3.npz --set eval.scores_path=$4.tmp.npz
  mv $4.tmp.npz $4
}
echo "=== S6a start $(date)"
rrtrain rr78 $R/b63c/final.pt --set train.feature_cache=${RRFC}_features.npy
for s in val test; do rrscore rr78 $R/b63c/final.pt $s $P/b94_seqonly/rr10_$s.npz; done
echo "=== S6a done $(date)"
echo "=== S6b start $(date)"
rrtrain rr110 $R/b80/final.pt --set train.feature_cache=${RRFC}_features.npy
for s in val test; do rrscore rr110 $R/b80/final.pt $s $R/rr110/rr_$s.npz; done
if [ -f $P/b110_rerank2/rf_test.npz ]; then echo "== skip rf"; else
  CUDA_VISIBLE_DEVICES=-1 $PY runs/b171/fuse_rf.py --r1 $P/b94_seqonly/rr10_{s}.npz --r2 $R/rr110/rr_{s}.npz --out $P/b110_rerank2/rf_{s}.npz
fi
echo "=== S6b done $(date)"
echo "=== S6c start $(date)"
rrtrain rr131 $R/b63c/final.pt --set seed=131 --set train.max_handicap=1 --set train.feature_cache=${RRFC}_hd1_features.npy
for s in val test; do rrscore rr131 $R/b63c/final.pt $s $P/b131_ogsrr/rr131_$s.npz; done
echo "=== S6c done $(date)"
# ---- S11 舊題（只描述，11-26 加；只依賴 S3、S4，接在尾端讓 GPU 不空等）
if [ "$DRY" = 1 ]; then echo "== DRY：跳過 S11"; else bash runs/b171/s11.sh; fi
echo "B171 chain_2 done $(date)"
