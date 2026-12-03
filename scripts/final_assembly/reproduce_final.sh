#!/bin/bash
# 從已存的權重與中間產物重現最後一次上傳檔（Tier-3），最後比對 MD5。
# 在專案根目錄跑；Windows 用 Git Bash。新題的雙流重排器一步需要 NVIDIA GPU（CPU 上會因 fp16 dtype 不符而失敗），其餘都是 CPU。
#
#   bash scripts/final_assembly/reproduce_final.sh
#
# 需要（見 README「重現最終上傳檔」）：
#   - data/processed/train/meta.parquet、data/interim/splits_v2.csv（README 快速開始的資料管線）
#   - data/interim/official{1,2}/（scripts/final_assembly/prep_official.py）
#   - 權重包與中間產物包解壓到專案根目錄（兩包都是 runs/ 開頭）
#
# 輸出都在 runs/repro/ 與 runs/final_grand/repro_*，不覆蓋其他檔。
# 環境變數：PY（預設 python）、TESTS（官方測試包的 tests 資料夾，預設 data/raw_tests_20261108_extract/tests）。
set -eo pipefail
PY=${PY:-python}
TESTS=${TESTS:-data/raw_tests_20261108_extract/tests}
export GOWHO_ROOT=$(pwd)
export PYTHONIOENCODING=utf-8
R=$GOWHO_ROOT
FG=$R/runs/final_grand
OUT=$R/runs/repro
EXPECT_TIER2=a509afbf4866bc83e365fb88ee29d0ef
EXPECT_TIER3=38a55f9311a940655e92d2d5a671acb1
COMMON="--family1 4way --plan-c blend8020 --plan-a 8007 --opp-heads b63c,b80raw,b80all,b63call24,mfa_all12"

md5() { $PY -c "import hashlib,sys; print(hashlib.md5(open(sys.argv[1],'rb').read()).hexdigest())" "$1"; }

for f in data/processed/train/meta.parquet data/interim/splits_v2.csv data/interim/official1/pub/questions.csv \
  data/interim/official2/pub2/questions.csv runs/moveseq_b63call24/final.pt runs/b138_ep24/sub/ens_final_pub2.npz \
  "$TESTS/sample_submission_player_v2.csv"; do
  [ -f "$f" ] || { echo "缺少 $f，先照 README「重現最終上傳檔」準備資料與兩個壓縮包"; exit 1; }
done
mkdir -p "$OUT"

echo "== 0/5 舊題（pub_、priv_）800 列：B63c＋B80_enr 已存分數 → Hungarian／Sinkhorn（CPU）"
CUDA_VISIBLE_DEVICES=-1 $PY scripts/final_assembly/build_old_questions.py \
  --base-csv "$TESTS/sample_submission_player_v2.csv" --out "$OUT/base_oldq.csv"

echo "== 1/5 新題：不含雙流重排器的大合體分數，當雙流重排器的候選池（CPU）"
CUDA_VISIBLE_DEVICES=-1 $PY scripts/final_assembly/build_grand_submission.py \
  --tag repro_pre_b $COMMON --plan-b none --base-csv "$OUT/base_oldq.csv" --out-csv "$OUT/tmp_nob.csv"
mkdir -p "$FG/repro_cand_pool"
for p in pub2 priv2; do
  cp runs/b138_ep24/sub/ens_final_$p.npz "$FG/repro_cand_pool/ens135_$p.npz"
  cp "$FG/repro_pre_b/S_grand_$p.npz" "$FG/repro_cand_pool/sbase_$p.npz"
done

echo "== 2/5 兩個雙流重排器在候選池前 30 名打分（需要 GPU）"
for v in 25k all8007; do
  $PY scripts/dual_rerank/train_dual_rerank.py --data-root "$R/data" --runs-root "$R/runs" \
    --cache-dir "$OUT/dual_cache" --out-dir "$FG/repro_plan_b_$v" --base-scores-dir "$FG/repro_cand_pool" \
    --score-only "$R/runs/b160_dualrerank_$v/final.pt" --top-k 30 --score-pools pub2 priv2
done

echo "== 3/5 Tier-2：完整大合體（CPU）"
CUDA_VISIBLE_DEVICES=-1 $PY scripts/final_assembly/build_grand_submission.py \
  --tag repro_tier2 $COMMON --plan-b blend5050 \
  --plan-b-25k-dir "$FG/repro_plan_b_25k" --plan-b-all-dir "$FG/repro_plan_b_all8007" \
  --base-csv "$OUT/base_oldq.csv" --out-csv "$OUT/tier2.csv"

echo "== 4/5 Tier-3：對手社群項換成 8,007 人二跳圖（CPU）"
CUDA_VISIBLE_DEVICES=-1 $PY scripts/final_assembly/build_tier3_submission.py \
  --tag repro_tier3 --comm-mode native_3h_8007_ppr2 \
  --plan-b-25k-dir "$FG/repro_plan_b_25k" --plan-b-all-dir "$FG/repro_plan_b_all8007" \
  --base-csv "$OUT/tier2.csv" --out-csv "$OUT/tier3.csv"

echo "== 5/5 上傳前格式檢查與 MD5 比對"
$PY scripts/check_submission.py "$OUT/tier3.csv" --ref "$OUT/tier2.csv" --tests "$TESTS"
got2=$(md5 "$OUT/tier2.csv"); got3=$(md5 "$OUT/tier3.csv")
echo "Tier-2  $got2  （上傳檔 $EXPECT_TIER2）"
echo "Tier-3  $got3  （最後一次上傳 $EXPECT_TIER3）"
if [ "$got3" = "$EXPECT_TIER3" ] && [ "$got2" = "$EXPECT_TIER2" ]; then
  echo "重現成功：$OUT/tier3.csv 和最後一次上傳檔逐位元相同"
else
  echo "MD5 不同：雙流重排器在不同 GPU 上可能有浮點差異，可用 scripts/check_submission.py --ref 比對逐列差異"
  exit 1
fi
