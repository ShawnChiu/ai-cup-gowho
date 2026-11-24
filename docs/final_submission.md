# 最終上傳檔與重現

這份文件記錄「目前最後一次上傳」的提交檔是怎麼產生的、用到哪些權重，以及從已存的中間產物重跑的步驟。排名看最後一次上傳；如果之後換了上傳檔，要改這份文件。

研究基準（本地模擬集比較的對象）仍是 B135，見 [results.md](results.md)。

## 上傳檔

| 項目 | 值 |
|---|---|
| 檔名 | `runs/submissions/20261124_grand_tier2_final.csv` |
| MD5 | `a509afbf4866bc83e365fb88ee29d0ef` |
| SHA256 | `3dacd643f12ff8ef113eb2023e8a136ca895adf30967996374aa0a869d719bfd` |
| 設計紀錄 | issue #190（Tier-2 大合體、全員 8,007 人版驗收規則） |
| 出檔程式 | `scripts/final_assembly/build_grand_submission.py`（PR #186） |
| 上傳前檢查 | `scripts/check_submission.py`（PR #193），以上一份最終候選檔當 `--ref`，全部 PASS |

新題（pub2、priv2）由大合體流程產生。舊題（pub_、priv_）直接沿用上一份最終候選檔（`--base-csv`，B138＋B80all 第四成員＋B137 段位項，`configs/ensemble_final.yaml`，PR #187），逐列相同。

## 重現（從已存的中間產物）

需要的程式：PR #186（`scripts/final_assembly/`、`scripts/plan_b_dualrerank/`）和 dev 的 `src/gowho`。出檔程式會把 `runs/b160_dualrerank_all8007/src` 放在 `sys.path` 最前面，那份 `gowho` 和 dev 相同（2026-11-24 逐檔比對）。

照 `runs/final_grand/run_tier2_final.cmd` 的四步：

```bash
PY=python            # gowho 環境
R=$(pwd)             # 專案根目錄
FG=$R/runs/final_grand
COMMON="--family1 4way --plan-c blend8020 --plan-a 8007 --opp-heads b63c,b80raw,b80all,b63call24,mfa_all12"

# 1. 不含 Plan B 的大合體分數（CPU），當 Plan B 的候選池
CUDA_VISIBLE_DEVICES=-1 $PY scripts/final_assembly/build_grand_submission.py \
  --tag tier2_pre_b $COMMON --plan-b none --out-csv $FG/tier2_pre_b/tmp_nob.csv

# 2. 候選池：B138 出檔混合 ∪ 第 1 步分數
mkdir -p $FG/cand_pool_tier2
cp runs/b138_ep24/sub/ens_final_pub2.npz  $FG/cand_pool_tier2/ens135_pub2.npz
cp runs/b138_ep24/sub/ens_final_priv2.npz $FG/cand_pool_tier2/ens135_priv2.npz
cp $FG/tier2_pre_b/S_grand_pub2.npz  $FG/cand_pool_tier2/sbase_pub2.npz
cp $FG/tier2_pre_b/S_grand_priv2.npz $FG/cand_pool_tier2/sbase_priv2.npz

# 3. Plan B 兩個重排器在新候選池的前 30 名重打（GPU）
cd runs/b160_dualrerank_all8007        # train_dual_rerank.py 和 scripts/plan_b_dualrerank/ 的同名檔相同
for v in 25k all8007; do
  $PY train_dual_rerank.py --data-root $R/data --runs-root $R/runs --cache-dir $R/runs/b160_dualrerank_all8007/cache \
    --out-dir $FG/plan_b_tier2_$v --base-scores-dir $FG/cand_pool_tier2 \
    --score-only $R/runs/b160_dualrerank_$v/final.pt --top-k 30 --score-pools pub2 priv2
done
cd $R

# 4. 出檔（CPU）
CUDA_VISIBLE_DEVICES=-1 $PY scripts/final_assembly/build_grand_submission.py \
  --tag tier2_final $COMMON --plan-b blend5050 \
  --plan-b-25k-dir $FG/plan_b_tier2_25k --plan-b-all-dir $FG/plan_b_tier2_all8007 \
  --out-csv runs/submissions/20261124_grand_tier2_final.csv

# 5. 上傳前檢查
$PY scripts/check_submission.py runs/submissions/20261124_grand_tier2_final.csv \
  --ref runs/submissions/20261124_v2_bundle5_b138ep24_b80allenr4th_opprank3h_twoslot003l5_postLR05_oldB82w10.csv
```

第 4 步一定要給 `--plan-b-25k-dir`、`--plan-b-all-dir`。不給的話會讀 `runs/b160_dualrerank_*/dualrr_*.npz`，那是在 B135 候選池打的分數，出來的檔不一樣。

重跑檢查（2026-11-24 桌機，輸出另放、不覆蓋原檔）：只重跑第 4 步、四步全跑（第 3 步用 GPU）兩種，MD5 都和上傳檔相同（`a509afbf…`），1,600 列逐列相同。

## 成員與權重

權重都在 `runs/`（不進 git）。MD5 是 2026-11-24 在桌機算的。

| 角色 | 權重 | MD5 | 訓練／產生方式 |
|---|---|---|---|
| 序列成員 B138（B63call24，全員 24 epoch） | `runs/moveseq_b63call24/final.pt` | `028586ed22ce2022eddf4eb01b204f16` | `train.player_splits`（PR #177），見 issue #169 |
| 序列成員 B80_enr（分池微調 300 步） | `runs/b80_hd1_{pub2,priv2}_s300/final.pt` | pub2 `8f7c42fb…`、priv2 `fda0e34b…` | commands.md「重現目前最佳」第 2 步 |
| 序列成員 B80all_enr（全員版 B80，分池微調） | `runs/b14b_b80all_{pub2,priv2}_s300/final.pt` | pub2 `35128aed…`、priv2 `41c10c97…` | PR #177，issue #28、#170 |
| 序列成員 B90 | `runs/moveseq_b90_wpool/final.pt` | `c73df549fb13629aef40350434cf294c` | commands.md「重現目前最佳」第 5 步 |
| 對手頭 B80raw／B80all | `runs/moveseq_nextmove_hd1/final.pt`、`runs/moveseq_nextmove_hd1all/final.pt` | `778a496d…`、`121e83d0…` | 同上 |
| 段位配對核 | `runs/b126_opprank/rank_prior.npz` | `fd5eb92bac35b24796ccfdee1011d272` | `rank-prior` 指令 |
| 重排器 B78／B110／B131 | `runs/rerank_b63c/final.pt`、`runs/rerank_b80/final.pt`、`runs/b131_ogsrr/model/final.pt` | `0da6d910…`、`d33c533a…`、`71ddf8a8…` | commands.md「重現目前最佳」第 3、6 步 |
| Plan B 雙流重排器 25k／全員 | `runs/b160_dualrerank_25k/final.pt`、`runs/b160_dualrerank_all8007/final.pt` | `4b8aefc8…`、`dd8b1322…` | `scripts/plan_b_dualrerank/`，issue #184 |
| Plan C 全員版（ALL-12） | `runs/c1_mfaconformer/out_all12/arcface/arcface_final.pkl`、`enrolled/mfa_{pub2,priv2}_enr.pkl` | `e8f018bd…`、pub2 `77089fc4…`、priv2 `1daac68b…` | `scripts/plan_c_mfaconformer/desk_run_plan_c_all12.sh`，issue #185 |
| Plan C 6,807 人版（v1） | 桌機只有輸出（`out_v1/arcface/enrolled/*.npz`、`head_6807.npy`），沒有權重檔 | — | Colab TPU，`run_plan_c.sh` |
| Plan A1 KataGo HumanSL 特徵 | 外部模型 `b18c384nbt-humanv0.ckpt`（KataGo v1.15.0 release），桌機沒有；監督頭 `runs/a1_humansl/humansl_sup_tr.pt` | 頭 `2ecc9bdc94e7823e4d36d0b948c8e298` | `scripts/plan_a_humansl/`，issue #183 |

重排器 B78／B110／B131 在 B138 混合前 20 名的分數（`runs/b138_ep24/sub/rr*_{pool}.npz`）、`ens_final_{pool}.npz` 與逐盤 embedding，是 `runs/b14b_all/submit14b.sh 2 2 runs/b138_ep24/sub` 產生的（研究腳本，不在 repo，寫死 worktree 路徑）。

## 環境

桌機（Windows 11、RTX 3070 Ti 8 GB）：Python 3.11.16、torch 2.11.0+cu128、numpy 2.4.6、scipy 1.17.1、pandas 3.0.5、scikit-learn 1.9.1。Plan C 用 JAX／Flax 在 Colab TPU v5e-1 訓練（版本見 `scripts/plan_c_mfaconformer/colab_runner_plan_c.py`）。

## 外部資源

- OGS 棋譜：za3k.com/ogs，經 OGS 許可轉發；官方 Q&A Q3 確認可用於研究，須註明出處、不再散布。
- KataGo HumanSL `b18c384nbt-humanv0.ckpt`：https://github.com/lightvector/KataGo/releases/tag/v1.15.0
- 論文引用見 `scripts/REPRODUCE_PLANS_ABC.md`「外部預訓練模型、資料集與論文引用」。
