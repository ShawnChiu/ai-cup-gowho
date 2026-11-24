# 最終上傳檔與重現

這份文件記錄「目前最後一次上傳」的提交檔是怎麼產生的、用到哪些權重，以及從已存的中間產物重跑的步驟。排名看最後一次上傳；如果之後換了上傳檔，要改這份文件。

研究基準（本地模擬集比較的對象）仍是 B135，見 [results.md](results.md)。各成員的實驗設計與本地數字記在研究 issue（#183、#184、#185、#188、#190），這裡不重複。

## 上傳檔

| 項目 | 值 |
|---|---|
| 檔名 | `runs/submissions/20261124_grand_tier2_final.csv` |
| MD5 | `a509afbf4866bc83e365fb88ee29d0ef` |
| SHA256 | `3dacd643f12ff8ef113eb2023e8a136ca895adf30967996374aa0a869d719bfd` |
| 設計紀錄 | issue #190（Tier-2 大合體、全員 8,007 人版驗收規則） |
| 出檔程式 | `scripts/final_assembly/build_grand_submission.py` |
| 上傳前檢查 | `scripts/check_submission.py`（PR #193），以上一份最終候選檔當 `--ref`，全部 PASS |

新題（pub2、priv2）由大合體流程產生。舊題（pub_、priv_）直接沿用上一份最終候選檔（`--base-csv`，B138＋B80all 第四成員＋B137 段位項，`configs/ensemble_final.yaml`，PR #187），逐列相同。

大合體在 B138 出檔混合之上加三個家族：

| 家族 | 研究項目 | 程式 |
|---|---|---|
| KataGo HumanSL 反事實落子殘差特徵（A1） | B158，issue #183 | [`scripts/humansl/`](../scripts/humansl) |
| 雙流重排器 | B159，issue #184 | [`scripts/dual_rerank/`](../scripts/dual_rerank) |
| MFA-Conformer 身分模型（JAX） | B160，issue #185 | [`scripts/mfa_conformer/`](../scripts/mfa_conformer) |

超人版 KataGo 特徵（issue #188，[`scripts/katago_ai/`](../scripts/katago_ai)）本地沒有增益，沒有用在上傳檔。各家族的訓練指令見 [commands.md](commands.md#大合體成員scripts)。

`build_grand_submission.py` 的參數名（`--plan-a`、`--plan-b`、`--plan-c`）沿用開發時的代號：`--plan-a` 是 HumanSL 特徵、`--plan-b` 是雙流重排器、`--plan-c` 是 MFA-Conformer。

## 重現（從已存的中間產物）

需要的程式：這份 repo 的 `scripts/final_assembly/`、`scripts/dual_rerank/` 和 `src/gowho`。出檔程式會把 `runs/b160_dualrerank_all8007/src` 放在 `sys.path` 最前面，那份 `gowho` 和 dev 相同（2026-11-24 逐檔比對）；`runs/b160_dualrerank_all8007/` 裡的 `train_dual_rerank.py`、`model_dual_rerank.py` 和 `scripts/dual_rerank/` 的同名檔相同。

照 `runs/final_grand/run_tier2_final.cmd` 的四步：

```bash
PY=python            # gowho 環境
R=$(pwd)             # 專案根目錄
FG=$R/runs/final_grand
COMMON="--family1 4way --plan-c blend8020 --plan-a 8007 --opp-heads b63c,b80raw,b80all,b63call24,mfa_all12"

# 1. 不含雙流重排器的大合體分數（CPU），當重排器的候選池
CUDA_VISIBLE_DEVICES=-1 $PY scripts/final_assembly/build_grand_submission.py \
  --tag tier2_pre_b $COMMON --plan-b none --out-csv $FG/tier2_pre_b/tmp_nob.csv

# 2. 候選池：B138 出檔混合 ∪ 第 1 步分數
mkdir -p $FG/cand_pool_tier2
cp runs/b138_ep24/sub/ens_final_pub2.npz  $FG/cand_pool_tier2/ens135_pub2.npz
cp runs/b138_ep24/sub/ens_final_priv2.npz $FG/cand_pool_tier2/ens135_priv2.npz
cp $FG/tier2_pre_b/S_grand_pub2.npz  $FG/cand_pool_tier2/sbase_pub2.npz
cp $FG/tier2_pre_b/S_grand_priv2.npz $FG/cand_pool_tier2/sbase_priv2.npz

# 3. 兩個雙流重排器在新候選池的前 30 名重打（GPU）
cd runs/b160_dualrerank_all8007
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

# 5. 上傳前檢查（check_submission.py 在 PR #193）
$PY scripts/check_submission.py runs/submissions/20261124_grand_tier2_final.csv \
  --ref runs/submissions/20261124_v2_bundle5_b138ep24_b80allenr4th_opprank3h_twoslot003l5_postLR05_oldB82w10.csv
```

第 4 步一定要給 `--plan-b-25k-dir`、`--plan-b-all-dir`。不給的話會讀 `runs/b160_dualrerank_*/dualrr_*.npz`，那是在 B135 候選池打的分數，出來的檔不一樣。

重跑檢查（2026-11-24 桌機，輸出另放、不覆蓋原檔）：只重跑第 4 步、四步全跑（第 3 步用 GPU）兩種，MD5 都和上傳檔相同（`a509afbf…`），1,600 列逐列相同。

## 官方池留一法檢查（issue #190）

全員 8,007 人版成員換不換，是在 pub2＋priv2 未微調 gallery 上用留一法事先寫好門檻決定的（跨家族權重沿用 6,807 人版在 v2 big val 選、test 確認的值）。三支檢查程式：

```bash
# 項目 3（序列成員共用一格）、項目 4（HumanSL 8,007 對 6,807 的 LDA）、項目 6a／6c（對手頭 AUC）
python scripts/final_assembly/check_loo_prechecks.py
# 項目 5（雙流重排器 gallery 留 2 盤：兩版平均對 25k 版）
python scripts/final_assembly/check_loo_plan_b.py
# 項目 1、2、6 第二部分（MFA-Conformer 全員版留一法、0.8／0.2 混用、全員版對手頭 AUC）
python scripts/final_assembly/check_loo_plan_c.py
```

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
| 雙流重排器 25k／全員 | `runs/b160_dualrerank_25k/final.pt`、`runs/b160_dualrerank_all8007/final.pt` | `4b8aefc8…`、`dd8b1322…` | `scripts/dual_rerank/`，issue #184 |
| MFA-Conformer 全員版（12 epoch） | `runs/c1_mfaconformer/out_all12/arcface/arcface_final.pkl`、`enrolled/mfa_{pub2,priv2}_enr.pkl` | `e8f018bd…`、pub2 `77089fc4…`、priv2 `1daac68b…` | `scripts/mfa_conformer/desk_run_plan_c_all12.sh`，issue #185 |
| MFA-Conformer 6,807 人版（v1） | `runs/c1_mfaconformer/out_v1/arcface/arcface_final.pkl`（2026-11-24 從 Colab 取回）；分池微調後的分數在同目錄 `enrolled/` | `8383d6a289c3bb583b53794de428d65b` | Colab TPU，`scripts/mfa_conformer/run_plan_c.sh` |
| HumanSL 特徵 | 外部模型 `b18c384nbt-humanv0.ckpt`（KataGo v1.15.0 release，`probe_humansl.py` 會自動下載）；監督頭 `runs/a1_humansl/humansl_sup_tr.pt` | 頭 `2ecc9bdc94e7823e4d36d0b948c8e298` | `scripts/humansl/`，issue #183 |

## 尚未進 repo 的部分

- B138 出檔混合：`runs/b138_ep24/sub/` 的 `ens_final_{pool}.npz`、重排器 B78／B110／B131 在它前 20 名的分數（`rr*_{pool}.npz`）與逐盤 embedding，是研究腳本 `runs/b14b_all/submit14b.sh 2 2 runs/b138_ep24/sub` 產生的。這支腳本寫死兩個 worktree 的 `src`（PR #187 的 `feat/ensemble-final` 與 PR #177 的 `feat/moveseq-full-retrain`），還沒整理成 repo 裡的指令。
- MFA-Conformer 的 JAX／Flax／Optax 版本沒有記錄（Colab TPU v5e-1 當時的預設映像）。
- `b18c384nbt-humanv0.ckpt` 桌機沒有存檔，沒有算雜湊；以 KataGo v1.15.0 release 頁面的檔案為準。

## 環境

桌機（Windows 11、RTX 3070 Ti 8 GB）：Python 3.11.16、torch 2.11.0+cu128、numpy 2.4.6、scipy 1.17.1、pandas 3.0.5、scikit-learn 1.9.1。完整套件版本見 [env/gowho_win64_20261124.yml](env/gowho_win64_20261124.yml)（`conda env export`，只用來對版本；建環境照 README「快速開始」）。MFA-Conformer 用 JAX／Flax 在 Colab TPU v5e-1 訓練。

## 外部資源

- OGS 棋譜：za3k.com/ogs，經 OGS 許可轉發；官方 Q&A Q3 確認可用於研究，須註明出處、不再散布。
- KataGo HumanSL `b18c384nbt-humanv0.ckpt`：https://github.com/lightvector/KataGo/releases/tag/v1.15.0

論文：

1. Wu, D. J., *Accelerating Self-Play Learning in Go*, arXiv:1902.10565, 2019.（KataGo）
2. Zhang, Y. et al., *MFA-Conformer: Multi-scale Feature Aggregation Conformer for Automatic Speaker Verification*, Interspeech 2022, arXiv:2203.15249.
3. Gulati, A. et al., *Conformer: Convolution-augmented Transformer for Speech Recognition*, Interspeech 2020, arXiv:2005.08100.
4. Okabe, K., Koshinaka, T., Shinoda, K., *Attentive Statistics Pooling for Deep Speaker Embedding*, Interspeech 2018, arXiv:1803.10963.
5. Hatch, A. O., Peskin, B., Stolcke, A., *Within-Class Covariance Normalization for SVM-based Speaker Recognition*, Interspeech 2006.
6. Deng, J. et al., *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019.
