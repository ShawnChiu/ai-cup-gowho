# 最終上傳檔與重現

這份文件記錄「目前最後一次上傳」的提交檔是怎麼產生的、用到哪些權重，以及從已存的中間產物重跑的步驟。排名看最後一次上傳；如果之後換了上傳檔，要改這份文件。

研究基準（本地模擬集比較的對象）仍是 B135，見 [results.md](results.md)。各成員的實驗設計與本地數字記在研究 issue（#183、#184、#185、#188、#190、#198），這裡不重複。

這份文件只寫「這次上傳怎麼做的」：用了哪些成員、參數值、權重與各成員的訓練設定、重現步驟、環境與外部資源。各段的原理（架構、公式、訓練目標）見 [model_overview.md](model_overview.md)，指令與設定鍵見 [commands.md](commands.md)。

## 上傳檔

最後一次上傳是 Tier-3（2026-11-24 22 點左右）。它和前一次上傳的 Tier-2 只差對手社群項，其餘各步（含舊題）完全相同，所以 Tier-3 的重現是「先照 Tier-2 的步驟，再多跑一步」。

| 項目 | Tier-3（最後一次上傳） | Tier-2（前一次上傳） |
|---|---|---|
| 檔名 | `runs/submissions/20261124_grand_tier3_f1ppr2.csv` | `runs/submissions/20261124_grand_tier2_final.csv` |
| MD5 | `38a55f9311a940655e92d2d5a671acb1` | `a509afbf4866bc83e365fb88ee29d0ef` |
| SHA256 | `b4620d54115df52ad28c7e515f8be0128c5ea5e175afc377605dcc121eecb481` | `3dacd643f12ff8ef113eb2023e8a136ca895adf30967996374aa0a869d719bfd` |
| 設計紀錄 | issue #198（B170，8,007 人對手社群圖） | issue #190（Tier-2 大合體、全員 8,007 人版驗收規則） |
| 出檔程式 | `scripts/final_assembly/build_tier3_submission.py` | `scripts/final_assembly/build_grand_submission.py` |
| 上傳前檢查 | `scripts/check_submission.py`，`--ref` 為 Tier-2 檔，全部 PASS | `scripts/check_submission.py`（PR #193），以上一份最終候選檔當 `--ref`，全部 PASS |

新題（pub2、priv2）由大合體流程產生。舊題（pub_、priv_）走另一條比較簡單的路徑，只用 B63c 與 B80_enr 兩個序列模型，見下面[舊題](#舊題pub_priv_)一節。出檔程式不會重算舊題，而是從 `--base-csv` 把那 800 列原樣複製過來：Tier-2 的 base 是上一份最終候選檔（`configs/ensemble_final.yaml`，PR #187），Tier-3 的 base 是 Tier-2 檔。這幾份檔的舊題列和 2026-11-21 的 `20261121_v2_seqonly_b63cb80enr_rerankB78025_twoslot003l5_oldB82w10.csv` 逐格相同，所以 B138、B80all、B137 和大合體都沒有用在舊題。

大合體在 B138 出檔混合之上加三個家族：

| 家族 | 研究項目 | 程式 |
|---|---|---|
| KataGo HumanSL 反事實落子殘差特徵（A1） | B158，issue #183 | [`scripts/humansl/`](../scripts/humansl) |
| 雙流重排器 | B159，issue #184 | [`scripts/dual_rerank/`](../scripts/dual_rerank) |
| MFA-Conformer 身分模型（JAX） | B160，issue #185 | [`scripts/mfa_conformer/`](../scripts/mfa_conformer) |

超人版 KataGo 特徵（issue #188，[`scripts/katago_ai/`](../scripts/katago_ai)）本地沒有增益，沒有用在上傳檔。各家族的訓練指令見 [commands.md](commands.md#大合體成員scripts)。

`build_grand_submission.py` 的參數名（`--plan-a`、`--plan-b`、`--plan-c`）沿用開發時的代號：`--plan-a` 是 HumanSL 特徵、`--plan-b` 是雙流重排器、`--plan-c` 是 MFA-Conformer。

## 新題的流程與參數

新題（`pub2_`、`priv2_`）由下列各段依序產生一個「題目 × 候選人」的分數矩陣，最後每題取前 5 名（程式 [build_grand_submission.py](../scripts/final_assembly/build_grand_submission.py) 的 `build_pool`、[build_tier3_submission.py](../scripts/final_assembly/build_tier3_submission.py)）。每段加進來的分數都先 z-score，再以目前矩陣的標準差為單位加權，所以權重是「占幾個標準差」。各段的原理見 model_overview.md 對應的小節。

1. 序列混合：四個序列成員（B138、B80_enr、B90、B80all_enr）的分數等權平均（[序列模型](model_overview.md#序列模型)）。
2. MFA-Conformer：`(1 - w_C)·z(序列混合) + w_C·z(MFA)`，再縮回序列混合的尺度。MFA 分數是全員 12 epoch 版與 v1 各自 z-score 後 0.8 : 0.2 混合（[MFA-Conformer](model_overview.md#mfa-conformer)）。
3. 三個重排器在前 20 名打分：B78 與 B110 先各自 z-score 再平均，當成一項混入；B131 另外混入（[重排器](model_overview.md#重排器)）。
4. 雙流重排器在前 30 名打分，25k 版與全員版平均後混入（[雙流重排器](model_overview.md#雙流重排器)）。
5. 段位先驗與對手社群項（[段位先驗與對手社群項](model_overview.md#段位先驗與對手社群項)）。段位項用五個身分頭讀對手（`b63c, b80raw, b80all, b63call24, mfa_all12`，前兩個 6,807 類，後三個 8,007 類）；社群項的對戰圖見下面 [Tier-3 改了什麼](#tier-3-改了什麼)。
6. KataGo HumanSL 分數：全域 LDA 與 4-view 兩項各自 z-score 後 0.6 : 0.4 混合（[KataGo HumanSL 反事實殘差](model_overview.md#katago-humansl-反事實殘差)）。
7. PSDA 後端分數，成員是 B138、B80_enr、MFA-Conformer（[PSDA 後端](model_overview.md#psda-後端)）。
8. 兩格 Sinkhorn 分配（[兩格 Sinkhorn 分配](model_overview.md#兩格-sinkhorn-分配)）。
9. 前 5 名 logistic regression 重排，只調整前 5 名內的順序；特徵是 B138、B80_enr、MFA-Conformer（兩個版本各一塊）、HumanSL LDA 的逐盤 embedding 加執色（[前 5 名 LR 重排](model_overview.md#前-5-名-logistic-regression-重排)）。

| 參數 | 意義 | 值 |
|---|---|---|
| 序列成員權重 | B138、B80_enr、B90、B80all_enr 的分數 | 等權平均 |
| MFA 版本混合 | 全員 12 epoch 版：v1（各自 z-score） | 0.8 : 0.2 |
| `w_C` | MFA 對序列混合的比重 | 0.65 |
| `a`（B78＋B110） | 兩個重排器 z-score 平均後混入，前 20 名 | 0.25 |
| `a`（B131） | 重排器 B131 混入，前 20 名 | 0.125 |
| 雙流重排器版本混合 | 25k 版：全員版 | 0.5 : 0.5 |
| `a_B` | 雙流重排器混入，前 30 名 | 0.04 |
| 段位項權重 | 單位：標準差；每盤似然取 `α` 次方 | 0.5；`α = 0.5` |
| 社群項權重 | 單位：標準差；認對手的信心門檻 0.5 | 0.2 |
| HumanSL 兩項混合 | 全域 LDA：4-view | 0.6 : 0.4 |
| `w_A` | HumanSL 分數；單位：標準差 | 0.14 |
| PSDA 成員比重 | B138 : B80_enr : MFA | 1 : 1 : 2 |
| `b_PSDA` | PSDA 分數混入 | 0.04 |
| Sinkhorn 溫度 `t`、第二格代價 `λ`、迭代數 | `sinkhorn_bucket_two_slot` | 0.03、5.0、300 |
| LR 正則化 `C`、混合權重 `w` | `top5_local_rerank` | 0.03、0.5 |

**重排器的候選池。** 三個重排器打分用的「前 20 名」不是第 1 步的四成員序列混合，而是另一個只有兩個成員的混合：B138 的原始分數（不分池微調）與 B80 分池微調後的分數的平均，再縮放到 CNN 混合分數的標準差（CNN 權重為 0，只決定尺度；[ensemble.py](../src/gowho/ensemble.py) `combine`，`seq_weight=1.0`）。重排器本身沒有重訓：B78 與 B131 用 B63c 編碼器、B110 用 B80 編碼器；把 B63c 換成 B138 只改了候選池，三個重排器在新的前 20 名重新打分。

## 重現（從已存的中間產物）

一鍵重現：權重包 `gowho_final_checkpoints.zip` 與中間產物包 `gowho_final_intermediates.zip`（Release `final-artifacts`）解壓到專案根目錄後，跑 [`reproduce_final.sh`](../scripts/final_assembly/reproduce_final.sh)，它照下面的步驟（舊題改由 `build_old_questions.py` 從官方 `sample_submission_player_v2.csv` 開始）重出 Tier-2 與 Tier-3，最後比對 MD5。資料準備見 [README](../README.md#重現最終上傳檔)。2026-12-03 在全新 clone、只放官方資料與兩個壓縮包的環境跑過，Tier-2、Tier-3 的 MD5 都和上傳檔相同。

下面是各步驟的細節。需要的程式：這份 repo 的 `scripts/final_assembly/`、`scripts/dual_rerank/` 和 `src/gowho`。出檔程式會把 `runs/b160_dualrerank_all8007/src` 放在 `sys.path` 最前面，那份 `gowho` 和 dev 相同（2026-11-24 逐檔比對）；`runs/b160_dualrerank_all8007/` 裡的 `train_dual_rerank.py`、`model_dual_rerank.py` 和 `scripts/dual_rerank/` 的同名檔相同。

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

# 6. Tier-3：只把對手社群項換成 8,007 人二跳圖（CPU，約 80 秒）。
#    雙流重排器分數預設讀第 3 步的 $FG/plan_b_tier2_*，舊題預設沿用 Tier-2 檔（--base-csv）
CUDA_VISIBLE_DEVICES=-1 $PY scripts/final_assembly/build_tier3_submission.py \
  --tag tier3_f1ppr2 --comm-mode native_3h_8007_ppr2 \
  --out-csv runs/submissions/20261124_grand_tier3_f1ppr2.csv

# 7. 上傳前檢查（參考檔是 Tier-2）
$PY scripts/check_submission.py runs/submissions/20261124_grand_tier3_f1ppr2.csv \
  --ref runs/submissions/20261124_grand_tier2_final.csv
```

第 4 步一定要給 `--plan-b-25k-dir`、`--plan-b-all-dir`。不給的話會讀 `runs/b160_dualrerank_*/dualrr_*.npz`，那是在 B135 候選池打的分數，出來的檔不一樣。

出檔程式用環境變數 `GOWHO_ROOT` 找專案根目錄（`data/`、`runs/`、`scripts/final_assembly/`），沒設時是 `D:\Project\ai-cup-gowho`；專案放在別處（例如 worktree）要先 `export GOWHO_ROOT=$R`。

重跑檢查（2026-11-24 桌機，輸出另放、不覆蓋原檔）：

- Tier-2：只重跑第 4 步、四步全跑（第 3 步用 GPU）兩種，MD5 都和上傳檔相同（`a509afbf…`），1,600 列逐列相同。
- Tier-3：用 repo 裡的 `build_tier3_submission.py` 跑第 6 步，MD5 和上傳檔相同（`38a55f93…`）；第 7 步全部 PASS。不給 `--comm-mode`（預設 `tier2_2h_6807`）並加 `--verify-tier2-repro` 時，同一支程式重現 Tier-2（MD5 `a509afbf…`，分數最大差 1.8e-7）。

### 舊題（pub_、priv_）

400 位候選人各 100 盤黑棋、題目 5～20 盤黑棋。做法（[model_overview.md](model_overview.md#推論)）：B63c 與 B80_enr 的分數平均 → 整個矩陣標準化 → Hungarian 取第 1 名、Sinkhorn 排第 2～5 名。

```bash
# 官方舊題整理成評分集目錄格式（answers.csv 只是佔位，不拿來評分）
python scripts/final_assembly/prep_official.py

# 從權重重跑（GPU 約 30 分）：B63c 推論、B80 在兩池各微調 300 步再推論，最後出檔
bash scripts/final_assembly/run_old_questions.sh runs/oldq <base-csv> <輸出 csv> [對照 csv]

# 只重出最後一步（CPU，讀已存的分數）
python scripts/final_assembly/build_old_questions.py --base-csv <base-csv> --out <輸出 csv> \
  --ref runs/submissions/20261124_grand_tier3_f1ppr2.csv
```

- 研究時程式是 `combine(cnn, seq, seq_weight=1.0)`：CNN 的權重是 0，只拿 CNN 混合分數的標準差當尺度。這個尺度不影響第 1 名，只影響 Sinkhorn 的有效溫度。`build_old_questions.py` 直接用當時兩池的標準差（pub 0.08271114871883146、priv 0.08271693399235358），有那 7 個 CNN 成員的 embedding（`runs/b82_oldq/emb_off/`）時可以用 `--cnn-dir` 重算，結果相同。
- 第 1 名假設一題對一人：成員檢查自己提交的檔案，發現舊題各題的第 1 名已經很接近一對一，因而推測舊題是一對一出題，之後改用 Hungarian 指派的檔案上傳。Public 那一半由提交結果證實；Private 那一半沒有證據。不做這個假設、每題直接取最高分時，priv_ 只有 1／400 題的第 1 名不同（那題第 1、2 名的分數差 0.01 個標準差）。
- 重跑檢查（2026-11-25 桌機）：讀已存的分數重出，舊題 800 列和 Tier-3 上傳檔逐格相同，整檔 MD5 也相同（base 用 Tier-3 檔時）；`--cnn-dir` 重算尺度也相同；`prep_official.py`（當時名為 `prep_official1.py`）的輸出和原本的 `data/interim/official1/` 逐位元相同。從權重跑 `run_old_questions.sh`（GPU）：用已存的微調權重只推論時，兩個模型的分數和研究時逐位元相同（最大差 0），800 列全部相同；重新微調 B80 300 步時，分數最大差約 9e-4（相關 0.999998），第 1 名 800 題全部相同，有 7 列的第 2～5 名順序不同（前 5 名集合不同的有 2 題）。GPU 微調本身不是逐位元可重現，差異只在這個量級。

### Tier-3 改了什麼

`build_tier3_submission.py` 讀進 `build_grand_submission.py` 的函式，只有對手社群項（`community_term`）不同：

| | Tier-2 | Tier-3（`--comm-mode native_3h_8007_ppr2`） |
|---|---|---|
| 對手頭 | 6,807 類的兩顆（`b63c`、`b80raw`） | 8,007 類的三顆（`b80all`、`b63call24`、`mfa_all12`） |
| 對戰圖 | 6,807 個訓練玩家，`heads.npz` 的 `a_opp` 邊 | 8,007 人，`a_opp` 邊加上 `b_opp` 邊（val／test 玩家的對局），信心 ≥ 0.90 |
| 圖運算 | 列正規化鄰接矩陣 `A` | `0.65 A + 0.35 A²`（二跳） |

段位項（5 顆頭）、權重（`--w-comm 0.20` 等）和其他各步都沒變。對戰圖只用訓練棋與 val／test 玩家自己的棋譜，不用任何題目答案。

`--plan-f2-dir`／`--beta-f2`（跨模態雙流重排器）、`--plan-d-*`（issue #196）、`--plan-e-*`／`--use-e-opp-head`（issue #197）這幾組參數都沒有過驗收，上傳檔沒有用；預設值就是 Tier-2 的設定。

`heads.npz` 由 `scripts/opp_community/opp_labels_b120.py embed`（B120，issue #143，GPU 約 7 分）產生：B63c（`runs/moveseq_nextmove_arc12/final.pt`）的身分頭對訓練玩家棋局的對手方（`a_opp`）以及 val／test 玩家棋局的對手方（`b_opp`）算 softmax 的最大值與類別。它寫到 `$GOWHO_ROOT/runs/b120_opplabel/heads.npz`，重跑檢查時把 `GOWHO_ROOT` 指到另一個只接了 `data/` 與該權重的目錄，避免覆蓋。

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

## 對手社群圖與跨模態重排器（issue #198）

issue #198（B170）有兩個互相獨立判讀的子項目：F1 是 8,007 人對手社群圖，用在 Tier-3；F2 是跨模態雙流重排器（MFA-Conformer 逐手特徵＋落子前策略熵），沒有過 v2 big val 門檻，沒有用在上傳檔。各組合的數字記在 issue #198 與 PR。

v2 big val／test 上的評測用共用評測台 [`scripts/grand_eval/grand_bench.py`](../scripts/grand_eval/grand_bench.py)：6,807 人版大合體（MFA-Conformer v1、雙流重排器 25k、HumanSL、段位項與社群項、PSDA、兩格 Sinkhorn、前 5 名 LR）在 v2 big 上的完整流程。同目錄的 `lib146.py`（B146）、`common152.py`、`partA_psda.py`、`partB_xtrans.py`（B152）是它和 `scripts/humansl/`、`scripts/mfa_conformer/` 研究腳本共用的模組，原本只在 `runs/`。

```bash
export GOWHO_ROOT=$(pwd)   # 各腳本沒設時的預設值是開發機的路徑（Windows 或 Linux），不一定對

# F1：官方 pub2＋priv2 未微調 gallery 留一法（CPU，各約 1 分）
python scripts/opp_community/eval_f1_off8007.py       # 社群項 AUC：6,807 圖 2 頭／3 頭、8,007 圖 3 頭一跳／二跳、5 頭
python scripts/opp_community/eval_f1_full_loo_pts.py  # 完整大合體、對稱 9 盤留一法的前 5 名分數

# F1：6,807 人軌（v2 big val 選圖運算與權重，val 過了才看 test）
python scripts/opp_community/eval_f1_local.py
python scripts/opp_community/eval_f1_3h_vs_2h_local.py  # 社群項 2 頭對 3 頭（加 MFA-Conformer v1）

# F2：跨模態雙流重排器
python scripts/cross_modal_rerank/parity_and_bench.py   # PyTorch 版 MFA-Conformer 和 JAX 版 embedding 對齊、注意力 kernel 檢查（GPU）
bash scripts/cross_modal_rerank/launch_colab_f2.sh      # 上傳到 Colab GPU 訓練並打四池（train_cm_rerank.py，參數在 colab_runner_f2.py）
# 用已存權重重打四池（本機 GPU，約 6 分；--out-dir 另放才不會覆蓋 out_v1）
python scripts/cross_modal_rerank/train_cm_rerank.py --data-root data --runs-root runs \
  --mfa-ckpt runs/c1_mfaconformer/out_v1/arcface/arcface_final.pkl --cache-dir runs/f2_cm_rerank/cache \
  --out-dir runs/f2_cm_rerank/rescore --base-scores-dir runs/b135_bundle \
  --tier2-scores-dir runs/final_grand/cand_pool_tier2 --score-only runs/f2_cm_rerank/out_v1/final.pt \
  --top-k 30 --score-pools val test pub2 priv2
python scripts/cross_modal_rerank/eval_f2_grand.py      # v2 big val 掃混合比例 beta 與權重 a_b
```

- `grand_bench.py` 用 `multiprocessing` 的 `fork` 平行跑 LR 重排，只能在 Linux 跑（Windows 會在 `get_context("fork")` 報錯）。用到它的是 `eval_f1_local.py`、`eval_f1_3h_vs_2h_local.py`、`eval_f2_grand.py`；官方池留一法的兩支（`eval_f1_off8007.py`、`eval_f1_full_loo_pts.py`）和出檔程式不用它，Windows 也能跑。
- 重跑檢查（2026-11-24／25，用這份 repo 的腳本）：官方池兩支在桌機、`eval_f1_local.py`、`eval_f1_3h_vs_2h_local.py`、`eval_f2_grand.py` 在 Linux 筆電，輸出的 JSON 和原檔逐位元相同；`opp_labels_b120.py embed` 在桌機 GPU 重跑，`heads.npz` 和原檔逐位元相同。
- 輸出：F1 寫到 `runs/f1_ppr_comm/`；F2 寫到 `runs/f2_cm_rerank/`，`out_v1/` 是重排器權重與四池分數（`dualrr_cm_tier2_{pub2,priv2}.npz` 是 Tier-2 候選池上的分數）。
- `common152.py` 讀 `runs/b140_offloo/desk/meta.parquet`，它和 `data/processed/train/meta.parquet` 是同一個檔（MD5 `70152e12…`），沒有就複製一份。
- 評測台把 LR 重排的結果快取在 `runs/grand_eval_v1/lr_cache/`（第一次會拿 `runs/c1_mfaconformer/lr_cache_plus/` 當起點），下次同一組設定直接讀快取。快取不會因為程式或特徵改了而失效，改了要先刪掉。
- `launch_colab_f2.sh` 用 `colab` 指令列工具（google-colab-cli）開 Colab GPU（先要 A100，要不到改 L4；當時是 L4），結束時把 `out_v1/` 拉回本機。
- F2 訓練的總步數跟硬體有關：`train_cm_rerank.py` 在第 25 步量每步秒數，把 `--steps` 縮成 `--max-minutes` 內跑得完的步數（最少 4,000），cosine 排程照新的總步數走。當時縮成 4,000 步、58 分鐘上限到時停在第 3,708 步（`runs/f2_cm_rerank/driver_f2.log`）。換一張 GPU 重訓，步數和權重都會不同；要比對請用 `out_v1/final.pt` 加 `--score-only` 重打分（2026-11-24 在桌機 3070 Ti 重打四池：打分的格子和 Colab 版相同，分數差在 bf16 誤差內，每題第 1 名 pub2／priv2 全部相同、val／test 99.8% 相同）。

## 成員與權重

權重都在 `runs/`（不進 git）。MD5 是 2026-11-24 在桌機算的。

| 角色 | 權重 | MD5 | 訓練／產生方式 |
|---|---|---|---|
| 序列成員 B138（B63call24，全員 24 epoch） | `runs/moveseq_b63call24/final.pt` | `028586ed22ce2022eddf4eb01b204f16` | `train.player_splits`（PR #177），見 issue #169 |
| 序列成員 B80_enr（分池微調 300 步） | `runs/b80_hd1_{pub2,priv2}_s300/final.pt` | pub2 `8f7c42fb…`、priv2 `fda0e34b…` | commands.md「重現目前最佳」第 2 步 |
| 序列成員 B80all_enr（全員版 B80，分池微調） | `runs/b14b_b80all_{pub2,priv2}_s300/final.pt` | pub2 `35128aed…`、priv2 `41c10c97…` | PR #177，issue #28、#170 |
| 序列成員 B90 | `runs/moveseq_b90_wpool/final.pt` | `c73df549fb13629aef40350434cf294c` | commands.md「重現目前最佳」第 5 步 |
| 舊題序列成員 B63c（未微調） | `runs/moveseq_nextmove_arc12/final.pt` | `907f81f780493387f212615521431d7e` | commands.md「重現目前最佳」第 1 步 |
| 舊題序列成員 B80_enr（在舊題兩池各微調 300 步） | `runs/b82_b80_off{pub,priv}_s300/final.pt`（初始化：`runs/moveseq_nextmove_hd1/final.pt`） | pub `a44214e0488167e0ba2f9dc97bd339ae`、priv `e15ed05ace8521b3fedccbd04311634d` | `scripts/final_assembly/run_old_questions.sh` |
| 對手頭 B80raw／B80all | `runs/moveseq_nextmove_hd1/final.pt`、`runs/moveseq_nextmove_hd1all/final.pt` | `778a496d…`、`121e83d0…` | 同上 |
| 段位配對核 | `runs/b126_opprank/rank_prior.npz` | `fd5eb92bac35b24796ccfdee1011d272` | `rank-prior` 指令 |
| 重排器 B78／B110／B131 | `runs/rerank_b63c/final.pt`、`runs/rerank_b80/final.pt`、`runs/b131_ogsrr/model/final.pt` | `0da6d910…`、`d33c533a…`、`71ddf8a8…` | commands.md「重現目前最佳」第 3、6 步 |
| 雙流重排器 25k／全員 | `runs/b160_dualrerank_25k/final.pt`、`runs/b160_dualrerank_all8007/final.pt` | `4b8aefc8…`、`dd8b1322…` | `scripts/dual_rerank/`，issue #184 |
| MFA-Conformer 全員版（12 epoch） | `runs/c1_mfaconformer/out_all12/arcface/arcface_final.pkl`、`enrolled/mfa_{pub2,priv2}_enr.pkl` | `e8f018bd…`、pub2 `77089fc4…`、priv2 `1daac68b…` | `scripts/mfa_conformer/desk_run_plan_c_all12.sh`，issue #185 |
| MFA-Conformer 6,807 人版（v1） | `runs/c1_mfaconformer/out_v1/arcface/arcface_final.pkl`（2026-11-24 從 Colab 取回）；分池微調後的分數在同目錄 `enrolled/` | `8383d6a289c3bb583b53794de428d65b` | Colab TPU，`scripts/mfa_conformer/run_plan_c.sh` |
| HumanSL 特徵 | 外部模型 `b18c384nbt-humanv0.ckpt`（KataGo v1.15.0 release，`probe_humansl.py` 會自動下載）；監督頭 `runs/a1_humansl/humansl_sup_tr.pt` | 頭 `2ecc9bdc94e7823e4d36d0b948c8e298` | `scripts/humansl/`，issue #183 |
| 對手頭標籤（社群圖的邊，Tier-3 多用 `b_opp`） | `runs/b120_opplabel/heads.npz`（編碼器 `runs/moveseq_nextmove_arc12/final.pt`，MD5 `907f81f7…`） | `a7f18bc3800bb403659048ce25876386` | `scripts/opp_community/opp_labels_b120.py embed`，issue #143 |
| 跨模態雙流重排器（沒用在上傳檔） | `runs/f2_cm_rerank/out_v1/final.pt` | `f5701d22681faf5be7718e1dbe735a35` | `scripts/cross_modal_rerank/`，issue #198 |

### 各成員的訓練設定

指令見 [commands.md](commands.md#重現目前最佳) 與[大合體成員](commands.md#大合體成員scripts)；這裡只記這次上傳用的權重是用什麼設定訓出來的。

**序列模型**（[moveseq.yaml](../configs/moveseq.yaml)，6 層、寬 256、8 head、FFN 1024、dropout 0.1，一盤最多 320 手；ArcFace scale 32、margin 0.2；AdamW weight decay 0.01，batch 128，cosine，梯度裁剪 1.0，混合精度）。

- 下一手預訓練：跑滿 4 小時停在第 7 epoch，held-out 下一手 top-1 0.4946（`runs/moveseq_nextmove_pre/train.log`）。以下三個身分成員都從它起訓，lr 2.5e-4，12 epoch。
- B63c：訓練玩家加上 OGS 全部 29,983 位玩家（每個 epoch 從 3,858,745 盤 OGS 棋中重新抽 874,297 盤），seed 8。上傳檔把這一格換成 B138：同配方，改用官方全部 8,007 位玩家、訓練 24 epoch。
- B80：只留互先與讓一子的棋（`max_handicap=1`），OGS 只加 6,807 位玩家，seed 12，身分頭重新初始化。上傳檔另加全員 8,007 人版的 B80（B80all）當第四個成員。
- B90：B63c 的設定加上依難預測的手加權池化（`γ = 1`，老師 B84）。指令見 `runs/b90_wpool/run_b90.sh`。
- 玩家數與盤數見各 `train.log` 開頭。

**MFA-Conformer v1**（[run_plan_c.sh](../scripts/mfa_conformer/run_plan_c.sh)、`runs/c1_mfaconformer/plan_c.log`）：寬 320、8 層、8 個 head、FFN 1280、MFA 512 維、embedding 320 維，batch 128，seed 42，Colab TPU v5e-1。

- 每個 epoch 抽 1,709,608 盤（官方 train 835,311 盤加 OGS 874,297 盤，OGS 從 29,983 人、3,858,745 盤 `HD ≤ 1` 的池子抽），13,356 步。
- 預訓練 5 epoch（lr 5e-4、warmup 800），held-out 下一手 top-1 0.5134，每 epoch 約 35 分。
- ArcFace 原定 12 epoch（lr 2.5e-4、warmup 1000、5.4 小時上限），第一次在第 1 個 epoch 結尾因程式錯誤（`ValueError: output array is read-only`）中止，重跑改為 7 epoch cosine，每 epoch 約 36 分；重跑的 log 沒有印出學習率，以 `run_plan_c.sh` 的設定為準。
- ArcFace 類別包含 6,807 位訓練玩家與 29,983 位 OGS 玩家，共 36,790 類。第 7 個 epoch 的 holdout top-1 0.6245；單模型在 v2 big val／test 全部 2,000 題、每題直接依分數排名的平均得分（`jax_mfa.py` 內建評估，不是 40 組抽樣分數）0.7964／0.7942，分池微調 300 步後 0.8021／0.7994。

**KataGo HumanSL**：候選池的 gallery 與題目每盤最多取 40 手，LDA 用的訓練玩家棋每人 12 盤、每盤最多 24 手（`colab_runner_plan_ab.py` 的 `--max-samples 40／24`、`--games-per-player 12`）。全域 LDA 在 8,007 位玩家上擬合（6,807 位訓練玩家每人 12 盤共 77,873 盤，加上 val、test 候選人的 gallery 各 6,000 盤；不含 pub2、priv2），WCCN 對角正則 0.15 倍平均特徵值、SNR 門檻 0.08，同色原型收縮 10、hub 懲罰 0.5；4-view 的對角正則 0.2。

**雙流重排器**：

- 25k 版（[colab_runner_b25k.py](../scripts/dual_rerank/colab_runner_b25k.py)、`runs/b160_dualrerank_25k/train.log`）：Colab GPU 上分兩段訓練。第 1 段設定 25,000 步、lr 3e-4、seed 160，150 分鐘上限到時停在第 9,842 步；第 2 段從第 1 段的權重續訓 15,000 步、lr 2e-4、seed 260、240 分鐘上限，合計 24,842 步。每個 episode 12 位玩家，題目側最多 256 手、gallery 側最多 768 手（打分時 1,024 手）；訓練玩家是 6,807 位訓練玩家加 29,983 位 OGS 玩家。
- 全員版（`runs/b160_dualrerank_all8007/run_b_all_now.cmd`、`train.log`）：從 25k 版的權重續訓，桌機 RTX 3070 Ti，12,000 步、lr 1.5e-4、seed 160、115 分鐘上限，實際 80.8 分鐘跑完（2026-11-24）。訓練玩家是官方訓練資料的全部 8,007 人（模擬切分的 train、val、test 都納入），加上同樣的 29,983 位 OGS 玩家，鄰居表共 36,793 人；其他設定和 25k 版相同。因為用到了 v2 big val／test 玩家的棋，全員版不能在本地模擬集評分；混入比例沿用 25k 版在模擬集上的設定。第 12,000 步附近的訓練 episode top-1 約 0.78。

**重排器 B78／B110／B131**：B78 的編碼器是 B63c；B110 的編碼器是 B80，其他同 B78；B131 是 B78 的設定，只留 `HD ≤ 1` 的棋，訓練時另加 OGS 全部玩家（每人最多 60 盤）。

## 尚未進 repo 的部分

- B138 出檔混合：`runs/b138_ep24/sub/` 的 `ens_final_{pool}.npz`、重排器 B78／B110／B131 在它前 20 名的分數（`rr*_{pool}.npz`）與逐盤 embedding，是研究腳本 `runs/b14b_all/submit14b.sh 2 2 runs/b138_ep24/sub` 產生的。這支腳本寫死兩個 worktree 的 `src`（PR #187 的 `feat/ensemble-final` 與 PR #177 的 `feat/moveseq-full-retrain`），還沒整理成 repo 裡的指令。這些產物已收在中間產物包 `gowho_final_intermediates.zip`，重出上傳檔不需要重跑這支腳本。
- MFA-Conformer 訓練 log 沒有印套件版本。同期 Colab TPU 映像的版本見下方「環境」，那是 colab-cli 的歷史紀錄，不是訓練 log 本身；Optax 版本沒有任何紀錄。
- `b18c384nbt-humanv0.ckpt` 桌機沒有存檔，沒有算雜湊；以 KataGo v1.15.0 release 頁面的檔案為準。
- 跨模態雙流重排器訓練時 Colab 上的 torch 版本沒有記錄（log 只記了 L4、bf16 autocast，以及套件路徑 `/usr/local/lib/python3.13/dist-packages/torch`）。下方「環境」的 Colab GPU 版本是事後另開實例查的。
- 其他研究腳本的 import 還指向只在 `runs/` 的目錄：`scripts/final_assembly/check_loo_*.py`（`runs/b134_oppcomm`、`runs/b116_rerank_enroll`、`runs/b127_offloo`、`runs/final_grand`）、`scripts/dual_rerank/` 的評測腳本與 `scripts/mfa_conformer/eval_grand_upgrades.py`（`runs/b152_psda_xtrans`、`runs/b146_midlayer` 等）；`scripts/humansl/eval_plan_a_b135.py`、`fit_all8007_humansl.py`、`scripts/dual_rerank/{build_cand_pools,eval_plan_b,eval_plan_b25k}.py`、`eval_grand_upgrades.py` 的 `ROOT` 仍寫死 Linux 路徑。issue #198 用到的那條鏈（`grand_bench.py` → `eval_plan_a_sup.py`、`eval_plan_a_wccn.py`、`eval_plan_c_and_grand.py`）已改成讀 `scripts/grand_eval/` 與 `GOWHO_ROOT`。

## 環境

桌機（Windows 11、RTX 3070 Ti 8 GB）：Python 3.11.16、torch 2.11.0+cu128、numpy 2.4.6、scipy 1.17.1、pandas 3.0.5、scikit-learn 1.9.1。完整套件版本見 [env/gowho_win64_20261124.yml](env/gowho_win64_20261124.yml)（`conda env export`，只用來對版本；建環境照 README「快速開始」）。MFA-Conformer 用 JAX／Flax 在 Colab TPU v5e-1 訓練。

Colab 的版本（Colab 預設映像會更新，下面不保證等於當時訓練用的映像）：

| | Colab GPU 預設映像 | Colab TPU 映像 |
|---|---|---|
| 來源 | 2026-11-25 另開 T4 實例實測（colab-cli 歷史 `check-ver.jsonl`） | colab-cli 歷史 `gowho-gpu.jsonl`（2026-11-23）、`tmp-v6.jsonl`（2026-11-24，V6E1） |
| Python | 3.13.16 | 3.13 |
| torch | 2.14.1+cu130（CUDA 13.0、cuDNN 92800、driver 580.82.07） | 2.14.1+cpu |
| numpy／scipy／pandas／scikit-learn | 2.4.6／1.16.3／2.2.3／1.6.1 | — |
| JAX／Flax／Optax／Numba | 0.11.1／0.11.2／0.2.8／0.64.0 | 0.11.2／0.11.2／—／0.68.1 |

跨模態雙流重排器在 Colab L4 上用預設 GPU 映像（Python 3.13）訓練；HumanSL 特徵（B158）的 Colab L4 工作也一樣沒有印 torch 版本。colab-cli 歷史紀錄在 polaris 的 `~/.config/colab-cli/history/`，不在 repo。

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
