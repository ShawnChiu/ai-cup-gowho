# gowho — AI CUP 2026 圍棋競賽一：從圍棋棋譜集辨識玩家

TEAM_10957。給定某位玩家的幾盤棋，從候選玩家中找出他是誰，輸出 Top-5。規則與時程見 [competition.md](docs/competition.md)。

| | 原測試集 | 新增測試集 |
|---|---|---|
| 候選人 | 400 人，每人 100 盤 | 600 人，每人 10 盤 |
| 每題 | 5／10／15／20 盤 | 1／2／3／5 盤 |
| 執色 | 只有黑棋 | 黑白混合 |

最後一次上傳：Private Leaderboard **0.9180284（第 6 名）**。檔案 `20261124_grand_tier3_f1ppr2.csv`，MD5 `38a55f9311a940655e92d2d5a671acb1`，可以用下面[重現最終上傳檔](#重現最終上傳檔)的步驟逐位元重現。

## 方法概覽

每個模型把一盤棋轉成一個棋風向量，用 ArcFace 在訓練玩家上學，所以考試時的候選人不必出現在訓練資料裡。訓練資料另外加入 OGS 公開棋譜的約 3 萬位玩家。

**新增測試集（pub2、priv2）** 由九段依序產生「題目 × 候選人」分數矩陣，每段先 z-score 再以目前矩陣的標準差為單位加權：

1. 落子序列模型：四個 6 層 Transformer 成員等權平均，用同色原型比對並扣 hubness 懲罰
2. 全盤面 MFA-Conformer（JAX）
3. 三個跨注意力重排器，在前 20 名重新打分
4. 兩版解耦雙流重排器，在前 30 名重新打分
5. 由對手段位推出的段位先驗，加上 8,007 人對戰圖的二跳社群項
6. 凍結 KataGo HumanSL 網路的反事實落子殘差特徵（全域 LDA 與 4-view）
7. PSDA 後端
8. 跨盤數組的兩格 Sinkhorn 指派
9. 前 5 名 logistic regression 重排

**原測試集（pub、priv）** 只用兩個序列模型平均，Hungarian 指派第 1 名、Sinkhorn 排第 2～5 名。

各段原理見 [model_overview.md](docs/model_overview.md)；這次上傳用的成員、參數值與權重見 [final_submission.md](docs/final_submission.md)。實驗紀錄在 GitHub issue（label「研究紀錄」）與 PR。

## 文件

| 文件 | 內容 |
|---|---|
| [final_submission.md](docs/final_submission.md) | **最後一次上傳**：九段流程與參數值、各成員權重與訓練設定、MD5、重現步驟、環境與外部資源 |
| [model_overview.md](docs/model_overview.md) | 方法：各模型的架構、訓練目標、打分公式與融合各段的原理 |
| [commands.md](docs/commands.md) | 所有指令與設定鍵，含各成員的訓練指令 |
| [data.md](docs/data.md) | 資料概況、前處理、切分、外部棋譜（OGS） |
| [competition.md](docs/competition.md) | 官方規則、時程、資料與上傳格式、Q&A 全文 |
| [results.md](docs/results.md) | 本地模擬集上的研究基準與評分方式 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 開發約定、PR 流程、文件同步規則 |

## 快速開始

### 1. 建環境

```bash
conda env create -f environment.yml
conda activate gowho
pip install -r requirements-torch-cpu.txt   # 沒有 NVIDIA GPU
pip install -r requirements-torch-cu.txt    # 有 GPU；先到 pytorch.org 確認 CUDA 版本
pip install -e .
```

PyTorch 不放在 `environment.yml`：CPU 與 GPU 機器需要不同的 build。開發機的完整套件版本見 [docs/env/gowho_win64_20261124.yml](docs/env/gowho_win64_20261124.yml)（只用來對版本）。Windows 與 Linux 都可以跑；Windows 上的 `.sh` 腳本用 Git Bash 執行。

<details>
<summary>conda 不在 PATH 上？</summary>

- **Windows**：用開始選單的 *Miniforge Prompt*，或跑一次 `conda init powershell` 再重開視窗。
- **Linux**：跑一次 `<安裝路徑>/bin/conda init <你的 shell>`，或 `source <安裝路徑>/etc/profile.d/conda.sh`。
</details>

### 2. 驗證環境（不需要資料）

```bash
pytest
```

應該全部通過。測試不碰 `data/`。

### 3. 資料

需要兩份官方資料，都不進 git：

- 訓練資料 v1.1：[AILAB-NDHU/aicup2026-go-dataset](https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/tag/v1.1) 的 `aicup2026_go_training_v1.1.tar.xz`（210 MB，SHA-256 `e0880a3e…2395e`）
- 測試資料：AIdea 競賽頁下載的官方測試包，把裡面的 `tests/` 資料夾（`player_identification_*.csv`、`sample_submission_player_v2.csv`）放到 `data/raw_tests_20261108_extract/tests/`

```bash
mkdir -p data/raw_v1.1
tar -xf aicup2026_go_training_v1.1.tar.xz -C data/raw_v1.1                 # → data/raw_v1.1/training/train_*.csv，約 1.3 GB
python -m gowho.cli build-dataset --config configs/data.yaml               # 打包 → data/processed/train/，約 1 分鐘
python -m gowho.cli make-splits   --config configs/local_eval.yaml         # 依玩家切分 → data/interim/splits_v2.csv
python scripts/final_assembly/prep_official.py                             # 官方考卷 → data/interim/official{1,2}/
```

`make-splits` 應該印出：

```
train  6807 players (85.0%),  869851 games (87.0%),   0 candidates (0 heavy)
val     600 players ( 7.5%),   62758 games ( 6.3%), 600 candidates (50 heavy)
test    600 players ( 7.5%),   67391 games ( 6.7%), 600 candidates (50 heavy)
```

要訓練或在本地模擬集上評估時，另外建本地評分集（v2 big，2,000 題）：

```bash
python -m gowho.cli make-eval --config configs/local_eval.yaml \
  --set eval.questions_per_size=500 --set eval.out_dir=data/interim/v2/eval_v2_big
```

最快的檢查是 n-gram 基線（純 CPU、幾秒鐘）：`python -m gowho.cli ngram --config configs/ngram.yaml`，印出 Top-1／Top-5 就代表資料管線可以跑通。

## 重現最終上傳檔

分三層，依可用的時間與硬體選一層。

### A. 從權重與中間產物重出上傳檔（約 5 分鐘）

需要上面「快速開始」的 1、3 兩步，以及兩個壓縮包（[Release `final-artifacts`](https://github.com/ShawnChiu/ai-cup-gowho/releases/tag/final-artifacts)）：

| 壓縮包 | 大小 | 內容 |
|---|---|---|
| `gowho_final_checkpoints.zip` | 1.08 GB | 最後一次上傳用到的模型權重（23 個檔） |
| `gowho_final_intermediates.zip` | 0.51 GB | 出檔用的分數矩陣與逐盤 embedding、最後上傳的 CSV 本身（`runs/submissions/`）、報告圖表的產生程式（`report_figures/`）；不含任何棋譜 |

兩包的目錄結構都和 `runs/` 相同，解壓到專案根目錄（各附 `README.md` 與 `MD5SUMS.txt`）：

```bash
unzip gowho_final_checkpoints.zip   'runs/*'
unzip gowho_final_intermediates.zip 'runs/*'
bash scripts/final_assembly/reproduce_final.sh
```

[`reproduce_final.sh`](scripts/final_assembly/reproduce_final.sh) 依序做：舊題 800 列 → 新題不含雙流重排器的分數 → 兩個雙流重排器打分（需要 NVIDIA GPU，各約 10 秒）→ Tier-2 大合體 → Tier-3（換成 8,007 人社群圖）→ 上傳前格式檢查。最後印出：

```
Tier-2  a509afbf4866bc83e365fb88ee29d0ef  （上傳檔 a509afbf4866bc83e365fb88ee29d0ef）
Tier-3  38a55f9311a940655e92d2d5a671acb1  （最後一次上傳 38a55f9311a940655e92d2d5a671acb1）
重現成功：runs/repro/tier3.csv 和最後一次上傳檔逐位元相同
```

輸出都在 `runs/repro/` 與 `runs/final_grand/repro_*`。這條路徑在全新 clone、只放官方資料與兩個壓縮包的環境實測過（Windows 11、RTX 3070 Ti，4 分 34 秒）。

### B. 從權重重算中間產物

每個中間產物由哪個指令產生，見 `gowho_final_intermediates.zip` 裡的 `README.md`，以及 [final_submission.md](docs/final_submission.md#成員與權重)「成員與權重」一節。大多是 `moveseq-eval`、`rerank-score` 與 `scripts/` 下各家族的打分腳本，GPU 上各需幾分鐘到半小時。

### C. 從頭訓練

依序（指令都在 [commands.md](docs/commands.md)；時間以 RTX 3070 Ti 8 GB 為準）：

| 步驟 | 指令位置 | 硬體與時間 |
|---|---|---|
| 1. OGS 外部棋譜（13 GB 下載）→ `data/processed/ogs/` | commands.md「外部棋譜（OGS）」 | CPU |
| 2. 序列模型下一手預訓練 | commands.md「序列模型」 | GPU，4 小時 |
| 3. 序列成員 B63c、B138（全員 24 epoch）、B80、B80all、B84 下一手頭 → B90；B80 系列在 pub2、priv2 各微調 300 步 | commands.md「重現目前最佳」1、2、5 步與「重現最終提交檔」 | GPU，每個 12 epoch 成員約 6 小時 |
| 4. 跨注意力重排器 B78、B110、B131 | commands.md「重現目前最佳」3、6 步 | GPU，各約 2.5 小時 |
| 5. MFA-Conformer v1 與全員版 | `scripts/mfa_conformer/run_plan_c.sh`、`desk_run_plan_c_all12.sh` | JAX，Colab TPU v5e-1 |
| 6. KataGo HumanSL 殘差特徵與 LDA | commands.md「大合體成員」 | GPU 抽特徵、CPU 閉式解 |
| 7. 雙流重排器 25k 版與全員版 | commands.md「大合體成員」、[final_submission.md](docs/final_submission.md#各成員的訓練設定) | GPU，數小時 |
| 8. 對手頭標籤、段位配對核 | commands.md「大合體成員」、「對手錨定段位先驗」 | GPU 約 7 分鐘、CPU |
| 9. B138 出檔混合與三個重排器在它前 20 名的分數（`runs/b138_ep24/sub/`） | `OUT=runs/b138_ep24/sub bash scripts/final_assembly/make_b138_sub.sh`（commands.md「重現最終提交檔」） | GPU，約 2 分鐘 |
| 10. 由權重產生其餘中間產物，再跑 A 的 `reproduce_final.sh` | 見 B | — |

從頭訓練的限制（詳見 [final_submission.md](docs/final_submission.md#尚未進-repo-的部分)「尚未進 repo 的部分」）：

- 從頭重訓的模型與已存權重不會逐位元相同（GPU 非決定性、Colab 硬體不同），結果只會在浮點誤差的量級內不同。
- 部分研究用的驗證腳本預設 Linux 路徑，跑之前先 `export GOWHO_ROOT=$(pwd)`。

## 主要模組的輸入與輸出

| 模組 | 輸入 | 輸出 |
|---|---|---|
| `build-dataset`（`sgf.py`、`data.py`） | `data/raw_v1.1/training/train_*.csv` | `data/processed/train/`：`moves.u16`、`offsets.i64`、`meta.parquet`（memmap 棋譜庫） |
| `make-splits`（`splits.py`） | 棋譜庫 | `data/interim/splits_v2.csv`（依玩家切 train／val／test） |
| `make-eval`（`localeval.py`） | 棋譜庫、切分 | `data/interim/v2/eval_v2_big/{val,test}/`（官方格式的模擬考卷） |
| `prep_official.py` | 官方測試包 | `data/interim/official{1,2}/`（官方考卷，同評分集格式） |
| `build-external`（`external.py`） | OGS `sgfs-by-date.tar.gz` | `data/processed/ogs/`（去重、防洩漏後的外部棋譜庫） |
| `moveseq-train`（`moveseq/`） | 棋譜庫（＋OGS） | `runs/<名稱>/final.pt` |
| `moveseq-eval` | 權重、考卷 | 題目 × 候選人分數 `scores_*.npz`；逐盤與對手 embedding `*.npz` |
| `rerank-train`／`rerank-score`（`rerank/`） | 序列模型權重、融合分數 | 重排器權重；前 20 名分數 `*.npz` |
| `rank-prior`（`rankprior.py`） | 對手頭輸出 `heads.npz` | 段位配對核 `rank_prior.npz` |
| `scripts/mfa_conformer/` | 棋譜庫（＋OGS） | `arcface_final.pkl`、embedding 與分池微調後分數 `*.npz` |
| `scripts/humansl/` | KataGo `b18c384nbt-humanv0.ckpt`、考卷 | 殘差 embedding、LDA／4-view 分數 `*.npz` |
| `scripts/dual_rerank/` | 序列模型權重、候選池分數 | 重排器權重；前 30 名分數 `dualrr_*.npz` |
| `scripts/final_assembly/build_*_submission.py` | 以上各項的分數與 embedding | 1,600 列提交檔 CSV，與 `runs/final_grand/<tag>/S_grand_*.npz` |
| `scripts/check_submission.py` | 提交檔 CSV、官方測試包 | 上傳前格式檢查（PASS／FAIL） |

## 目錄結構

```
src/gowho/
  sgf.py           SGF 解析（定長切片）
  board.py         numba 圍棋規則：提子、氣、劫
  data.py          memmap 棋譜庫
  splits.py        依玩家切分
  localeval.py     產生官方格式的本地評分集
  evaluate.py      Top-1／Top-5、官方分數、評分集 loss
  matching.py      CSLS、段位先驗、Sinkhorn、分數融合
  scoring.py       同色原型、hubness 等打分規則
  ensemble.py      多模型分數融合、重排、兩格 Sinkhorn、前 5 名 LR 重排
  rankprior.py     對手錨定段位先驗：配對核、對手段位、段位後驗
  external.py      外部棋譜（OGS）轉成棋譜庫
  submission.py    輸出提交檔
  moveseq/         序列模型：真實盤面特徵、訓練、推論
  rerank/          前 20 名跨注意力重排器
  baselines/       n-gram 基線
  features.py、models/   早期的盤面模型（最後一次上傳沒有用到）
  cli.py           所有指令的入口
scripts/
  final_assembly/    最後上傳檔的出檔、重現（reproduce_final.sh、make_b138_sub.sh）與官方池留一法檢查
  humansl/           KataGo HumanSL 反事實落子殘差特徵（issue #183）
  mfa_conformer/     MFA-Conformer 身分模型，JAX（issue #185）
  dual_rerank/       解耦雙流重排器（issue #184）
  opp_community/     8,007 人對手社群圖：對手頭標籤與評測（issue #198）
  grand_eval/        v2 big 上的大合體評測台與研究腳本共用模組
  katago_ai/         超人版 KataGo 特徵（issue #188，沒採用）
  cross_modal_rerank/ 跨模態雙流重排器（issue #198，沒採用）
  ogs_ablation/      外部資料（OGS）消融：有／無 OGS 全部重訓的比較（issue #204，研究腳本原樣保留）
  check_submission.py  上傳前格式檢查
  check_official.py    官方考卷統計與重複檢查
  score_lab.py         打分實驗台（用快取的向量試打分規則）
tests/
  reference_board.py   獨立的 naive 圍棋實作，交叉驗證 board.py
```

## 外部資源

- OGS 公開棋譜：[za3k.com/ogs](https://za3k.com/ogs/) 的 2025 年版 `sgfs-by-date.tar.gz`，經 OGS 許可轉發，依官方 Q&A Q3 用於研究並註明出處，不再散布。
- KataGo HumanSL 預訓練模型 `b18c384nbt-humanv0.ckpt`：[KataGo v1.15.0 release](https://github.com/lightvector/KataGo/releases/tag/v1.15.0)，全程凍結權重，只抽特徵；`scripts/humansl/probe_humansl.py` 會自動下載。

其餘模型都由本隊從頭訓練。OGS 對分數的貢獻（有／無 OGS 全部重訓，test 模擬集 p=0.08 差 +0.0320）見 issue #204 與 [`scripts/ogs_ablation/`](scripts/ogs_ablation/README.md)。

## 參與開發

開發約定、PR 流程，以及改程式時要同步更新哪些文件，見 [CONTRIBUTING.md](CONTRIBUTING.md)。
