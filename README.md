# gowho — AI CUP 2026 圍棋競賽一：從圍棋棋譜集辨識玩家

給定某位玩家的幾盤棋，從候選玩家中找出他是誰，輸出 Top-5。規則與時程見 [competition.md](docs/competition.md)。

| | 原測試集 | 新增測試集 |
|---|---|---|
| 候選人 | 400 人，每人 100 盤 | 600 人，每人 10 盤 |
| 每題 | 5／10／15／20 盤 | 1／2／3／5 盤 |
| 執色 | 只有黑棋 | 黑白混合 |

Public 分數是兩份考卷的平均。

## 方法概覽

- **盤面 CNN** 與**序列模型**把每盤棋轉成棋風向量，用 ArcFace 在訓練玩家上學；候選人沒出現在訓練資料也能比對。
- 序列模型另外用 OGS 外部棋譜加入約 3 萬位訓練玩家。
- 候選人黑白各一個代表向量，題目逐盤比對同色代表；多個模型的分數融合後，前 20 名用三個重排器調整，再加上由對手段位推出的段位先驗與對手社群項，以 Sinkhorn 指派，最後前 5 名再用只看這 5 人的小分類器調整順序。
- 目前最佳只用三個序列模型（不用 CNN 分數），在本地模擬集（v2 big，40 組一人一題）val 0.8607、test 0.8512，組成見 [results.md](docs/results.md)。

實驗紀錄在 GitHub issue（label「研究紀錄」）與 PR，不寫在 repo 文件裡。

## 文件

| 文件 | 內容 |
|---|---|
| [competition.md](docs/competition.md) | 官方規則、時程、資料與上傳格式、Q&A 全文 |
| [data.md](docs/data.md) | 資料概況、前處理、切分、外部棋譜 |
| [model_overview.md](docs/model_overview.md) | 模型架構、訓練、推論 |
| [results.md](docs/results.md) | 目前最佳組合與評分方式 |
| [commands.md](docs/commands.md) | 所有指令與設定，含重現目前最佳 |
| [final_submission.md](docs/final_submission.md) | 最後一次上傳的檔案：組成、權重 MD5、重現步驟、環境與外部資源 |
| [final_method.md](docs/final_method.md) | 最後一次上傳每一段怎麼算分：打分公式、各成員設定、融合與後處理參數 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 開發約定、PR 流程、文件同步規則 |

## 快速開始

需要這個 repo，以及從 AIdea 下載的 `aicup2026_go_training.tar.xz`（約 440 MB）。資料不進 git。
新機器從 clone 到跑出 baseline 約 15 分鐘。

### 1. 建環境

```bash
conda env create -f environment.yml
conda activate gowho
pip install -r requirements-torch-cpu.txt   # 沒有 NVIDIA GPU
pip install -r requirements-torch-cu.txt    # 訓練機；先到 pytorch.org 確認 CUDA 版本
pip install -e .
pre-commit install                          # 選用
```

PyTorch 不放在 `environment.yml`：CPU 與 GPU 機器需要不同的 build。

<details>
<summary>conda 不在 PATH 上？</summary>

- **Windows**：用開始選單的 *Miniforge Prompt*，或跑一次 `conda init powershell` 再重開視窗。
- **Linux**：跑一次 `<安裝路徑>/bin/conda init <你的 shell>`，或 `source <安裝路徑>/etc/profile.d/conda.sh`。
</details>

### 2. 驗證環境（不需要資料）

```bash
pytest
```

應該全部通過。測試不碰 `data/`，過了再去處理資料。

### 3. 資料管線

```bash
tar -xf <archive>.tar.xz -C data/raw --exclude "._*"                  # 解壓，約 1.3 GB
python -m gowho.cli build-dataset --config configs/data.yaml          # 打包，約 1 分鐘
python -m gowho.cli make-splits   --config configs/local_eval.yaml    # 切分
python -m gowho.cli make-eval     --config configs/local_eval.yaml    # 本地評分集
```

`--exclude "._*"` 是必要的：壓縮檔帶有 macOS 的 AppleDouble 檔。Linux／macOS 也可以用 `make data`、`make dataset`、`make splits`、`make eval-split`。

應該看到：

```
games=1000000 players=8007 ranks=10
train  6807 players (85.0%),  869851 games (87.0%),   0 candidates (0 heavy)
val     600 players ( 7.5%),   62758 games ( 6.3%), 600 candidates (50 heavy)
test    600 players ( 7.5%),   67391 games ( 6.7%), 600 candidates (50 heavy)
```

### 4. 跑 baseline

```bash
python -m gowho.cli ngram --config configs/ngram.yaml
```

純 CPU、幾秒鐘，印出 Top-1／Top-5 就代表資料管線可以跑通。

### 5. 訓練與評估 CNN

```bash
python -m gowho.cli train    --config configs/baseline_cnn.yaml --set run.name=<名稱>
python -m gowho.cli cnn-eval --config configs/baseline_cnn.yaml --set run.name=<名稱>
```

一定要帶 `run.name`，否則不同 run 會寫進同一個 log、互相覆蓋 checkpoint。
3070 Ti（8 GB）一個 epoch 約 1 小時、VRAM 4.5 GB。

訓練機不用重跑資料管線：在已經跑完的機器上執行 `bash scripts/sync_to_trainer.sh user@gpu-box`，
把打包好的資料同步過去即可。程式碼走 git。

序列模型、外部棋譜、融合與提交檔的指令見 [commands.md](docs/commands.md)。

## 目錄結構

```
src/gowho/
  sgf.py           SGF 解析（定長切片）
  board.py         numba 圍棋規則：提子、氣、劫
  features.py      盤面 → 19 channel 特徵；抽樣、旋轉
  data.py          memmap store
  splits.py        依玩家切分
  localeval.py     產生官方格式的本地評分集
  evaluate.py      Top-1／Top-5、官方分數、評分集 loss
  matching.py      CSLS、段位先驗、Sinkhorn、分數融合
  scoring.py       同色原型、hubness 等打分規則
  ensemble.py      多模型分數融合、重排、兩格 Sinkhorn
  rankprior.py     對手錨定段位先驗：配對核、對手段位、段位後驗
  external.py      外部棋譜（OGS）轉成 store
  submission.py    輸出提交檔
  baselines/       n-gram
  models/          CNN + Transformer、訓練、推論
  moveseq/         序列模型：真實盤面特徵、訓練、推論
  rerank/          前 20 名重排器
  cli.py           所有指令的入口
scripts/
  check_official.py  官方考卷統計與重複檢查
  moveseq_embed.py   序列模型在正式題與模擬集的 embedding
  score_lab.py       打分實驗台（用快取的向量試打分規則）
  epoch_sweep.py     每個 epoch × 評分集的 loss 與準確率
  plot_sweep.py      把 sweep 結果畫成圖
  plot_runs.py       多個 run 並排比較
  humansl/           KataGo HumanSL 反事實落子殘差特徵（B158）
  katago_ai/         超人版 KataGo 特徵（issue #188，沒採用）
  dual_rerank/       雙流重排器（B159）
  mfa_conformer/     MFA-Conformer 身分模型，JAX（B160）
  final_assembly/    最後上傳檔的出檔程式與官方池留一法檢查
  opp_community/     8,007 人對手社群圖：對手頭標籤與評測（B170，issue #198）
  cross_modal_rerank/ 跨模態雙流重排器（issue #198，沒採用）
  grand_eval/        v2 big 上的大合體評測台與研究腳本共用模組
tests/
  reference_board.py   獨立的 naive 圍棋實作，交叉驗證 board.py
```

## 參與開發

開發約定、PR 流程，以及改程式時要同步更新哪些文件，見 [CONTRIBUTING.md](CONTRIBUTING.md)。
