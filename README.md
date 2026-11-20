# gowho — AI CUP 2026 圍棋競賽一：從圍棋棋譜集辨識玩家

給定某位玩家的幾盤棋，從候選玩家中找出他是誰，輸出 Top-5。平台 AIdea，競賽自 2026/09/08 開始；原定 11/03 截止，11/08 加入新增測試集，新的截止日以 AIdea 公告為準。

| | 原測試集 | 新增測試集 |
|---|---|---|
| 候選人 | 400 人，每人 100 盤 | 600 人，每人 10 盤 |
| 每題 | 5／10／15／20 盤 | 1／2／3／5 盤 |
| 執色 | 只有黑棋 | 黑白混合 |

Public 分數是兩份考卷的平均。

## 目前狀態

2026-11-14：

| 考卷 | Public 分數 | 說明 |
|---|---:|---|
| 原測試集 | 1.0 | `handicap_ep20` + n-gram + Hungarian 指派 |
| 新增測試集 | 約 0.60～0.64 | 同色 prototype + hubness 懲罰；由總分反推 |
| **總分** | **0.80～0.82** | |

還能拉分的只剩新增測試集。切分已改為配合它：val、test 各 600 位候選人（50 位重度 + 550 位一般玩家），train 佔 87% 的棋譜；新切分的重訓 `handicap_split2` 進行中。下一步見 [roadmap](docs/roadmap.md)。

## 文件

| 文件 | 內容 |
|---|---|
| [competition.md](docs/competition.md) | 官方規則、時程、資料與上傳格式、Q&A 全文 |
| [data.md](docs/data.md) | 資料概況、前處理、切分 |
| [analysis.md](docs/analysis.md) | 資料觀察與優化方向：盤數分布、讓先與讓子棋、黑白差異 |
| [model_overview.md](docs/model_overview.md) | 模型架構、訓練、推論 |
| [results.md](docs/results.md) | 評估結果、怎麼看 loss 與準確率 |
| [experiments.md](docs/experiments.md) | 待驗證的問題與優先順序 |
| [roadmap.md](docs/roadmap.md) | 到截止日的計畫 |
| [commands.md](docs/commands.md) | 所有指令速查 |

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
train  7207 players (90.0%),  643509 games (64.4%),   0 candidates
val     400 players ( 5.0%),  177300 games (17.7%), 400 candidates
test    400 players ( 5.0%),  179191 games (17.9%), 400 candidates
```

### 4. 跑 baseline

```bash
python -m gowho.cli ngram --config configs/ngram.yaml
```

7 秒、純 CPU，應該看到 `Top-1 92.25%   Top-5 97.50%`（g100，400 題）。數字對得上就代表整條管線重現成功。

### 5. 訓練與評估 CNN

```bash
python -m gowho.cli train    --config configs/baseline_cnn.yaml --set run.name=<名稱>
python -m gowho.cli cnn-eval --config configs/baseline_cnn.yaml --set run.name=<名稱>
```

一定要帶 `run.name`，否則不同 run 會寫進同一個 log、互相覆蓋 checkpoint。
3070 Ti（8 GB）一個 epoch 約 1 小時、VRAM 4.5 GB。

訓練機不用重跑資料管線：在已經跑完的機器上執行 `bash scripts/sync_to_trainer.sh user@gpu-box`，
把打包好的資料同步過去即可。程式碼走 git。

續跑、融合、epoch sweep、畫圖等指令見 [commands.md](docs/commands.md)。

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
  submission.py    輸出提交檔（格式待確認）
  baselines/       n-gram
  models/          CNN + Transformer、訓練、推論
  cli.py           所有指令的入口
scripts/
  epoch_sweep.py   每個 epoch × 評分集的 loss 與準確率
  fusion_sweep.py  n-gram + CNN 融合權重掃描
  plot_sweep.py    把 sweep 結果畫成圖
  plot_runs.py     多個 run 並排比較：loss 曲線、Top-1 錯誤率、attention lift
tests/
  reference_board.py   獨立的 naive 圍棋實作，交叉驗證 board.py
```

## 開發約定

工程約定

- 所有工作邏輯放在 `python -m gowho.cli <cmd> --config <yaml>`，Makefile 只是 Linux 端的薄包裝
- 路徑一律 `pathlib`，進入點一律 `if __name__ == "__main__"` 保護（Windows 用 spawn）
- 設定用 YAML，臨時調整用 `--set key.path=value`，不要改 config 檔來跑實驗
- pre-commit 含 nbstripout，notebook 不會產生無法 review 的 diff
- `data/`、`runs/`、checkpoint 都不進 git

排版約定

- 遵守[盤古之白](https://github.com/vinta/pangu.js)的規則：中日韓文字與英文字母、數字、符號之間加一個半形空格。
- 中文句子裡的標點一律用全形，例如 `，。：（）`。程式碼、指令、路徑，以及 commit 的 `type(scope): ` 前綴這類語法本身的部分維持半形。

協作約定

- Commit 訊息遵守 [Conventional Commits](https://www.conventionalcommits.org/zh-hant/v1.0.0/)，內容用精簡的中文，例如 `feat(scripts): 新增 fusion_sweep 一次掃融合權重`。
- 分支依用途命名為 `feat/...`、`fix/...`、`docs/...`、`refactor/...` 等，前綴與 commit type 一致。
- 發 PR 時請在 Reviewers 指定對應的隊友。
- 每個 PR 都要用中文寫清楚描述，不要留空。
