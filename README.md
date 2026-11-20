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
- 候選人黑白各一個代表向量，題目逐盤比對同色代表；多個模型的分數融合後，前 20 名用重排器調整，最後以 Sinkhorn 指派。
- 目前最佳在本地模擬集（v2 big）val 0.8281、test 0.8182，組成見 [results.md](docs/results.md)。

實驗紀錄在 GitHub issue（label「研究紀錄」）與 PR，不寫在 repo 文件裡。

## 文件

| 文件 | 內容 |
|---|---|
| [competition.md](docs/competition.md) | 官方規則、時程、資料與上傳格式、Q&A 全文 |
| [data.md](docs/data.md) | 資料概況、前處理、切分、外部棋譜 |
| [model_overview.md](docs/model_overview.md) | 模型架構、訓練、推論 |
| [results.md](docs/results.md) | 目前最佳組合與評分方式 |
| [commands.md](docs/commands.md) | 所有指令與設定，含重現目前最佳 |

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
  external.py      外部棋譜（OGS、野狐）轉成 store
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
