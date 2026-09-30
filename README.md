# gowho — AI CUP 2026 圍棋競賽一：從圍棋棋譜集辨識玩家

給定一組查詢棋譜（5/10/15/20 盤），從 400 位候選玩家中辨識出正解，輸出 Top-5。
競賽期間 2026/09/08 – **11/03**，平台 AIdea。

---

## 目前狀態

| 階段 | 狀態 |
|---|---|
| 資料管線（SGF 解析、棋盤引擎、memmap 打包） | 可用 |
| 8:1:1 玩家切分 + 本地評分協定 | 可用 |
| n-gram 布局比對 baseline | 可用，**val Top-5 97.50% / Top-1 92.25%** |
| CNN + Transformer encoder | 未開始，W2–W3，見 [docs/roadmap.md](docs/roadmap.md) |

> ### 先讀這段再決定要做什麼
>
> 一個 **7 秒跑完、純 CPU、零神經網路** 的 TF-IDF 布局 n-gram baseline，
> 在忠實複刻競賽協定的本地評分集上拿到 **Top-5 97.50%**（隨機 1.25%），
> 且只用**前 10 手**就有 97.75%。test split 獨立確認 97.00%。
>
> 已排除的作弊可能：gallery 與 query 零重複棋譜；5000 局查詢中只有 5 局與 gallery
> 共用相同的前 30 手；打亂答案後準確率掉回 1.29%（隨機 1.25%）。
>
> **所以「訓練一個大 CNN 來辨識玩家」已經不是主線任務。** 剩下的 2.5% 才是。
> 動手前請先讀 ROADMAP 的「策略修正」一節。

---

## 快速開始

新機器從 clone 到跑出 baseline 約 15 分鐘（conda solve 佔一半）。需要兩樣東西：
這個 repo，以及從 AIdea 下載的 `aicup2026_go_training.tar.xz`（約 440 MB）。
**資料不在 git 裡，也不該在** —— 見「開發約定」。

所有工作邏輯都在 `python -m gowho.cli`，Makefile 只是 Linux/macOS 的薄包裝。
Windows 沒有 make，直接用右欄指令，行為完全相同：

| 工作 | Linux / macOS | 所有平台（含 Windows） |
|---|---|---|
| 解壓資料 | `make data ARCHIVE=<路徑>` | `tar -xf <archive> -C data/raw --exclude "._*"` |
| 打包 | `make dataset` | `python -m gowho.cli build-dataset --config configs/data.yaml` |
| 切分 | `make splits` | `python -m gowho.cli make-splits --config configs/local_eval.yaml` |
| 評分集 | `make eval-split` | `python -m gowho.cli make-eval --config configs/local_eval.yaml` |
| baseline | `make ngram` | `python -m gowho.cli ngram --config configs/ngram.yaml` |
| 同棋力玩家評估 | — | `python -m gowho.cli rank-eval --config configs/ngram.yaml` |
| CNN + Transformer 訓練 | `make train` | `python -m gowho.cli train --config configs/baseline_cnn.yaml` |
| CNN CPU smoke | `make smoke` | `python -m gowho.cli train --config configs/smoke.yaml` |
| CNN 候選評分 | — | `python -m gowho.cli cnn-eval --config configs/baseline_cnn.yaml` |
| 測試 | `make test` | `pytest` |

日常實驗用的完整指令（續跑、TTA、棋力過濾、分數融合、epoch sweep 等）見 [docs/commands.md](docs/commands.md)。
目前 CNN 各 epoch 在不同 gallery 大小下的評估結果見 [docs/results.md](docs/results.md)。

以下逐步說明每一步的產出與該看到的輸出。

### 步驟 1 — 建環境

PyTorch 刻意不放在 `environment.yml` 裡：conda-forge 的 GPU build 不如官方 wheel 可靠，
而且 CPU 機器與 GPU 機器需要不同的 build。

```bash
conda env create -f environment.yml     # python 3.11 + numpy / pandas / numba / sklearn …
conda activate gowho
```

接著依機器選一個 torch：

| 機器 | 指令 |
|---|---|
| 無 NVIDIA GPU（開發、跑 baseline） | `pip install -r requirements-torch-cpu.txt` |
| 有 NVIDIA GPU（訓練機） | 先到 [pytorch.org](https://pytorch.org) 確認 CUDA build，再 `pip install -r requirements-torch-cu.txt` |

最後：

```bash
pip install -e .
pre-commit install      # 選用；含 nbstripout，notebook 不會產生無法 review 的 diff
```

<details>
<summary><b>conda 不在 PATH 上？</b></summary>

- **Windows**：用開始選單的 *Miniforge Prompt*，或跑一次 `conda init powershell` 再重開視窗。
- **Linux**：若 conda 是由系統套件管理器安裝的，通常會落在 `/opt` 底下而不進 PATH。
  跑一次 `<安裝路徑>/bin/conda init <你的 shell>`，或在腳本裡
  `source <安裝路徑>/etc/profile.d/conda.sh`。
- **macOS / 其他**：官方 installer 通常已處理好。
</details>

### 步驟 2 — 驗證環境（不需要資料）

```bash
make test        # 或 pytest
```

**預期**：`69 passed`。測試完全自給自足，不碰 `data/` —— 其中 `tests/reference_board.py`
是獨立的 naive 圍棋實作，用來交叉驗證 numba 版的 `board.py`。
這步過了代表環境沒問題，再去動 1.3 GB 的資料。

### 步驟 3 — 解壓原始資料

```bash
make data ARCHIVE=~/Downloads/aicup2026_go_training.tar.xz
```

Windows（PowerShell，Windows 10 以後內建 bsdtar）：

```powershell
mkdir -Force data\raw
tar -xf <archive>.tar.xz -C data\raw --exclude "._*"
```

`--exclude "._*"` 是必要的：壓縮檔在 macOS 上製作，帶有 AppleDouble sidecar 檔。

**產出**：`data/raw/training/train_{A,B,C,D,1D,2D,3D,4D,5D,6D}.csv` —— **10 個檔、1.3 GB**，每檔 100,000 列。
`make data` 會印 `done: 10 csv files`，檔數不對會警告。

### 步驟 4 — 打包成 memmap store

```bash
make dataset
```

**耗時約 1 分鐘**（逐 chunk 讀，記憶體不會爆）。**產出** `data/processed/train/`，共 440 MB：

| 檔案 | 大小 | 內容 |
|---|---|---|
| `moves.u16` | 424 MB | 所有對局的著手串接，uint16 點位索引 |
| `offsets.i64` | 7.6 MB | int64，長度 `n_games + 1` |
| `meta.parquet` | 8.9 MB | `player_id, game_id, rank, color, n_moves, player_idx, rank_idx` |

**預期最後一行**：`games=1000000 players=8007 ranks=10`。

> 想先確認管線通不通，用 `--set data.limit_per_file=5000` 只打包每檔前 5000 列。

### 步驟 5 — 切分與本地評分集

```bash
make splits
make eval-split
```

`make splits` **產出** `data/interim/splits.csv`（152 KB；`player_idx, split, is_candidate, n_black_games`），並印出：

```
train  6405 players (80.0%),  573404 games (57.3%),   0 candidates
val     801 players (10.0%),  213222 games (21.3%), 400 candidates
test    801 players (10.0%),  213374 games (21.3%), 400 candidates
```

`make eval-split` **產出** `data/interim/local_eval/{val,test}/`，合計約 118 MB：

| 檔案 | 大小（val） | 內容 |
|---|---|---|
| `candidates.csv` | 55 MB | 400 候選 × 100 盤 gallery，官方欄位格式 |
| `questions.csv` | 6.8 MB | 400 題，`question_id, num_games, sgf_1…sgf_20, color_1…color_20` |
| `answers.csv` | 10 KB | 正解；官方不會給，只用於本地評分 |

兩個 split 各印一行 `[val] 400 candidates x 100 gallery games, 400 questions -> …`。
seed 固定（val 用 0、test 用 1），任何機器產出的檔案都相同。

### 步驟 6 — 跑 baseline

```bash
make ngram
```

**耗時 7 秒**，純 CPU。預設跑 val split，**預期輸出**：

```
fitting on 400 candidates
opening n-gram baseline [val split]
Top-1 92.25%   Top-5 97.50%   (n=400, 400 candidates, random Top-5 = 1.25%)
   5 query games: Top-1 85.00%  Top-5 94.00%  (n=100)
  10 query games: Top-1 91.00%  Top-5 96.00%  (n=100)
  15 query games: Top-1 95.00%  Top-5 100.00%  (n=100)
  20 query games: Top-1 98.00%  Top-5 100.00%  (n=100)
```

數字對得上就代表整條管線在新機器上重現成功。試變化不要改 config 檔，用 `--set`：

```bash
python -m gowho.cli ngram --config configs/ngram.yaml --set ngram.n_opening=10
```

要測「同棋力的不同玩家」而不是把十個棋力混在一起，執行：

```bash
python -m gowho.cli rank-eval --config configs/ngram.yaml
```

會先印出全部棋力的結果（與 `ngram` 相同），再依序印出 D、C、B、A、1D 到 6D：

```
opening n-gram baseline [val split, all ranks]
Top-1 92.25%   Top-5 97.50%   (n=400, 400 candidates, random Top-5 = 1.25%)
...
same-rank players [D]
Top-1 95.83%   Top-5 97.92%   (n=48, 46 candidates, random Top-5 = 10.87%)
   5 query games: Top-1 84.62%  Top-5 92.31%  (n=13)
  ...
same-rank players [A]
Top-1 100.00%   Top-5 100.00%   (n=19, 22 candidates, random Top-5 = 22.73%)
```

每個等級只用該等級的候選玩家互相比較，所以候選池從 400 縮到 19–59 人。
括號裡的候選數和隨機基準就是拿來抵銷這件事的：A 的 Top-5 100% 要跟它自己的
22.73% 比，不能跟全體的 1.25% 比，否則會誤以為同棋力反而更好認。

test split 留到最後才碰（`--set eval.run_on=test`）。

### 訓練機可以跳過步驟 3–5

打包後只需要把 `data/processed/train/`（440 MB）與 `data/interim/`（118 MB）同步過去，
不必在兩台機器各放一份 1.3 GB 的原始 CSV。在已經跑完管線的機器上：

```bash
bash scripts/sync_to_trainer.sh user@gpu-box [遠端 repo 路徑]
```

訓練機自己只要做步驟 1–2（torch 裝 cu 版）。程式碼走 git，不走這個腳本。
同一台機器上跑多個實驗時帶 `--set run.name=<名稱>`，log 與 checkpoint 會全部改寫到
`runs/<名稱>/` 底下；不帶就用 config 裡的預設路徑。沒有這個，兩個 run 會接在同一個
log 檔後面，並且互相覆蓋 checkpoint。

> 3070 Ti（8 GB）實測：batch 24、k_plies 32 時約 6 step/s = 4,600 盤面/秒，
> 一個 epoch（23,892 步）約 66 分鐘，VRAM 佔 4.5 GB。長跑前先用
> `--set train.max_steps=200` 量一次自己機器的速度。

---

## 資料規格（已掃過全部 1,000,000 列驗證）

| 項目 | 事實 |
|---|---|
| 檔案 | `train_{A,B,C,D,1D,2D,3D,4D,5D,6D}.csv`，每檔 100,000 列 |
| 欄位 | `player_id,game_id,rank,color,sgf_content`，UTF-8、**CRLF** |
| 玩家 | **8,007 位**，每位只屬於一個 rank |
| 每人局數 | 高度偏斜：中位數 25 盤黑棋，但 1,281 位有 ≥120 盤，最多 1,135 盤 |
| 執色 | 每檔黑白各半 |
| SGF | 一律 `(;SZ[19];B[..];W[..];…)`。**零 pass、零讓子、零分支、無其他 tag** |
| 手數 | 100–380，平均 222 |

棋力 10 級由弱至強：`D < C < B < A < 1D < 2D < 3D < 4D < 5D < 6D`。

`game_id` **不是全域唯一**：每個 rank 檔各自從 `g_0000001` 編起。要唯一識別一盤棋
必須用 `(rank, game_id)`。

### 競賽提供的檔案

- **候選庫**：400 位候選 × 100 盤 = 40,000 盤，僅執黑。`game_id, player_id, sgf_content, color`
- **測試題**：400 題，查詢 5/10/15/20 盤各 100 題，合併於同一列，僅執黑。
  `question_id, num_games, sgf_1…sgf_20, color_1…color_20`

---

## 切分與本地評分協定

切分依**玩家身分**，絕不依棋譜 —— 這是 re-identification 任務，
拿模型訓練過的玩家的棋譜來驗證等於什麼都沒量到。

8:1:1 的切分經過**候選資格分層**：候選人需要 `gallery_size + max(query_sizes)` = 120 盤黑棋，
而只有 1,281/8,007 位符合，隨機切 10% 只會得到約 128 位，湊不出 400 人的候選池。
所以 val 與 test 各先拿 400 位合格玩家，再用一般玩家補到 10% 配額。

```
train  6,405 玩家 (80.0%)   573,404 局 (57.3%)     0 候選
val      801 玩家 (10.0%)   213,222 局 (21.3%)   400 候選   <- 對應 Public
test     801 玩家 (10.0%)   213,374 局 (21.3%)   400 候選   <- 對應 Private，最後才碰
```

> **注意玩家比例與棋譜比例的落差**：候選資格篩的是局數多的玩家，所以 8:1:1 的玩家切分
> 換算成棋譜是 57:21:21。其中 800 位候選玩家就佔了 35.6% 的棋譜（這部分無法避免），
> 另外 802 位「補額」玩家佔 7.0%（這部分可以還給訓練集，見 ROADMAP）。

mock 檔案使用**與官方完全相同的欄位格式**，所以同一套推論程式對 mock 與正式檔都能跑。

---

## 目錄結構

```
src/gowho/
  sgf.py          SGF 解析（定長切片，非通用 parser）
  board.py        numba 圍棋規則：提子、氣、劫
  features.py     盤面 -> 19×19×19 平面；D4 處理；取樣策略
  data.py         memmap store
  splits.py       8:1:1 分層切分
  localeval.py    產生官方格式的 mock 候選庫與題目
  evaluate.py     Top-1/Top-5，含依查詢盤數的分解
  matching.py     聚合、CSLS、rank 先驗、Sinkhorn
  baselines/ngram.py
  models/         W2–W3
  cli.py
tests/
  reference_board.py   獨立的 naive 圍棋實作，用來交叉驗證 board.py
```

### 兩個值得知道的實作決定

**棋盤引擎用 numba，一盤只重放一次。** 特徵建構實測 **126,484 盤面/秒/核心**，
訓練時只需要約 5,000 盤面/秒就能餵滿 GPU —— 快了 25 倍，DataLoader 不會成為瓶頸。
`cache=True` 是必要的：Windows 的 DataLoader 用 spawn，每個 worker 都會重新 JIT。

**棋步顏色不存。** 已驗證黑白嚴格交替、首手為黑、無 pass，所以 ply `t` 的顏色由 `t % 2` 決定。
省下一半儲存空間，也讓整個 store 縮到 440 MB。

---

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
