# gowho — AI CUP 2026 圍棋競賽一：從圍棋棋譜集辨識玩家

給定一組查詢棋譜（5/10/15/20 盤），從 400 位候選玩家中辨識出正解，輸出 Top-5。
競賽期間 2026/09/08 – **11/03**，平台 AIdea。

---

## 目前狀態

| 階段 | 狀態 |
|---|---|
| 資料管線（SGF 解析、棋盤引擎、memmap 打包） | ✅ 可用 |
| 8:1:1 玩家切分 + 本地評分協定 | ✅ 可用 |
| n-gram 布局比對 baseline | ✅ **val Top-5 97.50% / Top-1 92.25%** |
| CNN + Transformer encoder | ⬜ W2–W3，見 [docs/ROADMAP.md](docs/ROADMAP.md) |

> ### ⚠️ 先讀這段再決定要做什麼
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

## 環境安裝

PyTorch 刻意不放在 `environment.yml` 裡：conda-forge 的 GPU build 不如官方 wheel 可靠，
而且兩台機器需要不同的 build。

### 開發機（Arch Linux，無 NVIDIA）

miniforge 是 pacman 套件、裝在 `/opt/miniforge`，**預設不在 PATH**。跑一次：

```bash
/opt/miniforge/bin/conda init zsh   # 之後就能直接用 conda
```

在那之前（或寫進腳本時）用：

```bash
source /opt/miniforge/etc/profile.d/conda.sh
```

然後：

```bash
make env                                    # conda env create -f environment.yml
conda activate gowho
make install                                # torch (cpu) + pip install -e .
make hooks                                  # pre-commit
```

### 訓練機（Windows 原生，RTX 3070 Ti）

用 Miniforge Prompt 或 `conda init powershell` 後的 PowerShell：

```powershell
conda env create -f environment.yml
conda activate gowho
pip install -r requirements-torch-cu.txt    # 先到 pytorch.org 確認 CUDA build
pip install -e .
```

Windows 端沒有 make，直接呼叫 CLI（所有工作邏輯都在裡面，指令與 Linux 相同）：

```powershell
python -m gowho.cli build-dataset --config configs/data.yaml
```

長時訓練透過 SSH 且沒有 tmux，用 `scripts/train_bg.ps1` 背景啟動並 tail log。

---

## 資料流程

```bash
make data          # 解壓 tar.xz -> data/raw/training/   (1.3 GB, 10 個 CSV)
make dataset       # 打包成 memmap                        (440 MB, 約 1 分鐘)
make splits        # 8:1:1 玩家切分
make eval-split    # 產生 val / test 的 mock 候選庫與題目
make ngram         # 跑 baseline
make test          # pytest
```

打包後只需要把 `data/processed/train/`（440 MB）同步到訓練機，
不必在兩台機器各放一份 1.3 GB 的原始 CSV：

```bash
bash scripts/sync_to_trainer.sh user@windows-box
```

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
餵滿 3070 Ti 只需要約 5,000 盤面/秒 —— 快了 25 倍，DataLoader 不會成為瓶頸。
`cache=True` 是必要的：Windows 的 DataLoader 用 spawn，每個 worker 都會重新 JIT。

**棋步顏色不存。** 已驗證黑白嚴格交替、首手為黑、無 pass，所以 ply `t` 的顏色由 `t % 2` 決定。
省下一半儲存空間，也讓整個 store 縮到 440 MB。

---

## 開發約定

- 所有工作邏輯放在 `python -m gowho.cli <cmd> --config <yaml>`，Makefile 只是 Linux 端的薄包裝
- 路徑一律 `pathlib`，進入點一律 `if __name__ == "__main__"` 保護（Windows 用 spawn）
- 設定用 YAML，臨時調整用 `--set key.path=value`，不要改 config 檔來跑實驗
- pre-commit 含 nbstripout，notebook 不會產生無法 review 的 diff
- `data/`、`runs/`、checkpoint 都不進 git
