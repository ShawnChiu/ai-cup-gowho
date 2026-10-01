# 指令速查

日常實驗用的指令總表，可直接複製貼上。第一次在新機器上安裝、各步驟的預期輸出與檔案大小，
請看 [README 的「快速開始」](../README.md#快速開始)。

所有指令都假設 `gowho` conda 環境已啟用，且在 repo 根目錄執行。以下指令在 Windows（PowerShell）
與 Linux / macOS 上都相同。

---

## 通用形式

```bash
python -m gowho.cli <command> --config <yaml> [--set key.path=value ...] [--log-level DEBUG]
```

| 參數 | 說明 |
|---|---|
| `<command>` | `build-dataset`、`make-splits`、`make-eval`、`ngram`、`rank-eval`、`train`、`cnn-eval` |
| `--config` | 必填。config 可用 `inherits:` 繼承另一份 |
| `--set` | 可重複。臨時覆寫 config 值，**跑實驗不要改 config 檔** |
| `--set run.name=<名稱>` | 把 log 與 checkpoint 改寫到 `runs/<名稱>/`（`train.log`、`checkpoints/`、`final.pt`）。明確給的 `--set train.checkpoint=…` 仍優先 |

---

## 1. 資料管線（一次性）

```bash
# 解壓（Linux / macOS 可用 make data ARCHIVE=<路徑>）
tar -xf <archive>.tar.xz -C data/raw --exclude "._*"

# 打包成 memmap store → data/processed/train/
python -m gowho.cli build-dataset --config configs/data.yaml

# 玩家切分（val／test 各 400 位候選人，其餘進 train）→ data/interim/splits_full.csv
# 改版說明見 docs/splits.md
python -m gowho.cli make-splits --config configs/local_eval.yaml

# val / test 的 mock 候選庫與題目 → data/interim/local_eval/{val,test}/
python -m gowho.cli make-eval --config configs/local_eval.yaml
```

只想確認管線通不通，打包時每檔只取前 5000 列：

```bash
python -m gowho.cli build-dataset --config configs/data.yaml --set data.limit_per_file=5000
```

### 不同 gallery 大小的評分集

每位候選玩家的 gallery 盤數不同，各自輸出到 `data/interim/local_eval_g<N>/`：

```bash
python -m gowho.cli make-eval --config configs/local_eval_g1.yaml
python -m gowho.cli make-eval --config configs/local_eval_g5.yaml
python -m gowho.cli make-eval --config configs/local_eval_g7.yaml
python -m gowho.cli make-eval --config configs/local_eval_g10.yaml
```

沒有對應 config 的大小用 `--set` 指定，例如 epoch sweep 需要的 gallery 30：

```bash
python -m gowho.cli make-eval --config configs/local_eval.yaml --set eval.gallery_size=30 --set eval.out_dir=data/interim/local_eval_g30
```

評估時用 `--set eval.out_dir=data/interim/local_eval_g5` 指向對應的評分集。

---

## 2. n-gram baseline（純 CPU，約 7 秒）

```bash
python -m gowho.cli ngram --config configs/ngram.yaml

# 同棋力玩家互相比較（先印全體結果，再依 D、C、B、A、1D…6D 各印一次）
python -m gowho.cli rank-eval --config configs/ngram.yaml
```

常用 `--set`：

| 設定 | 預設 | 說明 |
|---|---|---|
| `ngram.n_opening` | `30` | 只取前幾手 |
| `ngram.orders` | `[1,2,3]` | n-gram 階數 |
| `ngram.min_df` | `2` | TF-IDF 最小文件頻率 |
| `ngram.query_aggregation` | `mean` | 查詢棋譜的聚合方式 |
| `ngram.csls` / `ngram.csls_k` | `false` / `10` | CSLS 重新計分 |
| `ensemble.ngram_scores_path` | 未設 | 把分數矩陣連同題目、候選人 id 與評分集指紋存成 `.npz`，給 CNN 融合用 |

---

## 3. CNN 訓練

```bash
# CPU smoke：1 步、極小模型，確認整條訓練路徑能跑
python -m gowho.cli train --config configs/smoke.yaml

# 正式訓練（GPU 機）
python -m gowho.cli train --config configs/baseline_cnn.yaml --set run.name=<名稱>
```

長跑前先量自己機器的速度：

```bash
python -m gowho.cli train --config configs/baseline_cnn.yaml --set run.name=speedtest --set train.max_steps=200
```

從 checkpoint 續跑（權重、AdamW 狀態與 step / epoch 計數會還原）：

```bash
python -m gowho.cli train --config configs/baseline_cnn.yaml --set run.name=<新名稱> --set train.resume=runs/<舊名稱>/final.pt --set train.epochs=2 --set train.schedule_epochs=10
```

| 設定 | 預設 | 說明 |
|---|---|---|
| `train.epochs` | `1` | 這次執行跑幾個 epoch |
| `train.max_steps` | `null` | 這次執行最多再跑幾步；長跑請用 `epochs` 切，不要用步數 |
| `train.resume` | `null` | 續跑的 checkpoint 路徑 |
| `train.schedule_epochs` | `null` | LR 曲線涵蓋的總 epoch 數；分段續跑時設成總目標，才會是一條連續的 cosine |
| `train.lr_schedule` | `cosine` | `cosine` 或 `none`（warmup 後維持定值） |
| `train.batch_size` | `24` | 3070 Ti 8 GB 實測可用 |
| `train.num_workers` | `4` | DataLoader worker 數 |

---

## 4. CNN 評估

`cnn-eval` 讀 `train.checkpoint`，所以帶同一個 `run.name` 就會評估那次訓練的 `final.pt`：

```bash
python -m gowho.cli cnn-eval --config configs/baseline_cnn.yaml --set run.name=<名稱>

# 或直接指定 checkpoint
python -m gowho.cli cnn-eval --config configs/baseline_cnn.yaml --set train.checkpoint=runs/<名稱>/checkpoints/step_00020000.pt
```

| 設定 | 預設 | 說明 |
|---|---|---|
| `eval.d4_tta` | `false` | D4 八向對稱測試時增強，僅限 `random_d4` 訓練的 checkpoint |
| `eval.ply_samples` | `1` | 每盤取樣幾次平均，時間成正比增加 |
| `eval.embedding_batch_size` | `32` | 編碼時的 batch 大小 |
| `eval.rank_filter` | `false` | 依 rank head 預測的棋力過濾候選池 |
| `eval.rank_tolerance` | `1` | 棋力過濾允許的等級差 |

### n-gram + CNN 分數融合

兩步驟，兩邊必須用**同一個評分集與 split**（`eval.out_dir`、`eval.run_on` 要一致），不一致時 `cnn-eval` 會直接報錯：

```bash
# 1. 存 n-gram 分數
python -m gowho.cli ngram --config configs/ngram.yaml --set ensemble.ngram_scores_path=runs/ngram_scores.npz

# 2. CNN 評估時讀進來融合
python -m gowho.cli cnn-eval --config configs/baseline_cnn.yaml --set run.name=<名稱> --set ensemble.ngram_scores_path=runs/ngram_scores.npz --set ensemble.ngram_weight=0.5 --set ensemble.cnn_weight=0.5
```

`ensemble.normalize` 預設 `true`，融合前先把兩邊分數標準化。

要一次比較多組權重，用 `scripts/fusion_sweep.py`。它把 CNN 與 n-gram 的分數矩陣各算一次，
在記憶體裡掃 評分集 × `ngram_weight`（`cnn_weight = 1 - ngram_weight`）× 查詢盤數，
不必先存 `.npz`。`ngram_weight` 為 0 和 1 時就是兩個單一模型，可以拿來對照 `results.md`。

```bash
# 預設：epoch 7 checkpoint、全部 8 個評分集、12 組權重
python scripts/fusion_sweep.py --out runs/cnn_10ep/fusion_sweep/val.csv

# 指定 checkpoint、評分集與權重
python scripts/fusion_sweep.py --checkpoint runs/<名稱>/final.pt --eval-dirs data/interim/local_eval_g100_big data/interim/local_eval_g30_big --weights 0 0.1 0.2 0.3
```

其他參數：`--ngram-config`、`--split`、`--batch-size`、`--ply-samples`、`--seed`。

---

## 5. Epoch sweep

對一次訓練的每個 epoch checkpoint，掃評分集（gallery 大小）× 查詢盤數 {5, 10, 15, 20}，
輸出一份 CSV。預設掃 gallery 100 與 30，需要先建好 gallery 30 的評分集（見第 1 節）。

`--eval-dirs` 可一次給多個評分集：只編碼 gallery 最大的那份，其餘必須是它的前綴
（同一個 seed 建出來的就是），每多一個評分集只多編碼它自己的查詢題。

```bash
python scripts/epoch_sweep.py --run runs/<名稱>

# 只掃部分 epoch、指定輸出
python scripts/epoch_sweep.py --run runs/<名稱> --epochs 3 5 10 --out runs/<名稱>/sweep.csv

# 一次掃多個 gallery 大小
python scripts/epoch_sweep.py --run runs/<名稱> --eval-dirs data/interim/local_eval data/interim/local_eval_g30 data/interim/local_eval_g10 data/interim/local_eval_g1
```

其他參數：`--split`、`--batch-size`、`--ply-samples`、`--seed`。

---

## 6. 切到 test split

以上評估預設都跑 val（對應 Public）。test 對應 Private，**留到最後才碰**：

```bash
python -m gowho.cli ngram --config configs/ngram.yaml --set eval.run_on=test
```

---

## 7. 同步到訓練機

打包好的資料（約 560 MB）從已跑完管線的機器推過去，程式碼走 git：

```bash
bash scripts/sync_to_trainer.sh user@gpu-box [遠端 repo 路徑]
```

---

## 8. 開發

```bash
pytest                      # 測試，不碰 data/
ruff check src tests        # lint
black src tests             # 格式化
ruff check --fix src tests
pre-commit install          # 一次性，含 nbstripout
```
