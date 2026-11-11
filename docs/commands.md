# 指令速查

在 repo 根目錄、`gowho` 環境下執行，Windows 與 Linux 相同。第一次安裝見 [README](../README.md#快速開始)。

```bash
python -m gowho.cli <指令> --config <yaml> [--set key=value ...]
```

- 跑實驗用 `--set` 臨時改設定，**不要改 config 檔**
- `--set run.name=<名稱>`：log 與 checkpoint 都寫到 `runs/<名稱>/`，避免互相覆蓋

## 資料（一次性）

```bash
tar -xf <archive>.tar.xz -C data/raw --exclude "._*"                     # 解壓
python -m gowho.cli build-dataset --config configs/data.yaml             # 打包 → data/processed/train/
python -m gowho.cli make-splits   --config configs/local_eval.yaml       # 切分 → data/interim/splits_full.csv
python -m gowho.cli make-eval     --config configs/local_eval.yaml       # 評分集 → data/interim/local_eval/
```

切分預設是 val、test 各只留 400 位候選人（7,207／400／400），應看到：

```
train  7207 players (90.0%),  643509 games (64.4%),   0 candidates
val     400 players ( 5.0%),  177300 games (17.7%), 400 candidates
test    400 players ( 5.0%),  179191 games (17.9%), 400 candidates
```

- 數字對不上代表兩台機器的切分不一致，先不要訓練
- 候選人和舊 8:1:1 切分相同，**評分集不用重建**
- 新切分的訓練要從頭開始，不能 `train.resume` 舊 checkpoint（類別數不同）
- 要重現舊切分的 run（例如 `cnn_10ep`），加上
  `--set split.path=data/interim/splits.csv --set split.return_fill_to_train=false`

## 評分集

| 評分集 | 指令 |
|---|---|
| g100（預設） | `make-eval --config configs/local_eval.yaml` |
| g10、g7、g5、g1 | `make-eval --config configs/local_eval_g10.yaml`（g7、g5、g1 同理） |
| g30 | `make-eval --config configs/local_eval.yaml --set eval.gallery_size=30 --set eval.out_dir=data/interim/local_eval_g30` |
| g100 big | `make-eval --config configs/local_eval.yaml --set "eval.query_sizes=[5]" --set eval.questions_per_size=2000 --set eval.out_dir=data/interim/local_eval_g100_big` |
| g30、g10、g5 big | 同上，再加 `--set eval.gallery_size=30`（10、5），輸出到 `local_eval_g30_big`（`g10_big`、`g5_big`） |

指令前面都要加 `python -m gowho.cli`。評估時用 `--set eval.out_dir=<目錄>` 指定評分集。

## n-gram（純 CPU，約 7 秒）

```bash
python -m gowho.cli ngram     --config configs/ngram.yaml
python -m gowho.cli rank-eval --config configs/ngram.yaml   # 同棋力玩家互相比
```

| 設定 | 預設 | 說明 |
|---|---|---|
| `ngram.n_opening` | `30` | 只取前幾手 |
| `ngram.csls` | `false` | CSLS 重新計分（`csls_k` 預設 10） |
| `ngram.query_aggregation` | `mean` | `mean`、`score_mean`、`vote` |
| `ensemble.ngram_scores_path` | — | 存分數給 CNN 融合用（`.npz`） |

## CNN 訓練

```bash
python -m gowho.cli train --config configs/smoke.yaml                                  # CPU 快速檢查
python -m gowho.cli train --config configs/baseline_cnn.yaml --set run.name=<名稱>     # 正式訓練
python -m gowho.cli train --config configs/baseline_cnn.yaml --set run.name=speed --set train.max_steps=200   # 量速度
```

續跑（權重、優化器、步數都會還原）：

```bash
python -m gowho.cli train --config configs/baseline_cnn.yaml --set run.name=<新名稱> \
    --set train.resume=runs/<舊名稱>/final.pt --set train.epochs=2 --set train.schedule_epochs=10
```

| 設定 | 預設 | 說明 |
|---|---|---|
| `train.epochs` | `1` | 這次跑幾個 epoch；長跑用它切，不要用 `max_steps` |
| `train.schedule_epochs` | — | 分段續跑時設成總 epoch 數，學習率才是一條連續曲線 |
| `train.lr_schedule` | `cosine` | `none`：warmup 後維持定值 |
| `train.batch_size` | `24` | 3070 Ti 8 GB 可用 |
| `model.board_projection` | `flatten` | CNN 特徵圖 → 每手向量：`bottleneck`（1x1 卷積壓到 16 通道再攤平）、`landing_point`（落子點特徵 + 全盤池化，加落子點位置編碼） |
| `model.global_pool` | `mean_max` | `landing_point` 用的全盤池化：`mean`、`attention`（4 張權重圖）、`coarse`（5x5） |
| `features.situation` | `none` | 加在現有通道後的局勢通道：`captures`（雙方提子數）、`captures_influence`（再加雙方勢力圖） |

這三個設定都存進 checkpoint，評估時照 checkpoint 走；舊 checkpoint 沒有這些欄位，就當預設值載入。
各實驗一個設定檔，只改一項，輸出到 `runs/<設定檔名>/`：

```bash
python -m gowho.cli train --config configs/landing_point.yaml        # 也有 bottleneck.yaml、situation_captures.yaml
```

## CNN 評估

```bash
python -m gowho.cli cnn-eval --config configs/baseline_cnn.yaml --set run.name=<名稱>          # 評估 final.pt
python -m gowho.cli cnn-eval --config configs/baseline_cnn.yaml --set train.checkpoint=<路徑>   # 指定 checkpoint
```

| 設定 | 預設 | 說明 |
|---|---|---|
| `eval.ply_samples` | `1` | 每盤抽幾次再平均，時間成正比 |
| `eval.d4_tta` | `false` | 8 向對稱平均，限 `random_d4` 訓練的模型 |
| `eval.rank_filter` | `false` | 依預測段位過濾候選人（`rank_tolerance` 預設 1） |

融合 n-gram（兩邊的 `eval.out_dir`、`eval.run_on` 必須一致，否則會報錯）：

```bash
python -m gowho.cli ngram    --config configs/ngram.yaml        --set ensemble.ngram_scores_path=runs/ngram.npz
python -m gowho.cli cnn-eval --config configs/baseline_cnn.yaml --set run.name=<名稱> \
    --set ensemble.ngram_scores_path=runs/ngram.npz --set ensemble.ngram_weight=0.1 --set ensemble.cnn_weight=0.9
```

## 掃描腳本

```bash
# 每個 epoch × 評分集 × 查詢盤數的 loss 與準確率 → CSV（多個評分集時，其餘必須是最大 gallery 的前綴）
python scripts/epoch_sweep.py --run runs/<名稱> --eval-dirs data/interim/local_eval_g30_big data/interim/local_eval_g10_big data/interim/local_eval_g5_big

# 把 sweep CSV 畫成 loss／Top-1 曲線，可放多個 run 比較（怎麼看見 results.md）
python scripts/plot_sweep.py runs/<名稱>/epoch_sweep_val.csv --out runs/<名稱>/sweep.png

# 多個 run 資料夾並排比較：train.log 的訓練／驗證 loss、sweep*.csv 的 *_big Top-1 錯誤率、attention.csv 的 lift
python scripts/plot_runs.py runs/<a> runs/<b> runs/<c> --out runs/compare.png

# 融合權重 × 評分集 × 查詢盤數 → CSV
python scripts/fusion_sweep.py --checkpoint runs/<名稱>/checkpoints/<檔名>.pt --weights 0 0.1 0.2 0.3
```

兩個腳本都有 `--split`、`--batch-size`、`--ply-samples`、`--seed`、`--out`。

## 黑白棋取樣對照

候選庫與題目只有黑棋，訓練資料黑白各半。三組只改「用哪些棋」，模型都用 [color_v2.yaml](../configs/color_v2.yaml)（`landing_point` + `captures`）：

```bash
python -m gowho.cli train --config configs/color_v2.yaml --set run.name=color2_both       --set train.epochs=10
python -m gowho.cli train --config configs/color_v2.yaml --set run.name=color2_white_late --set train.epochs=10     --set features.white_opening_fraction=0 --set features.white_opening_moves=30
python -m gowho.cli train --config configs/color_v2.yaml --set run.name=color2_black      --set train.epochs=10 --set train.colors=black
```

| 設定 | 預設 | 說明 |
|---|---|---|
| `train.colors` | `both` | `black`：只用黑棋，約 31 萬盤，每個 epoch 步數只有一半（給 2 倍 epoch 步數才相近） |
| `train.sampling` | `game` | 每位玩家在一個 epoch 占的份量：`game` 正比盤數、`sqrt` 正比 √盤數、`player` 每人相同；每個 epoch 步數不變 |
| `train.schedule_restart` | `false` | `true`：resume 後學習率重新 warmup 再 cosine（微調用），不接原本的曲線 |
| `features.white_opening_fraction` | `null` | 白棋的開局取樣比例；`null` 跟黑棋相同，`0` 完全不抽開局 |
| `features.white_opening_moves` | `null` | 白棋開局到第幾手（棋盤手數）；`null` 跟 `opening_moves`（60）相同 |

兩個 `white_*` 都存進 checkpoint。評分集全是黑棋，三組評估時抽法相同，可以直接比。

訓練完各跑 sweep，再看 attention 落在哪些手數：

```bash
python -m gowho.cli attention-stats --config configs/color_v2.yaml --set run.name=color2_both   # → runs/<名稱>/attention.csv
```

`attention-stats` 從 val 玩家黑白各抽 1,000 盤（`attention.games_per_color`），把每層 attention 依實際手數分段（`attention.ply_bins`，預設 `[0, 30, 60, 100, 150, 200, 250]`）。
看 `lift`（attention 比例 ÷ token 比例），大於 1 代表比抽到的份量更受重視；三組之間比**黑棋**那幾列。

## 其他

```bash
python -m gowho.cli ngram --config configs/ngram.yaml --set eval.run_on=test   # test split，留到最後
bash scripts/sync_to_trainer.sh user@gpu-box [遠端路徑]                          # 資料同步到訓練機
pytest                                                                         # 測試，不碰 data/
ruff check --fix src tests && black src tests                                  # lint、格式化
```
