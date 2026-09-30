# 實驗紀錄

## 任務說明

這是 re-identification（重新辨識）任務：給定 400 位候選玩家、每位玩家 100 盤棋作為候選庫，再給一份某位玩家的 5～20 盤查詢棋譜，不告知查詢者身分，要從 400 位玩家中辨識出正確玩家。評分使用 Top-5 指數衰減，Top-1 遠比 Top-2～5 值錢，因此所有優化都以 Top-1 為主要目標，Top-5 作為輔助指標。

本地 n-gram 實驗使用 `val` split、400 位候選玩家、每位 gallery 100 盤，符合官方 gallery 100 口徑。所有實驗參數都透過 `--set` 傳入，沒有修改 config 檔。

## 基線

純 CPU 的 TF-IDF opening n-gram baseline：

| 設定 | Top-1 | Top-5 |
|---|---:|---:|
| 預設 n-gram：`query_aggregation=mean`、CSLS 關閉 | 92.25% | 97.50% |

基線執行方式：

```text
python -m gowho.cli ngram --config configs/ngram.yaml
```

## n-gram 比對層

### 多盤 query 分數聚合

目前預設是先把多盤 query 合成一份 n-gram 文件再比對。新增 `score_mean`，逐盤分別算候選分數後再平均；另保留 `vote` 作為實驗模式，逐盤投票給最高分候選。

開關：

```text
--set ngram.query_aggregation=mean
--set ngram.query_aggregation=score_mean
--set ngram.query_aggregation=vote
```

預設值：`mean`。修改檔案：`src/gowho/baselines/ngram.py`、`src/gowho/cli.py`、`tests/test_matching.py`。不需要重訓，直接重新跑 n-gram 即可。

| 模式 | Top-1 | Top-5 | 結論 |
|---|---:|---:|---|
| `mean` | 92.25% | 97.50% | 基線 |
| `score_mean` | 92.25% | 98.00% | Top-1 持平，Top-5 +0.50 個百分點 |
| `vote` | 75.25% | 85.50% | 明顯變差，已淘汰 |

以 Top-1 優先，`score_mean` 沒有超過基線，因此目前不取代預設；`vote` 不採用。

### CSLS

CSLS 用 query／候選的局部相似度平均值修正 hub candidate，抑制某些候選對所有 query 都偏高的問題。

開關：

```text
--set ngram.csls=true
--set ngram.csls_k=10
```

預設值：`ngram.csls=false`、`ngram.csls_k=10`。修改檔案：`src/gowho/matching.py`、`src/gowho/cli.py`、`tests/test_matching.py`。不需要重訓。

| 設定 | Top-1 | Top-5 |
|---|---:|---:|
| CSLS 關閉 | 92.25% | 97.50% |
| CSLS 開啟 | 93.75% | 97.00% |

CSLS 讓 Top-1 提升 `92.25% → 93.75%`，雖然 Top-5 下降 0.50 個百分點，但符合本專案的 Top-1 優先目標，暫列為 n-gram 首選。

### 多次抽樣平均

CNN 推論時可對同一盤棋抽樣多組 ply，平均 embedding 後再 L2 normalize，降低隨機 ply 抽樣的方差。

開關：

```text
--set eval.ply_samples=3
```

預設值：`1`。功能位於 `src/gowho/models/inference.py`，由 `src/gowho/cli.py` 接線，測試位於 `tests/test_training.py`。不需要重新訓練，但需要 PyTorch／GPU 評估；本機 n-gram 無此功能，因此沒有 n-gram 數字。

## CNN／Transformer 專屬功能

### D4 test-time augmentation

每盤棋的每次 ply 抽樣固定後，對棋盤套用 8 個旋轉／鏡射對稱，平均 8 個 embedding，最後再 L2 normalize。只接受以 `features.orientation=random_d4` 訓練的 checkpoint：8 個視角是整個 D4 軌道，`canonical` 模型有 7 個沒看過，`none` 模型則會把開局角落習慣平均掉，其餘 orientation 會直接報錯。

開關：

```text
--set eval.d4_tta=true
```

預設值：`false`。修改檔案：`src/gowho/models/spec.py`、`src/gowho/models/inference.py`、`src/gowho/cli.py`、`tests/test_training.py`。不需要重新訓練，但需要 PyTorch／GPU 評估；本機 n-gram 不適用，待 GPU 驗證。

### 真實手數位置

目前 Transformer 的固定 position embedding 只表示抽出的第幾個 token。此功能另外把該 token 在原棋局的實際 ply（以 `ply / 400` 表示）投影後加入 token，讓模型區分開局、中盤與官子。

開關：

```text
--set features.real_move_positions=true
```

預設值：`false`。修改檔案：`src/gowho/models/spec.py`、`src/gowho/models/dataset.py`、`src/gowho/models/sequence.py`、`src/gowho/models/model.py`、`src/gowho/models/training.py`、`src/gowho/models/inference.py`、`tests/test_training.py`。需要重新訓練 CNN，且需要 GPU 驗證；本機 n-gram 不適用。

### Attention pooling

原本對 Transformer 的 token 做 mean pooling；新增可學習的 attention pooling，讓模型自行決定哪些棋局位置較重要。

開關：

```text
--set model.sequence_pooling=mean
--set model.sequence_pooling=attention
```

預設值：`mean`。修改檔案：`src/gowho/models/sequence.py`、`src/gowho/models/training.py`、`tests/test_models.py`。需要重新訓練 CNN，且需要 GPU 驗證；本機 n-gram 不適用。

### 段位先驗

使用 query 的 rank head 預測段位，再只保留相同或相鄰段位的候選玩家做 identity ranking。段位不會拼進 embedding，因此不改指紋表示。

開關：

```text
--set eval.rank_filter=true
--set eval.rank_tolerance=1
```

預設值：`eval.rank_filter=false`、`eval.rank_tolerance=1`。修改檔案：`src/gowho/matching.py`、`src/gowho/cli.py`、`tests/test_matching.py`。不需要重新訓練，但需要載入 CNN checkpoint 與 rank head，待 GPU 驗證；本機 n-gram 不適用。

## 資料切分與 feature 消融

### n-gram + CNN 分數融合

提供兩組已對齊的 candidate score matrix，先各自逐 query 做 z-score（可關閉），再依權重相加，輸出融合排名。n-gram CLI 可以先輸出 `.npy` 分數，GPU 環境再由 CNN eval 讀取並融合。

開關：

```text
--set ensemble.ngram_scores_path=runs/ngram_scores.npz
--set ensemble.ngram_weight=0.5
--set ensemble.cnn_weight=0.5
--set ensemble.normalize=true
```

預設值：未指定 `ensemble.ngram_scores_path` 時不融合；權重是 `0.5`／`0.5`，`normalize=true`。修改檔案：`src/gowho/matching.py`、`src/gowho/cli.py`、`tests/test_matching.py`。不需要重新訓練，但最終融合需要 GPU CNN score matrix。

驗證狀態：n-gram 單獨排名前後仍為 Top-1 92.25%、Top-5 97.50%，因本批沒有改 n-gram scoring；n-gram + CNN 融合已在 2026-09-30 用 `scripts/fusion_sweep.py` 驗證：權重 0.10 時 g100 big Top-1 94.20% → 96.40%，gallery 30 以下幾乎沒有增益，詳見 [results.md](results.md)。

### 補額玩家還給訓練集

val/test 原本為了湊足玩家比例，會加入非候選的補額玩家。開啟此模式後，val/test 只保留候選玩家，其餘非候選玩家回到 train；val/test 候選玩家仍完全不會進 train，避免 identity leakage。

開關：

```text
--set split.return_fill_to_train=true
```

預設值：`false`。修改檔案：`src/gowho/splits.py`、`src/gowho/cli.py`、`tests/test_splits.py`。不需要修改模型或重訓即可重建切分，但正式比較需要重新產生 splits／eval set，再重新跑評估。

驗證狀態：已用合成資料測試玩家完整分配、val/test 候選數與 train／候選隔離。n-gram scoring 本身未改，現有 n-gram 基線為 Top-1 92.25%、Top-5 97.50%；切分變更後尚未重建資料與重跑 n-gram。

### 可選 history channel

將每個盤面最近的歷史手 channel 從預設 4 個擴展為可配置數量，例如 8 個，讓模型看更長的局部歷史。channel 數不強行補到 2 的次方。

開關：

```text
--set features.history_planes=8
```

預設值：`4`。修改檔案：`src/gowho/features.py`、`src/gowho/models/spec.py`、`src/gowho/models/dataset.py`、`src/gowho/models/training.py`、`tests/test_features.py`。需要重新訓練 CNN；本機 n-gram 不適用，待 GPU 驗證。

目前 channel 計算為：9 個基礎盤面／liberty channel + history channels + 6 個額外 channel（legal、ko、ones、ply、is-black、played）。因此：

- 預設 `history_planes=4`：`9 + 4 + 6 = 19 channels`
- `history_planes=8`：`9 + 8 + 6 = 23 channels`

目前程式沒有 18-channel 預設；18 是過時的架構描述。這次改動沒有把預設改成 19，而是把既有 19-channel layout 做成可配置，預設仍為 19。

## 舊 checkpoint 與相容性

`FeatureSpec.from_dict()` 會為舊 checkpoint 缺少的 `real_move_positions` 與 `history_planes` 補回預設值。舊 `model_kwargs` 缺少 `in_channels` 時，`GoWhoModel` 仍使用既有 19-channel default，因此舊 checkpoint 的載入路徑已保留向後相容。

本機因未安裝 PyTorch，尚未做 checkpoint runtime load；GPU 隊友應先用原 checkpoint 跑一次關閉所有新功能的 baseline，確認載入與數字，再逐項開啟。

## 待隊友在 GPU 驗證的項目

所有比較都使用官方口徑：val split、400 位候選、每位 gallery 100 盤；使用同一個收斂後 checkpoint，採一次只開一項的消融方式，對照關閉／開啟時的 val Top-1，Top-5 作輔助。

- **多次抽樣平均**：固定 checkpoint，`eval.ply_samples=1` 對 `3`／`5`，比較 val Top-1；不需重訓。
- **D4 TTA**：固定一個 `features.orientation=random_d4` 的 checkpoint，`eval.d4_tta=false` 對 `true`，比較 val Top-1；不需重訓，但需 GPU。
- **真實手數位置**：各訓練一個 `features.real_move_positions=false` 與 `true` 的收斂 checkpoint，其他 seed／超參數固定，比較 val Top-1。
- **Attention pooling**：各訓練 `model.sequence_pooling=mean` 與 `attention` 的收斂 checkpoint，其他設定固定，比較 val Top-1。
- **段位先驗**：固定同一個 CNN checkpoint，`eval.rank_filter=false` 對 `true`，並可測 `eval.rank_tolerance=0`、`1`、`2`，比較 val Top-1。
- **n-gram + CNN 融合**：先產生同一 query／candidate ordering 的 n-gram score matrix，再由 CNN 產生相同 ordering 的 score matrix，固定 CNN／n-gram 分數，測 `ngram_weight`／`cnn_weight` 組合（例如 0.25／0.75、0.5／0.5、0.75／0.25），比較融合後 val Top-1。
- **補額玩家回收**：分別用 `split.return_fill_to_train=false`／`true` 重建 splits 與 gallery／query，訓練各自的收斂 checkpoint，再比較 val Top-1；確認候選玩家棋譜絕不進 train。
- **history channel**：各訓練 `features.history_planes=4` 與 `8` 的收斂 checkpoint，其他設定固定，比較 val Top-1；確認 8-history 模型的 `in_channels=23`。

目前本機健全性驗證：`54 passed, 3 skipped, 0 failed`。3 個 skip 都是因 CPU 開發環境未安裝 PyTorch，分別來自 `tests/test_device.py`、`tests/test_models.py`、`tests/test_training.py`。
