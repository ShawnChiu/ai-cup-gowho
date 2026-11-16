# 評估結果

只記錄 val。test 對應 Private，留到最後確認一次，平常不看，免得不知不覺拿它調參。

## 怎麼看

| 用途 | 看什麼 |
|---|---|
| 訓練中監控（有沒有發散） | 訓練 loss、holdout loss（`train.log`） |
| **挑 checkpoint、比較模型** | **評分集 loss**，v2 big（新切分）；舊切分的 run 看 g30／g10／g5 big |
| 最後確認、報告成績 | Top-1 與官方分數 |

**評分集 loss**：每道題對所有候選人的相似度做 softmax（乘上 ArcFace 的 scale 32），算正解的 cross-entropy，
再對所有題目平均。越低越好；完全亂猜是 ln(候選人數)，600 人時 ≈ 6.40、400 人時 ≈ 5.99。

- **為什麼不看準確率**：g100 的 Top-1 已經 99%，分不出好壞；loss 是連續值，兩個模型答對同樣的題目時，還看得出哪個比較有把握。
- **為什麼不看訓練 loss 或 holdout**：它們量的是看過的玩家。`cnn_10ep` 的 holdout 一路升到 epoch 9，沒看過的候選人卻在 epoch 7 之後下滑，看它們會挑到過擬合的模型。
- loss 一律用**純 CNN** 的 cosine 分數算，不含 n-gram 融合與段位過濾；那兩者的分數沒有固定尺度，不能做 softmax。

**什麼時候還是要看準確率**

- 最後確認與報告成績：比賽用 Top-5 指數衰減評分，不是 loss
- 比較 n-gram、融合、段位過濾：這些沒有 loss
- loss 與 Top-1 方向相反時：loss 降但 g10 big Top-1 掉超過 1 個百分點（約 2 倍標準誤），以 Top-1 為準

## 怎麼畫

```bash
# 1. 每個 epoch × 評分集算 loss 與準確率（3070 Ti 約 75 分鐘）
python scripts/epoch_sweep.py --run runs/<名稱> --out runs/<名稱>/sweep.csv   # 預設 v2 big

# 舊切分的 run 要指定舊評分集
python scripts/epoch_sweep.py --run runs/<名稱> \
    --eval-dirs data/interim/local_eval_g30_big data/interim/local_eval_g10_big data/interim/local_eval_g5_big \
    --out runs/<名稱>/sweep.csv

# 2. 畫圖：上排 loss、下排 Top-1，每欄一個評分集，圓圈是每個 run 的最佳 epoch
python scripts/plot_sweep.py runs/<名稱>/sweep.csv --out runs/<名稱>/sweep.png

# 比較多個 run：同一張圖、每個 run 一條線
python scripts/plot_sweep.py runs/a/sweep.csv runs/b/sweep.csv --labels baseline random_d4 --out runs/compare.png
```

`cnn-eval` 也會印出 loss（整體與各查詢盤數）。

## 目前結果

### 排行榜（2026-11-14）

| 考卷 | Public 分數 | 設定 |
|---|---:|---|
| 原測試集 | 1.0 | `handicap_ep20` 第 18 epoch + n-gram 0.2 + HD 先驗 0.05 + Hungarian |
| 新增測試集 | 約 0.60～0.64 | 同一個模型 + 同色 prototype（shrinkage 10）+ hubness 0.5 + 每盤抽 4 次 |
| 總分（兩者平均） | 0.80～0.82 | 新增測試集的分數由總分反推 |

新增測試集在舊切分的 600 人模擬上是 0.655 → 0.704，比實際高。舊模擬的候選人都是重度玩家；之後改看新切分的 v2 big。

### `handicap_ep20` 每個 epoch（舊切分）

- 訓練 loss 到第 20 epoch 還在降（13.7 → 6.7）；holdout 約在第 15 epoch 持平（約 8.65）。
- 沒看過的候選人（g30／g10／g5 big 的評分集 loss）從第 13 epoch 起持平，到第 20 epoch 都沒有回升：約 0.22／0.56／0.98。
- 結論：沒有傷害性的過擬合，但也練不上去了。第 18 epoch（`step_00482000.pt`）和第 13 epoch 幾乎一樣。
- 這些評分集只有黑棋、每題 5 盤，沒有量到新增測試集的形狀。

### `cnn_10ep`（舊切分）

`cnn_10ep` 是在加入 loss 之前評估的，只有準確率。下圖只畫文件記錄過的數字；每個 epoch 的曲線要從訓練機的 `runs/cnn_10ep/` 原始 CSV 重畫，或用上面的指令重跑一次 sweep。

![評估結果](figures/results_overview.png)

1. **最佳 checkpoint 是 epoch 7**（`step_00167000.pt`），不是 `final.pt`：g100 big 94.20%、g30 big 92.80%。
2. **CNN 每個評分集都贏 n-gram，gallery 越少差越多**：g100 big 94.20 vs 83.65，gallery 5 時 84.00 vs 42.25。
3. **融合 n-gram 只在 gallery 夠大時有用**：權重 0.10 時 g100 big 升到 96.40%（+2.2，約 3.5 倍標準誤），g30 以下幾乎沒差。
4. **n-gram 只用黑方的手比雙方都用準**（93.8 vs 92.25），預設還沒改。

詳細數字表在 git 歷史（`git show 141ae23:docs/results.md`），原始 CSV 在訓練機的 `runs/cnn_10ep/`。

## 序列模型（2026-11-15）

v2 big、val，後端都是同色原型（收縮 10）加 hubness 懲罰（0.5，k = 30），不含 Sinkhorn 指派。CNN 是 `handicap_split2`。

| 模型 | 訓練時間 | 分數 | Top-1 | 1／2／3／5 盤 |
|---|---|---:|---:|---|
| CNN，epoch 20 | 31 小時 | 0.6855 | 64.65% | 0.449／0.666／0.765／0.861 |
| CNN，epoch 13、16、20 平均 | 同一次訓練 | 0.6901 | 65.05% | 0.448／0.681／0.764／0.867 |
| 序列，不用真實盤面特徵，5 epoch | 72 分鐘 | 0.5526 | 50.40% | 0.319／0.519／0.631／0.742 |
| 序列，特徵 v1，5 epoch | 75 分鐘 | 0.6212 | 57.75% | 0.370／0.599／0.708／0.808 |
| 序列，特徵 v2（無近似盤面），5 epoch | 73 分鐘 | 0.6390 | 59.40% | 0.390／0.622／0.725／0.819 |
| **序列，特徵 v1，12 epoch** | **3 小時** | **0.6915** | 65.10% | 0.439／0.686／0.769／0.872 |
| CNN 三個平均 + 序列 12 epoch，各半 | — | **0.7263** | — | 0.487／0.721／0.805／0.893 |

1. **序列模型 3 小時就和 CNN 31 小時同級**（0.6915 對 0.6855，差距在雜訊內），一個 epoch 15 分鐘對 92 分鐘。
2. **真實盤面特徵是關鍵**：5 epoch 從 0.553 升到 0.621；不加的版本和 CNN 混合幾乎沒幫助。
3. **和 CNN 互補**：兩者 Top-1 只有 66% 選同一人（同一次訓練的兩個 CNN checkpoint 是 84%），各自獨對的題目約 8%。混合後 +0.036，同一次訓練的 CNN checkpoint 互相混合只有 +0.003。
4. 加上 Sinkhorn 指派（溫度 0.05、一人一題）：CNN 三個平均 0.7172 → 混合後 0.7484。
5. 官方 Public：七個 CNN 加 Sinkhorn 是 0.8358，再加這個序列模型（權重各半）是 **0.8460**。

混合是把兩邊的分數矩陣各自做 z-score 再相加；目前在 `runs/seq_proto/make_sub4.py`，還沒搬進 repo。

## 評分集

### 新切分（`splits_v2.csv`）

候選人 600 位（50 位重度 + 550 位一般玩家），都不在訓練集。

| 評分集 | 候選人 | gallery | 題數 | 用途 |
|---|---:|---|---|---|
| **v2 big** | 600 | 10 盤，黑白混合 | 2,000，1／2／3／5 盤各 500 | **主要比較** |
| v2 | 600 | 同上（同一份 gallery） | 400，各 100 | 對照真實題數 |
| old | 50 位重度 | 100 盤，只有黑 | 400，5／10／15／20 盤各 100 | 原測試集的退步警報；50 選 1，比真實簡單 |

### 舊切分（`splits_full.csv`）

`cnn_10ep`～`handicap_ep20` 用這組。候選人固定 400 位、全部執黑、不在該切分的訓練集。所有評分集共用同一份 gallery，小 gallery 取 g100 每人的前 N 盤。

| 評分集 | gallery | 題數 | 用途 |
|---|---:|---:|---|
| **g30 big、g10 big、g5 big** | 30、10、5 | 2,000，全部 5 盤 | **主要比較**，標準誤約 ±0.6～0.8 |
| g100 big | 100 | 2,000，全部 5 盤 | 舊的主要比較；Top-1 已達 99%，只用來對照舊數字 |
| g100 | 100 | 400 | 預期排行榜分數，已飽和 |
| g30、g10、g7、g5、g1 | 30～1 | 400 | 看 gallery 變少時的趨勢 |

產生指令見 [commands.md](commands.md)。

**可信度**：gallery 與題目沒有重複棋譜；打亂答案後 Top-5 掉回 1.29%（隨機 1.25%）；
模擬時間漂移沒有退化；候選人是高產玩家或同棋力都不影響分數。
