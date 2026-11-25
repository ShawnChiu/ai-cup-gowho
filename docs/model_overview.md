# 模型

模型把**一盤棋**轉成一個 256 維的棋風向量：同一個人的棋要靠近，不同人的棋要分開。
考試時用這個向量比對候選人，不需要重新訓練。

有兩種模型：盤面 CNN（設定 [handicap.yaml](../configs/handicap.yaml)，目前用的是新切分的 `handicap_split2`）和[序列模型](#序列模型)。最佳組合怎麼融合見 [results.md](results.md)。

## 架構

```text
一盤棋
  │ 只從玩家自己下的手抽 32 手（16 手在前 60 手內、16 手在之後）
  ▼
32 個盤面 × 22 channel × 19 × 19
  │ ① CNN，每個盤面各自處理
  │    取「落子點那一格」的特徵 + 全盤平均 + 全盤最大值，壓成 256 維
  ▼
32 × 256 維
  │ ② Transformer，32 個盤面互相參考
  ▼
32 × 256 維
  │ ③ 平均
  ▼
1 × 256 維 = 這盤棋的棋風向量
  ├─→ ④ ArcFace 頭：猜是哪位訓練玩家（只在訓練時用）
  └─→ ⑤ 段位頭：猜棋力（輔助）
```

| 元件 | 程式 | 設定 | 參數 |
|---|---|---|---:|
| ① CNN | [encoder.py](../src/gowho/models/encoder.py) | 1 層 stem + 8 個 pre-activation residual block（共 17 層 3×3 卷積），128 ch | 239 萬 |
| ① 投影層 | 同上 | `landing_point`：落子點 128 + 全盤平均 128 + 全盤最大 128 → 256，再加 362 個落子點的位置嵌入 | 19 萬 |
| ② Transformer | [sequence.py](../src/gowho/models/sequence.py) | 4 層、8 head、FFN 1024、dropout 0.1，無 causal mask | 317 萬 |
| ③ 聚合 | 同上 | mean pooling（可改 attention pooling） | — |
| **考試時用到的合計** | | | **約 575 萬** |
| ④ ArcFace | [heads.py](../src/gowho/models/heads.py) | scale 32、margin 0.2；類別數 = 訓練玩家數（舊切分 7,207、新切分 6,807） | 174～184 萬 |
| ⑤ 段位頭 | 同上 | 單層線性，10 類 | < 1 萬 |

輸入是 22 channel：[data.md](data.md) 的 19 層，加上雙方提子數 2 層（`features.situation: captures`）和是否讓先 1 層（`features.handicap_plane`）。
最關鍵的是第 18 層「這一手實際下在哪」：模型學的是「在這個局面，這個人選了這一手」。

**為什麼這樣設計**

- **CNN 看盤面**：棋形是局部的空間圖案，AlphaGo、KataGo 都用 CNN。每層卷積視野往外 1 格，17 層後是 35 × 35，中央的點第 9 層就看到全盤。
- **落子點投影**：位置本身是身分線索（例如總是下右上角），所以保留落子點那一格的特徵和它的位置嵌入，其餘用全盤池化摘要。
  另有 `flatten`（整張攤平）和 `bottleneck`（1x1 卷積壓到 16 通道再攤平）可選（`model.board_projection`）。
- **Transformer 串起 32 個盤面**：找出跨局面的一致性。不用 causal mask，因為是分析整盤風格，不是預測下一手。
- **ArcFace**：比的是向量夾角。訓練時替正解的夾角多加 0.2 弧度，逼同一個人的向量聚得更緊。考試時這個頭直接丟掉，所以候選人換成沒看過的人也能用。

## 訓練

```text
總 loss = ArcFace 身份 loss + 0.1 × 段位 loss
```

| 項目 | 設定 |
|---|---|
| batch | 24 盤 × 32 手 = 768 個盤面 |
| 優化器 | AdamW，學習率 3e-4，weight decay 1e-4 |
| 學習率 | 前 500 步線性 warmup（ArcFace 在全速下容易發散），之後 cosine 降到 0.05 倍 |
| 其他 | 梯度裁剪 1.0、bf16 混合精度、channels_last |
| 方向增強 | 不做（`orientation: none`） |
| 速度 | 3070 Ti 約 4,600 盤面／秒，舊切分一個 epoch 約 66 分鐘、VRAM 4.5 GB |

## 推論

每盤棋都各自算一個向量，候選人的棋和題目的棋流程相同。之後的比對是公式，不用模型（[matching.py](../src/gowho/matching.py)），兩份考卷用的公式不同。

**原測試集**（400 人 × 100 盤，題目 5～20 盤，只有黑棋）

```text
1. 兩個序列模型各自打分：B63c（未微調），以及 B80 在該池候選人上微調 300 步的版本
   （每位候選人一個代表向量，題目每盤和它比，再對題目的幾盤取平均）
2. 兩個分數矩陣平均，整個矩陣標準化
3. Hungarian 指派第一名：每位候選人只當一題的第一名
4. 第 2～5 名照 Sinkhorn 平衡後的分數排
```

這條路徑從 2026-11-21 起就沒有再改，新題後來加的重排器、段位與社群項、大合體都沒有用在原測試集：本地的舊題評分集（`configs/eval_old.yaml`，50 選 1）已經是 100%，量不出改動的好壞；用全部 8,007 位玩家訓練的模型又看過那批評分玩家。一題對一人是假設：Public 那一半由提交結果證實，Private 那一半沒有證據。出檔程式與指令見 [final_submission.md](final_submission.md#舊題pub_priv_)。更早的版本是 CNN 原型加 n-gram（權重 0.2）與 HD 讓先率先驗（0.05），再 Hungarian 指派（`scripts/predict_official.py`）。

**新增測試集**（600 人 × 10 盤，題目 1／2／3／5 盤，黑白混合）

```text
1. 每個模型各自把每盤棋轉成向量（CNN 每盤抽 4 次再平均）
2. 候選人黑白各算一個代表向量，往他全部 10 盤的平均拉（收縮 10）：
     黑棋代表 = (黑棋向量總和 + 10 × 全部平均) ÷ (黑棋盤數 + 10)
3. 題目每一盤和「同色」的代表向量算 cosine，再對題目的幾盤取平均
4. 扣掉 0.5 × 該候選人的 hubness（他和其他人棋譜的平均相似度）
5. CNN 與序列模型的分數矩陣標準化後加權相加（目前最佳只用三個序列模型），前 20 名再用重排器調整
   （目前最佳：兩個重排器的平均，再加第三個重排器）
6. 加段位先驗：序列模型的身分頭（目前最佳用兩個模型的頭平均）認出每盤對手是哪位訓練玩家，
   由對手的段位和配對規律（互先段位相同、讓先黑棋低一段）推本人段位；候選人與題目的段位越吻合，
   分數加越多。再加對手社群項：題目與候選人的對手在訓練棋的對戰圖上越常是同一群人，分數加越多
   （最終提交檔另外加一個涵蓋全部訓練玩家的身分頭，用來讀對手的段位分布，見 [commands.md](commands.md#重現最終提交檔2026-11-24)）
7. 兩格 Sinkhorn 指派：每位候選人優先只接一題，第二題要扣分
8. 取前 5 名；可選擇再用這 5 人的逐盤 embedding 訓一個 5 類 logistic regression，只在前 5 名內調整順序
```

融合在 [ensemble.py](../src/gowho/ensemble.py)，段位先驗在 [rankprior.py](../src/gowho/rankprior.py)，用 `ensemble-eval`／`ensemble-submit`（[commands.md](commands.md#ensemble-與提交檔純-cpu)）；目前的權重與參數見 [results.md](results.md)。原測試集的提交檔用 [predict_official.py](../scripts/predict_official.py)。

## 序列模型

第二個模型（[src/gowho/moveseq](../src/gowho/moveseq/)）不看抽樣的盤面，而是把整盤棋當成一串落子來讀，和上面的 CNN 互補。

```text
一盤棋（最多 320 手，雙方的手都看）
  │ 每一手一個 token = 下列 embedding 相加
  │   落點 × 是玩家還是對手下的、第幾手
  │   相對前一手、前兩手的位移
  │   玩家執黑或白 × 是否 HD[1]
  │   落子點周圍 7×7 的近似盤面（GPU 上累加，不處理提子）
  │   真實盤面特徵（重播含提子）：5×5 視窗、提子數、氣數、棋串大小、打吃數
  ▼
320 × 256 維
  │ Transformer：6 層、8 head、FFN 1024、pre-norm
  ▼
  │ 只對「玩家自己下的手」取平均 → LayerNorm
  ▼
1 × 256 維 = 這盤棋的棋風向量 ─→ ArcFace 頭（scale 32、margin 0.2）
```

| 項目 | 序列模型 | CNN |
|---|---|---|
| 參數 | 764 萬 | 見上表 |
| 一盤棋看到的 | 每一手，含順序 | 抽 32 個盤面 |
| 資料載入 | 整個訓練集放在 GPU（0.6 GB），不用 DataLoader | numba 在 worker 裡算盤面 |
| 一個 epoch | 15 分鐘 | 92 分鐘 |
| 訓練 | batch 128、AdamW 5e-4、weight decay 0.01、12 epoch | batch 24、AdamW 3e-4、20 epoch |

可以先做下一手預訓練（`train.objective=nextmove`）：同一個 Transformer 改用因果遮罩，每一手的輸出接 LayerNorm＋線性層預測下一手的落點（361 類 cross entropy，雙方的手都預測），不用身分標籤。之後用 `train.init_checkpoint` 加 `train.init_skip_head=true` 載入編碼器、身分頭重新初始化，再照一般的 ArcFace 訓練；用法見 [commands.md](commands.md#序列模型moveseq)。

真實盤面特徵由 [features.py](../src/gowho/moveseq/features.py) 用 numba 把每盤棋重播一次算出，每手壓成 1～2 個 int64；一百萬盤約 2～4 分鐘，算完存檔重複使用。

