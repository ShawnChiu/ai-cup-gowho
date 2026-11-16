# 模型

模型把**一盤棋**轉成一個 256 維的棋風向量：同一個人的棋要靠近，不同人的棋要分開。
考試時用這個向量比對候選人，不需要重新訓練。

## 架構

```text
一盤棋
  │ 只從玩家自己下的手抽 32 手（16 手在前 60 手內、16 手在之後）
  ▼
32 個盤面 × 19 channel × 19 × 19
  │ ① CNN，每個盤面各自處理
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
| ① CNN | [encoder.py](../src/gowho/models/encoder.py) | 1 層 stem + 8 個 pre-activation residual block（共 17 層 3×3 卷積），128 ch | 240 萬 |
| ① CNN 輸出層 | 同上 | 不做 pooling，19 × 19 × 128 攤平後線性壓到 256 維 | **1,180 萬** |
| ② Transformer | [sequence.py](../src/gowho/models/sequence.py) | 4 層、8 head、FFN 1024、dropout 0.1，無 causal mask | 320 萬 |
| ③ 聚合 | 同上 | mean pooling（可改 attention pooling） | — |
| ④ ArcFace | [heads.py](../src/gowho/models/heads.py) | scale 32、margin 0.2；類別數 = 訓練玩家數 | 160～180 萬 |
| ⑤ 段位頭 | 同上 | 單層線性，10 類 | < 1 萬 |
| **合計** | | | **約 1,900 萬** |

輸入的 19 channel 見 [data.md](data.md)。最關鍵的是第 18 層「這一手實際下在哪」：模型學的是「在這個局面，這個人選了這一手」。

**為什麼這樣設計**

- **CNN 看盤面**：棋形是局部的空間圖案，AlphaGo、KataGo 都用 CNN。每層卷積視野往外 1 格，17 層後是 35 × 35，中央的點第 9 層就看到全盤。
- **不做 pooling**：位置本身是身分線索（例如總是下右上角），所以整張特徵圖攤平再壓縮。代價是輸出層佔了 62% 的參數。
  已加入替代做法 `model.board_projection=landing_point`（落子點特徵 + 全盤池化，合計約 575 萬參數）和 `bottleneck`（約 700 萬），
  還沒完整訓練比較，見 [experiments.md](experiments.md)「CNN 和 Transformer 結合的問題」。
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

```text
1. 載入 checkpoint（不再訓練）
2. 每位候選人的 100 盤 → 各自算向量 → 平均成代表向量
3. 每道題的 5～20 盤 → 各自算向量 → 平均
4. 和 400 個代表向量算 cosine → 排前 5 名
5. （可選）和 n-gram 分數融合，權重 0.10
```

推論時可開的選項：多次抽樣平均（`eval.ply_samples`）、D4 TTA（`eval.d4_tta`，限 `random_d4` 訓練的模型）、
段位過濾（`eval.rank_filter`）、n-gram 融合（`ensemble.*`）。指令見 [commands.md](commands.md)。

## 目前成績

`runs/cnn_10ep` 的 epoch 7：g100 big Top-1 94.20%，融合 n-gram 後 96.40%。詳見 [results.md](results.md)。

還沒驗證的設計與改進想法見 [experiments.md](experiments.md)。

## 序列模型

第二個模型（[src/gowho/moveseq](../src/gowho/moveseq/)）不看抽樣的盤面，而是把整盤棋當成一串落子來讀，和上面的 CNN 互補（數字見 [results.md](results.md#序列模型2026-11-15)）。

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

真實盤面特徵由 [features.py](../src/gowho/moveseq/features.py) 用 numba 把每盤棋重播一次算出，每手壓成 1～2 個 int64；一百萬盤約 2～4 分鐘，算完存檔重複使用。

