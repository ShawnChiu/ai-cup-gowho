# 路線圖

今天 2026-09-18，截止 **2026-11-03**，剩約 6.5 週。

---

## 策略修正（2026-09-18）

原本的計畫是「CNN 擷取盤面特徵 → Transformer 整合 → ArcFace → 排序比對」，
把 n-gram 當成兩天就能做完的地板線。**這個地板線的實測結果推翻了原計畫的優先順序。**

### 實測數字

n-gram 在本地評分集（400 候選 × 100 盤 gallery）拿到 val Top-1 92.25%、Top-5 97.50%，
test 91.50%／97.00%；耗時 7 秒，純 CPU，無 GPU，無訓練。作弊可能已逐項排除。
設定消融、作弊檢查與原因分析見 [results.md](results.md)。

### 因此

1. ~~**主線任務不再是「讓模型學會辨識玩家」，而是「吃掉剩下的 2.5%」。**
   花一個晚上訓練 8-block CNN，只為了追平一個 7 秒的 TF-IDF，是不划算的。~~
   **2026-09-19 推翻**：這個判斷來自 gallery 100 的飽和分數。降到 gallery 30 後
   CNN 領先 n-gram 18 個百分點（5 盤查詢時 26 個），CNN 是划算的。見下方
   「開發用指標改用 gallery 30」。
2. **錯誤集中在 5 盤查詢的題目**（Top-5 89–94%，Top-1 76–85%）。
   15 盤與 20 盤查詢已經是 100%。任何新模型都應該拿 5 盤查詢的分數來評判。
3. **先確認官方評分指標**。若是 Top-5 accuracy，我們已接近天花板，剩下的是最後 2.5%；
   若是 MAP@5 或看排序，Top-1 的 92% 還有明顯空間，優先順序要再調。

### 訊號到底在哪（2026-09-19 消融）

n-gram 的分數隨「只用前 N 手」與「gallery 盤數」都平滑上升，是真訊號而非洩漏；
**做工的是 gallery 盤數**，而且只用黑方（要辨識的人）的手比用雙方還準。
數字見 [results.md](results.md) 的「訊號來源消融」。

### 本地與官方可能的落差

原本列了三項疑慮（高產玩家、同段位、時間漂移），前兩項已用實驗**否證**，第三項未退化，
實測見 [results.md](results.md) 的「本地與官方可能的落差」。

**注意：不能靠重切 splits 來擴大一般玩家候選池。** 現有 checkpoint 是用現有 train split
練的，把玩家移出 train 等於讓模型看過候選人，反而製造洩漏。真要做得先重訓。

**拿到官方檔案後第一件事**：用同一套程式跑一次，把分數和本地對照。落差多大直接決定後續投入。

### 開發用指標改用 gallery 30

`data/interim/local_eval` 的 Top-5 已經飽和（CNN 100%、n-gram 97.5%），無法再分辨模型好壞。
改用 gallery 30 的版本當**開發指標**，gallery 100 那組留著當「預期排行榜分數」：

```
python -m gowho.cli make-eval --config configs/local_eval.yaml \
    --set eval.out_dir=data/interim/local_eval_g30 --set eval.gallery_size=30
```

候選人仍是 `splits.csv` 裡同一批 400 位，只有 gallery 從 100 盤減到 30 盤。

### 完整對照表

CNN 各 epoch、各 gallery 大小與 n-gram 的對照已移到 [results.md](results.md)。2026-09-19 用
`CNN_test1` epoch 1／5 做的舊對照表已由 `runs/cnn_10ep` 的完整 sweep 取代；它的結論是
「唯一沒飽和的格子是 gallery 30 + 5 盤查詢，後續訓練一律拿這一格評判」，現在對應的是
2,000 題的 g30 big 評分集。

---

## 週次計畫

### W1（進行中）— 地基
- [x] 資料管線：SGF 解析、numba 棋盤引擎、memmap 打包（1M 局 / 440 MB / 約 1 分鐘）
- [x] 8:1:1 分層玩家切分 + 官方格式的 mock 評分集
- [x] n-gram baseline：val Top-5 97.50%
- [ ] **確認官方評分指標與提交格式**（`gowho/submission.py` 的 `COLUMN_TEMPLATE`）
- [ ] **確認 AIdea 規則是否允許外部預訓練模型**（決定 KataGo 路線存廢）

### W2 — 榨乾非神經網路的路線（優先於 CNN）
便宜、可解釋、而且直接針對 5 盤查詢的弱點：

- **擴充特徵家族**：目前只用布局。加入全局的局部棋形 n-gram
  （3×3 鄰域樣式 + 所選著手），把中盤風格也納入
- **比對階段**（`gowho/matching.py`，已實作待接線）：
  - pairwise top-k 聚合取代 prototype 平均
  - **CSLS** 消 hub
  - **rank 先驗**：訓練集有 rank 標籤，先預測 query 與候選的等級再軟性加權，
    等效候選集從 400 縮到約 40
- **驗證 Sinkhorn 假設**：400 題 vs 400 候選人若是一對一，全局指派會勝過逐題 argmax。
  這是對資料的猜測，拿 Public leaderboard 提交兩版比分數即可確認

預期這一週的增益大於 W3 整週的 CNN。

### W3 — CNN + Transformer encoder
只有在 W2 榨乾後才動手，且**目標明確**：吃掉 n-gram 吃不掉的中盤風格。

```
Encoder:   8 blocks × 128ch pre-act residual → 每盤面 256-d
每盤取樣:  K=32 手（一半前 60 手、一半中盤）
序列整合:  Transformer 4 層 d=256 → 單盤 256-d
Head:      ArcFace over 訓練集玩家 + 10 類 rank 輔助頭
Batch:     24 盤 × 32 手 = 768 盤面，AMP bf16 + channels_last
VRAM:      約 5–6 GB（8 GB 顯卡放得下）
```

訓練機實測產能基準：約 **18M 盤面/小時**。
正式訓練 100–200M 盤面 = 一個晚上；消融實驗（20 萬盤子集、K=16、3 passes）約 35 分鐘。

**評判標準**：CNN 只有在 **5 盤查詢**的 Top-5 上勝過 n-gram 才算有價值。
整體 Top-5 持平沒有意義 —— 那只是兩個模型都在 15/20 盤查詢上滿分。

**訓練迴圈的長跑配備**（第一版從簡，過夜跑之前補上）：
- LR 先線性 warmup 500 步（ArcFace scale=32 在全速 LR 下初期容易發散），
  之後 cosine 衰減到 `min_lr_factor` 倍，步數上限由 `epochs x len(loader)` 與 `max_steps` 取小
- 用 `resume` 把多個 epoch 拼成一次長跑時要設 `schedule_epochs`（整個計畫的 epoch 數）。
  排程吃的是全域 step，沒設的話計畫長度只算到這個 run 結束，
  每個 run 都會一路衰減到 `min_lr_factor` 再讓下一個 run 把 LR 接回半途，變成 warm restarts
- 拼長跑要用整個 epoch，不要用 `max_steps` 切：在 epoch 中間停下時 checkpoint 記的已經是
  下一個 epoch，被中斷那一輪剩下的 batch 不會補跑。訓練集 573,404 盤、batch 24，
  約 23,850 步/epoch = 18.3M 盤面，對上 18M 盤面/小時 ≈ **1 小時一個 epoch**，
  這個顆粒度不需要精確的 mid-epoch 續訓（那得連 sampler 位置一起存）
- 總長度還沒決定時改用 `lr_schedule: none`（warmup 後維持 base LR），
  決定收尾時再跑一次短的低 `learning_rate` run 做 anneal。不 anneal 就收，最終品質會差
- 梯度裁剪 `grad_clip: 1.0`。AMP 用 bf16，指數範圍等同 fp32，不需要 GradScaler
- 每 500 步在 1024 盤**訓練玩家的保留棋譜**上算 loss 與 top-1。
  這量的是有沒有背棋譜，不是能不能泛化到沒看過的玩家 —— 後者只有 `cnn-eval` 能回答

參考數字：ArcFace 隨機初始化的 loss ≈ ln(6404) + 32·|cos(π/2+0.2)| + 0.1·ln(10) ≈ **15.4**。
loss 停在 16 附近代表還沒開始學，衝到 20 以上代表發散。

### W4 — Ensemble
n-gram 與 CNN embedding 正交性高，score-level 加權融合。
用 val 調權重，**test split 留到最後一次**。

### W5 — KataGo 偏離度特徵（條件性）
> 先確認規則是否允許外部預訓練模型。若禁止，整條線作廢。

- 帶搜尋（visits ≥ 100）跑 2.2 億盤面不可能，**只做 policy-only 單次前向**：
  `p(實際著手)`、該手在 policy 排序中的名次、top-1 一致率、policy 熵
- 只需跑候選庫 40,000 盤 + 測試題約 4,000 盤 ≈ 5 萬盤（全量的 1/20），
  當成非學習的統計特徵做分布比對
- 若要用預訓練權重初始化主幹：受 8 GB VRAM 限制**只能選 b10c128**
  （b15c192 要 7.7 hr/pass，不划算；b18c384 不可能），
  且必須精確復刻 KataGo 的 22 spatial + 19 global 輸入特徵 —— 這是一到兩週的工程量

### W6 — 最終訓練、提交、緩衝

---

## 待決策

### 802 位「補額」held-out 玩家要不要還給訓練集？

8:1:1 的玩家切分換算成棋譜是 57:21:21。其中：

- 800 位**候選**玩家佔 35.6% 棋譜 —— 必須held out，無法避免
- 802 位**補額**玩家佔 7.0% 棋譜 —— 對候選池毫無貢獻

把補額玩家還給訓練集會得到 7,207 / 400 / 400 位玩家，棋譜比例約 64:18:18，訓練資料多 12%。
代價是失去一個可以調比對階段參數而不碰候選池的 held-out 族群。

考量到 n-gram 已經拿到 97.5%，訓練資料量恐怕不是瓶頸，**保留現狀（嚴格 8:1:1）也無妨**。
等 CNN 真的開始訓練、確認資料量是限制因素時再改。

---

## 消融實驗清單

接上 CNN 後要跑的對照，按預期價值排序：

1. **朝向處理**：不增強 / 全 D4 增強 / 正規化 + `opening_features` side-feature
   —— 黑棋首手下哪個角是強身分訊號，隨機 D4 增強很可能是**負增益**
2. **取樣策略**：K=16/32/64；布局比重 0.25/0.5/0.75
3. **視角正規化**：全部 1M 盤（含執白）vs 只用執黑的 50 萬盤
4. **rank 輔助頭**的權重
5. **比對階段**：prototype vs pairwise top-k；CSLS 的 k；rank 先驗的 λ
6. **episodic fine-tune**（InfoNCE，直接對齊 5/10/15/20 盤的查詢協定）是否勝過純 ArcFace
