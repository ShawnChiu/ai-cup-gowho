# 待驗證的問題

目前想到、但還沒有答案的問題。每項都標出要不要重新訓練，以及程式是否已經支援。
一次只改一個變因。

狀態：✅ 已驗證　🔧 程式已支援、待跑　📝 只有想法、要寫程式


---

## 0. 優先順序

2026-11-14 更新。原測試集 Public 已經 1.0，以下都是針對新增測試集（600 人 × 10 盤、題目 1／2／3／5 盤、黑白混合）。
資料面的依據見 [analysis.md](analysis.md)。先做不用重訓的，再做要重訓的。

| 優先 | 項目 | 重訓 | 理由 | 狀態 |
|---|---|---|---|---|
| 1 | 用新切分的 v2 big 重調比對參數，依題目盤數分開調 | 否 | 現在的參數是在偏樂觀的舊模擬上調的；1 盤題和 5 盤題難度差三倍 | 🔧 `score_lab.py` |
| 2 | 訓練與模擬評分集排除 HD ≥ 2 的棋 | 是 | 這類棋的著手被讀反，佔訓練集 3.7%；官方測試題沒有這類棋 | 🔧 `eval.max_handicap`（預設開）、`train.max_handicap` |
| 3 | 推論時看完整盤棋（不重複的數段各 32 手） | 否 | 玩家一盤約下 110 手，模型一次只看 32 手；對 1 盤題最有幫助 | 🔧 `encode_sgfs(stratified=True)`、`cache_embeddings.py --stratified` |
| 4 | 多個 checkpoint 的分數平均 | 否 | 第 13 epoch 後分數持平但錯的題目不同 | 🔧 `score_lab.py --cache a.npz b.npz …` |
| 5 | 訓練時模擬考試：gallery 對 1～3 盤題目，prototype loss | 是 | 解決訓練和考試不一致 | 🔧 `train.episode`、`configs/episode.yaml` |
| 6 | 拉近同一玩家的黑棋與白棋向量；模擬考試 loss 改用同色 prototype | 是 | 白棋題失分最多；候選人只有 10 盤，分色後每邊更少 | 🔧 `train.episode.align_weight`、`colour_shrinkage` |
| 7 | 在新增測試集上重測 HD 加分 | 否 | 每位玩家的讓先比例差異很大 | 🔧 `score_lab.py --sweep hd_weight=…` |
| 8 | KataGo 每手特徵（policy 機率、排名、目數損失） | 是 | 規則允許；運算量大，先測速度再決定 | 🔧 測速 `katago_speed.py` |
| 9 | 預訓練「預測下一手」 | 是（多一次） | 方向正確，但成本最高 | 📝 |
| 10 | 題目的幾盤先各自轉成 softmax 機率再平均、每題分數標準化、候選庫向量訓練線性分類器 | 否 | 讓有把握的那盤主導；1 盤和 5 盤題的分數尺度一致 | 🔧 `score_lab.py --pool softmax_mean`、`--znorm`、`--method probe` |
| 11 | 白棋多抽中盤 | 是 | 白棋的開局是回應對手，較不像本人習慣 | 🔧 `configs/white_midgame.yaml` |
| 12 | CSLS、k-reciprocal 重排 | 否 | 處理「跟誰都像」的候選人 | 🔧 `score_lab.py --csls-k`、`--krecip-k` |
| 13 | WCCN／LDA 後端 | 否（要算背景向量） | 壓低同一玩家內部的變化方向 | 🔧 `background_embeddings.py`、`--backend` |
| 14 | 權重平均（SWA） | 否 | 一個模型的成本拿到接近集成的效果 | 🔧 `average_checkpoints.py` |

實驗台找到的規則用 `predict_official.py --rule2` 原樣提交；`epoch_sweep.py --rule` 用同一套規則挑 epoch。

已經做完的：同色 prototype、gallery hubness 懲罰、每盤抽多次（舊模擬 0.655 → 0.704）；n-gram 只用自己的著手並標執色（疊在前者之上沒有幫助）；
`landing_point` 投影、提子數通道、讓先 plane（`handicap_ep20`）；依 √盤數抽樣微調（`handicap_sqrt.yaml`，結果待補）。

---

## 1. 前處理

| 問題 | 想法 | 重訓 | 狀態 |
|---|---|---|---|
| 黑白棋風可能不同，考試只考黑 | 對照：全部黑白／白棋只抽中後盤／只用黑棋。第一輪（`flatten`、白棋跳過前 60 手）全部黑白最好，g30 big 92.4／90.6／89.1；第二輪改 `landing_point` + `captures`、白棋只跳過前 30 手，指令見 [commands.md](commands.md#黑白棋取樣對照) | 是 | 🔧 |
| 隨機抽 32 手 | 16／48／64 | 是 | 🔧 低優先 |
| 🆕 圍棋有 8 種對稱，但「第一手下哪個角」可能是棋風 | 對照：不增強／8 種對稱隨機增強／**標準化方向**（第一手轉到同一個角） | 是 | 📝 |
| 📄 開局可能是最強訊號（論文：訓練拿掉開局，0.99 → 0.39） | 考試棋譜含佈局，opening_fraction 優先跑 | 是 | 🔧 |


資料增強放在最後再試。

---

## 2. 訓練方式

| 問題 | 想法 | 重訓 | 狀態 |
|---|---|---|---|
| 訓練一次一盤，考試是 5 盤平均 | 📄 GE2E 設 **M = 5**（每人 5 盤），和考試一致；進階：每人抽兩組 5 盤，「中心點 vs. 中心點」算 loss | 是 | 📝 |
| 模型可能沒學會看懂圍棋 | 先用 100 萬盤預訓練「預測下一手」（要拿掉第 18 層），再訓練認人。📄 論文的骨幹借自 Maia，也是預測人類下一手的模型；預訓練要用大量不同棋手（論文：只用 400 人訓練明顯變差） | 是，多一次 | 📝 |

---

## 3. CNN

| 問題 | 想法 | 重訓 | 狀態 |
|---|---|---|---|
| 「和誰都像」的候選人會擠掉正解 | CSLS：分數扣掉每位候選人平常和大家的相似度。n-gram 上 Top-1 92.25 → 93.75 | 否 | 🔧 n-gram 已接；CNN 在新增測試集改用 gallery hubness（鄰居取自候選庫，不受題數影響），CSLS 本身還沒接 |
| 模型不知道誰佔優勢，看不出玩家面對形勢的應對 | 加特徵：提子數差（便宜）→ 勢力圖（中）→ KataGo 勝率、目差（貴） | 是 | 🔧 提子數已用在 `handicap_ep20`；勢力圖有開關、沒結果 |
| 🆕 每手棋的「品質」與「主流程度」 | 用預訓練的下一手模型算：實際落子的 **policy 機率／排名**、和首選的吻合率；有 KataGo 再加**目數損失**。可分優勢／劣勢局面統計。規則允許外部模型，報告要揭露（官方 Q&A 第 1、5 題） | 是 | 📝 |
| 抽 32 手、一半在前 60 手沒調過 | `k_plies` 16／48／64、`opening_fraction` 0.25／0.75、`opening_moves` 30／40 | 是 | 🔧 |
| 19 channel 沒消融 | 參考 KataGo，之後再看；目前只有歷史手數可調（`history_planes=8`） | 是 | 🔧 低優先 |

歷史手數還沒測

### CNN 和 Transformer 結合的問題　🔧

**問題**：CNN 輸出層把 19 × 19 × 128 攤平後接一個 Linear 壓到 256 維，光這層就 1,180 萬參數（佔 CNN 部分八成以上），容易過擬合。

**改法**：`model.board_projection` 三選一，程式在 [encoder.py](../src/gowho/models/encoder.py)。

| 選項 | 做法 | 投影層參數 | 模型合計（不含 ArcFace） |
|---|---|---:|---:|
| `flatten`（預設，原本做法） | 整張特徵圖攤平 → Linear | 1,183 萬 | 1,739 萬 |
| `bottleneck` | 先 1×1 卷積壓到 16 通道，再攤平 → Linear；保留位置資訊 | 148 萬 | 704 萬 |
| `landing_point` | **落子點**那一格的 128 維特徵 + **全盤池化**，接 Linear，再加落子點的位置嵌入（pass 給零向量） | 約 19 萬 | 約 575 萬 |

`landing_point` 的全盤池化用 `model.global_pool` 選：`mean`（全盤平均）、`mean_max`（平均 + 最大，預設）、`attention`（4 張權重圖加權平均）、`coarse`（壓到 8 通道、5 × 5）。
落子點從輸入的第 18 層（實際落子）讀出，不用改資料流程。

**狀態**：`landing_point` 已用在 `color_v2`、`handicap_ep20`（最佳 epoch 從 7 延後到 18，但同時改了輸入通道，不能全歸功於它）；`bottleneck` 只跑過 smoke。`baseline_cnn.yaml` 的預設仍是 `flatten`。

**怎麼驗證**：用 [landing_point.yaml](../configs/landing_point.yaml)、[bottleneck.yaml](../configs/bottleneck.yaml) 各訓練一次（只改這一項），和 `flatten` baseline 比：

- train loss 和 val loss 的差距（過擬合有沒有變小）
- g30／g10／g5 big 的 Top-1
- 畫圖：`scripts/plot_runs.py`

贏了再改成 `baseline_cnn.yaml` 的預設值。指令見 [commands.md](commands.md)。

---

## 4. Transformer

| 問題 | 想法 | 重訓 | 狀態 |
|---|---|---|---|
| 32 手直接平均，每手份量一樣 | 三種都比：mean／attention pooling（`model.sequence_pooling=attention`）／CLS。📄 論文實測 **mean > CLS**，不要預設 CLS 較好 | 是 | 🔧 attention 已支援 |
| Transformer 要看局勢 | | 是 | 🔧 |


---

## 5. 聚合與打分

| 問題 | 想法 | 重訓 | 狀態 |
|---|---|---|---|
| 段位問題 | 軟性版 `apply_rank_prior` 較安全 | 否 | 🔧 硬過濾已接，軟性版未接 |
| 平均會稀釋最有代表性的幾盤 | `score_pairwise`：題目每盤和候選人每盤一一比，取最像的 top-k | 否 | 📝 函式寫好，未接線 |
| 🆕 hubness 的其他解法 | 向量**中心化**（減平均向量）+ L2 正規化；**AS-norm**（語者辨識的標準做法），和 CSLS 比較 | 否 | 🔧 CSLS、k-reciprocal、WCCN 已接 `score_lab.py`；AS-norm 未做 |
| 🆕 測試時增強（TTA） | 題目做 8 種對稱，各算向量再平均 | 否 | 📝 |
| 手工棋風統計能補 CNN | 脫先率、線位分布、貼身率、棋局長度：單盤變異只有 8～16% 來自玩家差異；應手位置分布放進 600 選 1 接近亂猜（[analysis.md](analysis.md) 第 6 節） | 否 | ✅ 訊號太弱，不做 |


---

## 6. Loss

| 問題 | 想法 | 重訓 | 狀態 |
|---|---|---|---|
| 用 GE2E | 📄 論文設定：自己的中心點**排除當前這盤**；w、b 可學習，梯度縮放 0.01 | 是 | 確認實作 |
| ArcFace margin、scale 沒調過 | margin 0.1／0.3、scale 16／64 | 是 | 🔧 |
| loss 權重要調 | 🆕 試 AAM-softmax（ArcFace）+ 原型 loss 組合；或先 ArcFace 預訓練、再 GE2E 微調。論文說 ArcFace 無法收斂，但語者辨識領域常是 AAM 較好，可能是調參問題 | 是 | 📝 |

---

## 7. 梯度下降

| 問題 | 想法 | 重訓 | 狀態 |
|---|---|---|---|
| 目前用 AdamW + warmup + cosine decay | 🆕 對照 **SGD + Momentum** 論文用 SGD 是沿襲 GE2E | 是 | 📝 |


---

## 9. 最終提交

設定都決定後，把 val、test 也拿來訓練（共 100 萬盤，多 55%）：

1. 用 train + val 訓練，在 test 上確認最佳 epoch、分數有沒有變高
2. 用全部資料、同樣的 epoch 數訓練最終模型
3. 🆕 最後幾個 checkpoint 做權重平均或 EMA，通常能穩定加分

程式目前沒有「全部進 train」的切分選項，要先加。
