# 模型與任務總覽

## 任務：re-identification（重新辨識）

這不是預測下一手棋，而是從棋譜辨識玩家身分。系統先收到 400 位候選玩家的棋譜，每位玩家提供 100 盤，形成候選檔案庫；接著收到某一位玩家的 5～20 盤查詢棋譜，但不告知玩家身分。模型必須比較查詢棋譜與 400 位候選玩家，找出最可能的玩家。

評分看 Top-5，並使用指數衰減，排名越前分數越高。實際上 Top-1 的價值遠高於 Top-2～5，因此本專案的所有模型與比對層優化都以 Top-1 為第一目標，Top-5 作為輔助指標。實驗時應固定使用 400 位候選與每位 100 盤 gallery，才和官方口徑一致。

**可加強方向：**除了 Top-1 與 Top-5，也可以記錄 MRR、平均正解排名與依查詢盤數分組的 Top-1，幫助判斷模型是在把第一名推對，還是只把正解擠進 Top-5。

## 介紹

整體流程可以分成四個階段：

1. 先以玩家身分切分資料，避免同一玩家的棋譜同時出現在訓練與驗證／測試。
2. 從每盤棋抽取一組代表性的盤面與手數位置。
3. 用 CNN 把單一盤面轉成向量，再用 Transformer 理解同一盤棋跨越多個局面的風格一致性。
4. 將多盤 query 與候選玩家的 gallery 分數聚合，再進行 400 人排名。

此外，n-gram baseline 提供一條便宜、純 CPU 的比較路徑。它直接使用 opening 的落子序列作 TF-IDF 比對，可以快速驗證資料管線與候選排名策略；CNN 則試圖從局面與玩家選擇中學出更完整的棋風表示。

**可加強方向：**可以將 n-gram、CNN、rank head 與不同 query 聚合方式整理成一個統一的 scoring interface，讓所有模型都輸出同樣的 query × candidate score matrix，方便做可重現的消融與 ensemble。

## 資料切分

切分的基本單位是玩家，不是單盤棋。玩家先分成 train、val、test，避免同一玩家的不同棋譜跨越切分邊界。這是 re-identification 任務最重要的防洩漏規則：如果模型訓練時已經看過某玩家，驗證結果可能只是記住玩家，而不是學到可泛化的棋風。

val 與 test 會優先挑出符合 gallery 100 加 query 最多 20 盤需求的候選玩家，各自形成候選池。原本為了補足 8:1:1 玩家比例，val／test 還會放入一批不是候選人的補額玩家。現在提供：

```text
--set split.return_fill_to_train=true
```

開啟後，非候選的補額玩家會回到 train；val／test 候選玩家仍不會進 train。這項變更只改資料切分，不會把測試候選人的棋譜洩漏到訓練集。

**可加強方向：**可以比較原本的 8:1:1 切分與補額玩家回收後的切分，確認訓練資料增加是否改善未知候選人的 Top-1；同時要用玩家集合與棋譜集合各做一次 leakage check。

## 資料抽取

每盤棋不把全部手數都送進模型，而是抽取最多 32 個代表性的玩家回合。抽樣會同時照顧開局與中後期，並保留原棋局中的實際 ply 編號。這些盤面經過 CNN 後得到多個 embedding，再平均成一個棋局 embedding。

這個設計的目的不是重建完整棋局，而是辨識棋風。若固定只看幾個手數，模型可能死記局面；隨機抽取多個位置，較有機會學到一個人在不同局面下反覆出現的選擇習慣。

開局定式通常有大量共通模式，辨識力相對低，但仍能提供玩家偏好哪些開局體系的訊號。中後盤的局面較不標準化，同一種局面下不同玩家可能採取不同選擇，通常更接近個人風格。

目前相關設定包括：

```text
--set features.k_plies=32
--set features.opening_moves=60
--set features.opening_fraction=0.5
```

另可開啟真實手數位置：

```text
--set features.real_move_positions=true
```

真實手數位置會把原棋局的 ply 位置以 `ply / 400` 投影後加入 Transformer token，讓模型區分開局、中盤與官子。預設關閉，開啟後需要重新訓練。

**可加強方向：**可以調大 `k_plies`，或重新搜尋開局／中後期比例；也可以讓「更有辨識力的手」有更高抽樣機率。不過辨識力本身需要用訓練集統計或獨立驗證集定義，否則容易把 query 特徵調到過度貼合。

## CNN：盤面與玩家選擇的表示

CNN 的輸入是單一盤面在某個手數的特徵圖。預設是 19 個 channel，每個 channel 都是 19 × 19 的平面：

- 9 個盤面與氣的 channel：自己的棋子、對手棋子、空點，以及雙方各 3 種氣數。
- 4 個歷史手 channel：最近 4 個落子位置，最近的手放在前面。
- 6 個額外 channel：合法落子、劫點、全 1 平面、目前 ply、執黑／執白、玩家實際落子位置。

模型學習的不是抽象棋盤形狀而已，而是「這個局面 + 這位玩家在此局面的選擇」的向量。玩家在相似局面下反覆做出的取捨，才是 re-identification 想捕捉的指紋。

架構是 1 個 stem 卷積，加上 8 個 pre-activation residual block。每個 residual block 有 2 個卷積，因此總共有 1 + 8 × 2 = 17 個卷積層。整個 CNN 不做 spatial pooling，保留 19 × 19 的位置資訊；最後把 feature map flatten，再用 1 個 Linear 投影到 256 維。

可用更多歷史手作消融：

```text
--set features.history_planes=8
```

此時輸入從預設 19 channels 變成 23 channels。模型的 `in_channels` 會跟著設定同步調整，channel 數不刻意補成 2 的次方。

**可加強方向：**可以增加有意義的 feature channel，例如更長的歷史手、勢力／影響力平面、局部區域控制或棋群資訊；每一種 channel 都應和不加該 channel 的模型用相同訓練設定比較，避免把模型容量增加誤認成 feature 本身有效。

## Transformer：理解跨局面的風格一致性

CNN 先把每個抽出的盤面轉成一個 token。Transformer 再讀取同一盤棋的最多 32 個 token，理解玩家在不同階段、不同局面中的行為是否一致。

目前使用 4 層 Transformer encoder，每層有 8 個 attention heads，每個 head 的維度是 32，因此模型維度為 8 × 32 = 256。這裡沒有使用 causal mask，因為任務是分析整盤棋的風格，不是根據前面棋步預測下一手；雙向注意力可以同時參考同一盤棋的前後盤面。

每個 token 預設會加上「抽出的第幾個 token」的位置 embedding。若開啟 `features.real_move_positions`，還會額外加入該手在原棋局的實際 ply 位置，區分抽樣順序與真正的棋局階段。

預設使用 token mean pooling；另有 attention pooling：

```text
--set model.sequence_pooling=attention
```

預設值是 `mean`。attention pooling 會為每個 token 算一個可學習權重，再以加權平均形成棋局 embedding。

**可加強方向：**最直接的是比較 `mean` 與 `attention` pooling 的 val Top-1。也可以試可學習的 CLS token、不同 Transformer 層數與 dropout；不過增加容量時必須使用相同收斂條件，避免只比較到訓練步數差異。

## ArcFace 與輔助任務：Rank Head

身份辨識 head 使用 ArcFace。它先把棋局 embedding 與玩家 class weight 正規化，再對正確身份加入 additive angular margin，讓正確玩家與 query 的角度距離更緊。margin 只在訓練時套用；推論與評估時使用不含 target margin 的普通 cosine logits。

同一個 embedding 另外接一個 rank head，預測玩家段位。rank head 是輔助任務，不會把段位直接拼進 embedding。這個輔助訊號可以幫模型先掌握棋力層級，再把剩餘容量用在同段位玩家的細緻棋風差異。

推論時另有段位先驗候選限制：

```text
--set eval.rank_filter=true
--set eval.rank_tolerance=1
```

開啟後，先用 rank head 預測 query 段位，只保留相同或相鄰段位的候選，再做 identity ranking。預設關閉，因為 rank 預測錯誤時硬限制可能直接排除正解。

CSLS 則是比對層的 hub 抑制方法，不是 embedding 的一部分。它會根據 query 與候選的局部相似度調整 score。純 CPU n-gram 實驗中，CSLS 讓 Top-1 從 92.25% 提升到 93.75%，雖然 Top-5 從 97.50% 變成 97.00%。

**可加強方向：**段位資訊可能壓過更細緻的個人風格，可以把 rank loss weight 從目前的 0.1 調到 0.2 或 0.3，觀察 embedding 是否更有鑑別力；也可以把 rank head 從單層 Linear 改成較強的結構。另一方面，rank head 可能不容易只靠棋風準確判斷段位，應先檢查 rank accuracy，再決定是否提高它的權重。ArcFace 也可以搜尋 margin／scale，或嘗試 Sub-center ArcFace。

## Loss

訓練時的總 loss 是：

```text
總 loss = 身份 loss + 0.1 × 段位 loss
```

身份 loss 使用帶 ArcFace margin 的 identity logits；段位 loss 使用 rank head 的分類 logits。rank loss 是輔助任務，主要身份目標仍是辨識玩家。

**可加強方向：**可以用固定的收斂 checkpoint 比較 rank loss weight，例如 0、0.1、0.2、0.3；除了看總 loss，也要看 val Top-1，因為 rank loss 下降不代表玩家身份辨識一定變好。

## 梯度與參數更新

每個 batch 計算總 loss 後反向傳播，得到 CNN、Transformer、ArcFace head 與 rank head 的梯度。AdamW 依梯度更新參數，並以 weight decay 抑制過度擬合。訓練流程另支援 warmup、cosine learning-rate schedule、gradient clipping 與 CUDA 的 mixed precision。

**可加強方向：**可以搜尋 learning rate、weight decay、warmup steps、gradient clipping 與 batch size；比較時要固定總訓練步數或使用真正收斂的 checkpoint，不能只比較某個模型較早的中間狀態。

## Query 與多盤聚合

一個 query 不是一盤棋，而是同一玩家的 5～20 盤棋。每盤棋先得到棋局 embedding，再平均成 query embedding，最後和候選玩家的 gallery prototype 比較。

n-gram 端另外測試了逐盤分數聚合：`score_mean` 的 Top-1 和原本 mean 聚合一樣是 92.25%，Top-5 從 97.50% 小升到 98.00%；`vote` 明顯變差，Top-1 降到 75.25%，因此已淘汰。這證明「改變多盤聚合方式」對 n-gram 的 Top-1 沒有幫助，不能只因 Top-5 上升就採用。

CNN 端可用 `eval.ply_samples` 對同一盤多次抽樣，也可用 D4 TTA 對同一組抽樣 ply 跑 8 個對稱後平均。這兩種 averaging 要和 query 的多盤平均分清楚：前者降低單盤 embedding 的抽樣噪聲，後者整合同一玩家的多盤證據。

**可加強方向：**可以比較 mean、score-level mean、top-k score pooling、attention pooling 與對不同 query 盤數的權重；但所有比較都應優先看 Top-1，並分別報告 5、10、15、20 盤 query，避免平均數掩蓋某個 query size 的退化。

## Ensemble：n-gram + CNN 分數融合

n-gram 與 CNN 都可以輸出 query × candidate 的相似度矩陣。只要兩邊的 query 順序與 candidate 順序完全一致，就能先各自做 row-wise z-score，再依權重相加：

```text
--set ensemble.ngram_scores_path=runs/ngram_scores.npy
--set ensemble.ngram_weight=0.5
--set ensemble.cnn_weight=0.5
--set ensemble.normalize=true
```

n-gram CLI 可以先把分數存成 `.npy`，GPU 環境的 CNN eval 再讀取並輸出融合排名。未指定 `ensemble.ngram_scores_path` 時，CNN eval 維持原本只用 CNN score 的行為。

**可加強方向：**在固定收斂 checkpoint 上搜尋 n-gram／CNN 權重，例如 0.25／0.75、0.5／0.5、0.75／0.25；也可以比較 raw score、z-score、rank fusion 與 CSLS 後再融合。所有融合實驗都必須先檢查兩個 score matrix 的 query／candidate ordering 完全一致。

## Hyperparameter search

之後可以系統性搜尋的參數包括：

- Query：`k_plies`、開局抽樣比例、`ply_samples`、D4 TTA。
- CNN：channels、residual block 數量、history channel 數、embedding 維度。
- Transformer：層數、heads、dropout、mean／attention pooling、實際 ply position。
- ArcFace：margin、scale、rank loss weight。
- 訓練：learning rate、weight decay、warmup、gradient clipping、batch size。
- 比對：CSLS 的 `k`、query 聚合方式、rank tolerance、n-gram／CNN ensemble weight。

搜尋時應一次只改一組有明確假設的參數，先用較小的 smoke run 檢查流程，再用固定資料切分與收斂條件跑正式比較。不要為了讓 Top-5 好看而忽略 Top-1，也不要在同一個 val set 上無限制調參後直接宣稱泛化效果。

**可加強方向：**可以建立固定實驗表，記錄 seed、資料切分、checkpoint step、gallery size、query size、所有 `--set` 參數與 Top-1／Top-5，並最後只在 test split 做一次確認。

## 目前狀態與驗證限制

本機 CPU 已完成 n-gram 驗證：基線 Top-1 92.25%、Top-5 97.50%；CSLS 開啟後 Top-1 93.75%、Top-5 97.00%；`score_mean` Top-1 持平、Top-5 98.00%；`vote` Top-1 75.25%，已淘汰。

CNN 專屬功能包含 D4 TTA、真實手數位置、attention pooling、rank filter、history channel，以及最終 n-gram + CNN 融合，必須交由有 PyTorch／GPU 的環境驗證。正式比較應使用 gallery 100、400 位候選、同一個收斂後 checkpoint，並以關閉／開啟的 val Top-1 作為主要消融結果。

目前本機測試結果為 `54 passed, 3 skipped, 0 failed`。3 個 skip 是因 CPU 開發環境未安裝 PyTorch，分別來自 `tests/test_device.py`、`tests/test_models.py`、`tests/test_training.py`。

**可加強方向：**由 GPU 隊友補齊 CNN checkpoint 的 runtime load 與各開關消融，並把每項結果回填到 `docs/experiments.md`，形成程式設計、單元測試與實驗數字互相對應的完整紀錄。
