# 評估結果

這裡只放目前最佳的組成與分數。每個實驗的假設、做法與結果記在 GitHub issue（label「研究紀錄」）和對應的 PR。

目前最後一次上傳的檔案（Tier-3：issue #190 的 Tier-2 大合體換成 issue #198 的 8,007 人對手社群圖）不是這裡的研究基準，它的組成、權重與重現步驟見 [final_submission.md](final_submission.md)。

## 目前最佳（2026-11-23）

設定檔 [ensemble_b135.yaml](../configs/ensemble_b135.yaml)（配對核：[rank_prior.yaml](../configs/rank_prior.yaml)），重現指令見 [commands.md](commands.md#重現目前最佳)。B126（[ensemble_b126.yaml](../configs/ensemble_b126.yaml)）再加合併包 5（issue #162）的五個成員：B112、B113、B110、B131、B134。

| 步驟 | 內容 |
|---|---|
| 序列模型 | 三個平均，`seq_weight` 1.0（CNN 不進分數，只用來定分數尺度）：`moveseq_nextmove_arc12`（B63c：下一手預訓練起訓，加 OGS 全部約 3 萬位玩家）在各題組候選人上微調 300 步（B112）；`moveseq_nextmove_hd1`（B80：下一手預訓練起訓，加 OGS 6,807 人、排除讓子棋）同樣微調 300 步；`moveseq_b90_wpool`（B90：B63c 設定，ArcFace 池化改用凍結下一手老師的 (1 − p)^γ 加權，γ = 1）（B113） |
| 重排 | 前 20 名用兩個重排器打分：`rerank_b63c`（B63c 當編碼器）與 `rerank_b80`（B80 當編碼器），各自 z 標準化後平均，權重 0.25（B110）；再加第三個重排器 `b131`（B63c 當編碼器，訓練時加 OGS 全部玩家），權重 0.125（B131）。三個重排器都在 B126 的混合分數（B63c＋B80_enr）前 20 名打分 |
| 段位先驗 | B63c 與 B80 的身分頭各自認出每盤對手那一方是哪位訓練玩家（只算 6,807 個 train 類別），兩個 softmax 平均後依段位檔加總成對手段位分布；配對核 P(本人段位 − 對手段位 \| 互先／讓先執黑／讓先執白) 用訓練棋中 B63c 頭 softmax 最大值 ≥ 0.9 的 251,184 盤估。候選人 gallery 與每題題目盤各自把各盤似然的 0.5 次方相乘成段位後驗，加上 0.5·sd(分數)·(log Σ P題·P候選 − log Σ P題·π) |
| 對手社群 | 訓練棋裡認得出的對手（≥ 0.9）連成對戰圖；題目與候選人各自把認得出的對手（≥ 0.5）沿圖擴散一步，兩者 cosine 去掉每題平均、除以標準差，加上 0.2·sd(分數)·社群項（B134）。sd 和段位先驗用同一個（加這兩項之前的分數） |
| 指派 | 兩格 Sinkhorn：溫度 0.03，每位候選人第二題扣 λ = 5 |
| 前 5 名重排 | 每題 Sinkhorn 後的前 5 名，用這 5 人的 gallery 逐盤 embedding（B63c 與 B80_enr 各自 L2 後並排，加執色）訓 5 類 logistic regression（C = 0.03），前 5 名內依 z(Sinkhorn 分數) + 0.5·z(LR) 重排；前 5 名的人選不變 |

| 評分集（40 組一人一題） | p = 0 | p = 0.08 | p = 0.1 |
|---|---:|---:|---:|
| v2 big val | 0.8607 | 0.8496 | 0.8467 |
| v2 big test | 0.8512 | 0.8399 | 0.8410 |
| eval_v2_b93 test（6,000 題） | 0.8577 | 0.8395 | 0.8404 |

p 是每題改抽「同組裡已出現過的玩家」的機率（正式題組有人出現兩次，p = 0.08 接近實況）；p = 0 即一人一題。對 B126 的差（p = 0.08）：val +0.0084（成對 sd 0.0027）、b93 test +0.0121（sd 0.0018）、v2 big test +0.0078（sd 0.0024），1 盤題最多。分數偏樂觀的地方：前 5 名重排、段位先驗、社群項與第三個重排器的權重都在 v2 big val 上選；B131、B134 在合併前已在 b93 test 上看過，b93 不算獨立確認。

提交檔 `runs/submissions/20261123_v2_bundle5_b63cenr_b90_rf110_rr131_opprank2h05_oppcomm02_twoslot003l5_postLR05_oldB82w10.csv`。新題（pub2、priv2）由 `ensemble-submit` 產生；第一輪測試題（pub_、priv_）沿用同一份檔案裡的列，做法是 B63c 與 B80 兩個序列成員在舊題上打分後用匈牙利法取第 1 名、Sinkhorn 取第 2–5 名（`scripts/final_assembly/build_old_questions.py`，見 [commands.md](commands.md#第一輪測試題pub_priv_)）。

## 評分方式

- **評分集**：新切分 `splits_v2.csv` 的 v2 big（[data.md](data.md#切分)）。val 用來選擇，test 只做最後確認，不在 test 上調參。
- **一人一題抽樣**：從 2,000 題裡每位候選人最多抽一題、湊成 400 題，抽 40 組（`ensemble.eval.n_samples`、`seed`）取平均。
- **雜訊**：兩個組合的差值標準差約 0.002（多加一個成員）到 0.004（換掉一個成員），比較時差值要超過約兩倍標準差才算有差；單一組合的絕對分數標準差約 0.013。
- **外部資料**：OGS 棋譜（[commands.md](commands.md#外部棋譜ogs)）。

## 評分集

| 評分集 | 候選人 | gallery | 題數 | 用途 |
|---|---:|---|---|---|
| **v2 big** | 600 | 10 盤，黑白混合 | 2,000，1／2／3／5 盤各 500 | 主要比較 |
| v2 | 600 | 同上（同一份 gallery） | 400，各 100 | 對照真實題數 |
| old | 50 位重度 | 100 盤，只有黑 | 400，5／10／15／20 盤各 100 | 原測試集的退步檢查；50 選 1，比真實簡單 |

候選人都不在訓練集。產生指令見 [commands.md](commands.md#評分集)。
`cnn-eval` 另外會印**評分集 loss**：每題對所有候選人的相似度乘 32 做 softmax，取正解的 cross-entropy 平均；完全亂猜是 ln(候選人數)，600 人時約 6.40。
