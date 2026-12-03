# 模型

模型把**一盤棋**轉成一個 256 維的棋風向量：同一個人的棋要靠近，不同人的棋要分開。
考試時用這個向量比對候選人，不需要重新訓練。

這份文件負責**方法**：各模型的架構、訓練目標、打分公式與融合各段的原理。不負責：最後一次上傳用了哪些成員、參數值、權重與重現步驟（[final_submission.md](final_submission.md)）、指令與設定鍵（[commands.md](commands.md)）、資料與評分集（[data.md](data.md)）、數字（[results.md](results.md) 與研究 issue）。

**最後一次上傳只用到序列模型與其後的各段**，依九段流程的順序是：[序列模型](#序列模型)、[MFA-Conformer](#mfa-conformer)、[重排器](#重排器)、[雙流重排器](#雙流重排器)、[段位先驗與對手社群項](#段位先驗與對手社群項)、[KataGo HumanSL 反事實殘差](#katago-humansl-反事實殘差)、[PSDA 後端](#psda-後端)、[兩格 Sinkhorn 分配](#兩格-sinkhorn-分配)、[前 5 名 LR 重排](#前-5-名-logistic-regression-重排)；同色原型、hubness 與 Hungarian 指派見[推論](#推論)。下面的「架構」「訓練」兩節是早期的盤面 CNN（設定 [handicap.yaml](../configs/handicap.yaml)），最後一次上傳沒有用到它的分數，只在舊題與重排器候選池拿它混合分數的標準差當尺度（見 [final_submission.md](final_submission.md)）。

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
4. 扣掉 0.5 × 該候選人的 hub 懲罰：把每盤 gallery 棋對所有候選人的同色代表向量打分（遮掉它自己的主人），
   每位候選人取他得到的前 30 高分的平均（matching.py `gallery_hubness`），壓低和很多別人的棋都像的候選人
5. CNN 與序列模型的分數矩陣標準化後加權相加（目前最佳只用三個序列模型），前 20 名再用[重排器](#重排器)調整
   （目前最佳：兩個重排器的平均，再加第三個重排器）
6. 加段位先驗：序列模型的身分頭（目前最佳用兩個模型的頭平均）認出每盤對手是哪位訓練玩家，
   由對手的段位和配對規律（互先段位相同、讓先黑棋低一段）推本人段位；候選人與題目的段位越吻合，
   分數加越多。再加對手社群項：題目與候選人的對手在訓練棋的對戰圖上越常是同一群人，分數加越多
   （最終提交檔另外加一個涵蓋全部訓練玩家的身分頭，用來讀對手的段位分布，見 [commands.md](commands.md#重現最終提交檔2026-11-24)；原理見[段位先驗與對手社群項](#段位先驗與對手社群項)）
7. 兩格 Sinkhorn 指派：每位候選人優先只接一題，第二題要扣分（[兩格 Sinkhorn 分配](#兩格-sinkhorn-分配)）
8. 取前 5 名；可選擇再用這 5 人的逐盤 embedding 訓一個 5 類 logistic regression，只在前 5 名內調整順序（[前 5 名 logistic regression 重排](#前-5-名-logistic-regression-重排)）
```

最後一次上傳在這條流程上另加[大合體](#大合體的三個家族與-psda)的三個家族與 PSDA：MFA-Conformer 接在序列分數之後、雙流重排器接在重排器之後、HumanSL 與 PSDA 接在段位與社群項之後。實際的段落順序與參數值見 [final_submission.md](final_submission.md#新題的流程與參數)。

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
預訓練最多 7 epoch、4 小時，每小時檢查一次 held-out 下一手 top-1，增加不到 0.005 就停。

**依難預測的手加權池化**（B90）：池化時每手乘上 `(1 - p_t)^γ`（`γ = 1`），`p_t` 是凍結的下一手老師給實際落子的機率，讓一般人不會這樣下的手占較大比重。老師是凍結預訓練編碼器、只訓練下一手頭 1 epoch 得到的模型（B84，`train.freeze_encoder`、`train.init_next_head`）。

**分池微調**：每個候選池（val、test、pub2、priv2 各自）把候選人加成新的 ArcFace 類別，類別向量初始化為該候選人 gallery 的平均 embedding，再微調 300 步（lr 1e-4、warmup 200、不用排程，每個 batch 64 盤訓練棋加 64 盤 gallery 棋）。每個池只用自己的微調模型作答，Public 與 Private 的候選池不混用（官方 Q&A Q10）。

打分和 CNN 相同（[推論](#推論)第 2～4 步，[matching.py](../src/gowho/matching.py) 的 `colour_prototypes`、`score_colour_prototypes`、`gallery_hubness`）：

```text
p_c = normalize((S_c + s·ē) / (n_c + s)),  s = 10
```

`S_c` 是候選人 gallery 中執 `c` 色的 `n_c` 盤 embedding 和，`ē` 是他全部 gallery 盤的平均。gallery 只有 10 盤、某一色可能只有 0 到 10 盤，收縮讓沒有該色棋譜的候選人也有原型。

## 重排器

程式：[rerank/model.py](../src/gowho/rerank/model.py)，設定 [rerank.yaml](../configs/rerank.yaml)。
原型打分把候選人的 10 盤 gallery 壓成一個向量，只在兩三盤出現的習慣會被平均掉。
重排器是一個小的 cross-attention 模型（寬 128、2 層、4 個 head、FFN 256）：兩邊都用凍結序列編碼器輸出的逐手向量（只取本人的手），
題目每一手對候選人 gallery 的所有手做 attention，每個區塊的更新看 attention 輸出 `a` 與 `q ⊙ a`，最後輸出一對（題目、候選人）的純量分數。
訓練用 episode：每個 episode 取一位錨點玩家和 15 位原型相近的鄰居（從最近的 50 人中抽），照考題格式抽 10 盤 gallery 與 1／2／3／5 盤題目，
AdamW lr 3e-4、warmup 500、cosine，最多 60,000 步或 160 分鐘。

重排器的分數只在前 `k` 名（目前用 20）有值。混入時先對有值的格子做 z-score，其餘格子補該題的最小值，加權相加後把整個矩陣縮回原本的標準差（[ensemble.py](../src/gowho/ensemble.py) `mix_rerank`），所以前 `k` 名以外的候選人不會只靠重排項超車。

## 段位先驗與對手社群項

程式：[rankprior.py](../src/gowho/rankprior.py)（`opponent_graph`、`community_term`）。
身分分數已經用到題目棋手自己的手，從同樣的手再猜段位不會多出資訊。多出來的資訊在對手那一側：序列模型的 ArcFace 頭常常認得出對手是哪位訓練玩家，而訓練玩家的段位是已知的（所在的等級檔），伺服器又是依段位配對（互先同段、讓先時弱的一方執黑、差一段）。

- 配對核：在訓練棋中，挑對手被身分頭高信心認出的棋，按棋局類型統計「本人段位 − 對手段位」的分布。
- 每盤棋把對手側 embedding 經身分頭的 softmax 依等級檔加總，得到對手的段位分布，經配對核推成本人段位的似然（每盤取 `α = 0.5` 次方）；候選人的 gallery 和題目的幾盤各自相乘成段位後驗 `P_c`、`P_q`。可以用幾個身分頭讀對手再平均。
- 段位項 `= log Σ_r P_q(r)·P_c(r) − log Σ_r P_q(r)·π(r)`，`π` 是池內候選人後驗的平均。

對手社群項看題目和候選人的對手是不是同一群人：每盤被認出的對手（信心至少 0.5）以信心投票，投票向量在對戰圖上擴散一次後做 L2 正規化，社群項是題目與候選人兩個向量的 cosine（每列置中、沒有認出對手的題目給 0）。對戰圖的邊來自訓練棋中對手被認出的對局，只用訓練棋與候選人 gallery 棋譜，不用任何題目答案。兩項都以「目前分數矩陣的幾個標準差」為單位加入。

## 大合體的三個家族與 PSDA

這幾段都產生一個「題目 × 候選人」的分數矩陣，z-score 後以目前矩陣的標準差為單位加權相加。

### MFA-Conformer

程式：[jax_mfa.py](../scripts/mfa_conformer/jax_mfa.py)，用 JAX 在 Colab TPU 上訓練。Conformer 編碼器看完整盤面脈絡，各層輸出串接（multi-layer feature aggregation）後用 attentive statistics pooling（加權平均與標準差）成一盤的 embedding。
訓練分三階段：因果的下一手與下兩手預訓練、ArcFace 身分訓練、每個候選池 300 步分池微調。打分和序列模型同樣用同色原型。

### KataGo HumanSL 反事實殘差

程式：[probe_humansl.py](../scripts/humansl/probe_humansl.py)（`choose_own_plies`、`extract_games_humansl`）、[fit_all8007_humansl.py](../scripts/humansl/fit_all8007_humansl.py)。
用 KataGo 公開的 HumanSL 網路（`b18c384nbt-humanv0`，18 個 block、384 channel 的盤面 CNN），權重凍結不訓練。
對本人下的每一手 `m_t`，取網路最後一層的空間特徵 `F(s_t)` 和人類策略 `π_h(·|s_t)`：

```text
Δ_t = F(s_t)[:, m_t] − Σ_a π_h(a|s_t) · F(s_t)[:, a]
```

也就是「實際下的這一手」減去「一般人在這個局面預期會下的手」的特徵，抵掉局面本身，留下這位棋手系統性的偏離。

每盤只取本人的手、只看前 260 手，本人的手超過上限時沿手數等距抽樣。每盤的特徵由這些手的殘差 `Δ_t`（384 維）彙整成幾個 view：

- `delta_mean`：`Δ_t` 的平均；`delta_surp`：以意外度 `1 − π_h(m_t|s_t)`（截在 [0.01, 1]）加權的平均；`delta_ent`：以人類策略的熵（截在 [0.05, 10]）加權的平均；`delta_std`：逐維標準差。
- `delta_phases`：開局（第 0–59 手）、中盤（60–149）、官子（150 手以後）三段各自的平均，共 1,152 維；某段沒有手就用全盤平均。
- `chosen_mean`：實際落點特徵 `F(s_t)[:, m_t]` 的平均。
- `scalars`：16 個純量，例如實際落點的 `log π_h` 平均與標準差、意外度與熵的平均與標準差、落在人類策略第 1／前 5 名的比例、價值頭勝率的平均與標準差、前 60 手的比例、殘差範數的平均。

兩種打分：

- 全域 LDA：把 `delta_surp, delta_mean, delta_ent, delta_std, chosen_mean, scalars` 接成 1,936 維，逐維標準化後，先用類內共變異（加對角正則）做 WCCN 白化，再對類別平均做特徵分解，每個方向依 SNR（特徵值減一個門檻、截在 0 以上）以 `sqrt(snr / (snr + 0.1))` 縮放，不截斷維度（低 SNR 的方向權重為 0）。投影後的逐盤向量 L2 正規化，和序列模型同樣用同色原型 cosine 減去 hub 懲罰打分。
- 4-view：`delta_surp, delta_phases, delta_std, chosen_mean` 四個 view 各自只用該候選池的 gallery 擬合同樣的 SNR-WCCN（`gallery_snr_wccn`），各自打分、z-score 後平均。

### 雙流重排器

程式：[model_dual_rerank.py](../scripts/dual_rerank/model_dual_rerank.py)。[重排器](#重排器)的加強版：
attention 的 query／key 用凍結下一手預訓練編碼器的局面 token 加手數、落點、執色等資訊決定「哪些手可以互相比」，value 用 B63c、B80 等身分 token 比較「下法像不像」；
兩個方向（題目看 gallery、gallery 看題目）都做 cross-attention，互動特徵用 `[a, q ⊙ a, |q − a|]`，最後用加權平均、標準差與最大值池化。混入方式同重排器（只在前 `k` 名有值）。

### PSDA 後端

對幾個成員的逐盤 embedding，各自用 von Mises–Fisher 模型（EM 估參數，執色收縮與 hub 懲罰同原型打分）算題目與候選人來自同一人的對數概似比，再加權平均。

## 兩格 Sinkhorn 分配

程式：`build_grand_submission.py` 的 `sinkhorn_bucket_two_slot`。
官方說明候選庫中可能有不對應題目的玩家，也可能有人對應不只一題，所以不做嚴格一對一指派，而是用軟性的兩格分配：
每位候選人有兩格，第一格免費、第二格要先扣 `λ`（以分數除以溫度 `t` 之後的單位計），用 Sinkhorn 迭代求每題對每位候選人的機率。
另有一個「空位」吸收多出的容量，並限制同一個題目盤數（1／2／3／5）的題組內，每位候選人總共最多被分到一題。分配完的機率矩陣再取每題前 5 名。

## 前 5 名 logistic regression 重排

程式：[ensemble.py](../src/gowho/ensemble.py) 的 `top5_local_rerank`。
每一題對前 5 名，用這 5 人的 gallery 棋（各 10 盤）訓練一個 5 類 logistic regression（正則化 `C`），特徵是幾個成員各自 L2 正規化後的逐盤 embedding 串接，加上執色。
題目各盤的對數機率加總得到 `g`，新順序依 `z(原分數) + w·z(g)` 排（兩者都在這 5 人內 z-score），所以只會調整前 5 名的順序，不會換人。

真實盤面特徵由 [features.py](../src/gowho/moveseq/features.py) 用 numba 把每盤棋重播一次算出，每手壓成 1～2 個 int64；一百萬盤約 2～4 分鐘，算完存檔重複使用。

