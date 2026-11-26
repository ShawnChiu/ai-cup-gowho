# 最終上傳檔的方法細節

最後一次上傳（Tier-3）每一段怎麼算分。檔案組成、權重 MD5 與重現指令見 [final_submission.md](final_submission.md)，模型架構的總覽見 [model_overview.md](model_overview.md)。
這份文件是最終報告「貳、演算方法與模型架構」的完整版：報告有字數上限，只留流程與各段一兩句，細節寫在這裡。

## 整體流程

新題（`pub2_`、`priv2_`）由下列各段依序產生一個「題目 × 候選人」的分數矩陣，最後每題取前 5 名；舊題 800 列用較簡單的流程（[舊題](#舊題)）。
每段加進來的分數都先 z-score，再以目前矩陣的標準差為單位加權，所以權重是「占幾個標準差」，不受各段分數尺度影響。

1. 序列混合：四個序列成員（B138、B80_enr、B90、B80all_enr）的分數等權平均（[序列模型](#序列模型)）。
2. MFA-Conformer：`(1 - w_C)·z(序列混合) + w_C·z(MFA)`，`w_C = 0.65`，再縮回序列混合的尺度（[MFA-Conformer](#mfa-conformer)）。
3. 三個重排器：在前 20 名上打分，B78 與 B110 先平均再以 `a = 0.25` 混入，B131 以 `a = 0.125` 混入（[重排器](#重排器)）。
4. 雙流重排器：在前 30 名上打分，兩個版本平均，以 `a_B = 0.04` 混入（[雙流重排器](#雙流重排器)）。
5. 段位先驗（0.5 個標準差）與對手社群項（0.2 個標準差）（[段位先驗與對手社群項](#段位先驗與對手社群項)）。
6. KataGo HumanSL 特徵的分數，`w_A = 0.14`（[KataGo HumanSL 反事實殘差](#katago-humansl-反事實殘差)）。
7. PSDA 後端分數，`b_PSDA = 0.04`（[PSDA 後端](#psda-後端)）。
8. 兩格 Sinkhorn 分配（[兩格 Sinkhorn 分配](#兩格-sinkhorn-分配)）。
9. 前 5 名 logistic regression 重排，只調整前 5 名內的順序（[前 5 名 logistic regression 重排](#前-5-名-logistic-regression-重排)）。

程式：[build_grand_submission.py](../scripts/final_assembly/build_grand_submission.py)（`build_pool`）、[build_tier3_submission.py](../scripts/final_assembly/build_tier3_submission.py)。

### 融合與後處理參數

「標準差」指加入當下分數矩陣的標準差。

| 參數 | 意義 | 值 |
|---|---|---|
| 序列成員權重 | B138、B80_enr、B90、B80all_enr 的分數 | 等權平均 |
| MFA 版本混合 | 全員 12 epoch 版：v1（各自 z-score） | 0.8 : 0.2 |
| `w_C` | MFA 對序列混合的比重 | 0.65 |
| `a`（B78＋B110） | 兩個重排器 z-score 平均後混入，前 20 名 | 0.25 |
| `a`（B131） | 重排器 B131 混入，前 20 名 | 0.125 |
| 雙流重排器版本混合 | 25k 版：全員版 | 0.5 : 0.5 |
| `a_B` | 雙流重排器混入，前 30 名 | 0.04 |
| 段位項權重 | 單位：標準差 | 0.5 |
| 社群項權重 | 單位：標準差；認對手的信心門檻 0.5 | 0.2 |
| `w_A` | HumanSL 分數；單位：標準差 | 0.14 |
| PSDA 成員比重 | B138 : B80_enr : MFA | 1 : 1 : 2 |
| `b_PSDA` | PSDA 分數混入 | 0.04 |
| Sinkhorn 溫度 `t`、第二格代價 `λ`、迭代數 | [兩格 Sinkhorn 分配](#兩格-sinkhorn-分配) | 0.03、5.0、300 |
| LR 正則化 `C`、混合權重 | [前 5 名 LR 重排](#前-5-名-logistic-regression-重排) | 0.03、0.5 |

## 序列模型

設定：[moveseq.yaml](../configs/moveseq.yaml)。以落子為 token 的 Transformer（6 層、寬 256、8 個 head、FFN 1024、dropout 0.1），一盤最多取 320 手。
每手的輸入除了座標、執色與是否讓子，還有兩種局部特徵：在 GPU 上重建、不處理提子的 7×7 棋盤區塊，以及事先完整重播（含提子）算出的 5×5 視窗、提子數、氣、棋串大小與叫吃。
整盤的 token 輸出池化成一個 embedding，訓練時接 ArcFace（scale 32、margin 0.2），每位訓練玩家一個類別。
AdamW（weight decay 0.01），batch 128，cosine 排程，梯度裁剪 1.0，混合精度。

**下一手預訓練。** 同一個編碼器先做因果的下一手預測，最多 7 epoch、4 小時，每小時檢查一次 held-out 下一手 top-1，增加不到 0.005 就停。
原版跑滿 4 小時停在第 7 epoch，held-out 下一手 top-1 0.4946（`runs/moveseq_nextmove_pre/train.log`）。

**三個身分成員。** 都從預訓練權重起訓，lr 2.5e-4，12 epoch：

- B63c：訓練玩家加上 OGS 全部 29,983 位玩家（每個 epoch 從 3,858,745 盤 OGS 棋中重新抽 874,297 盤），seed 8。最終上傳檔把這一格換成 B138：同配方，改用官方全部 8,007 位玩家、訓練 24 epoch。
- B80：只留互先與讓一子的棋（`max_handicap=1`），OGS 只加 6,807 位玩家，seed 12，身分頭重新初始化。最終上傳檔另加全員 8,007 人版的 B80（B80all）當第四個成員。
- B90：B63c 的設定，池化時每手乘上 `(1 - p_t)^γ`（`γ = 1`），`p_t` 是凍結的下一手老師給實際落子的機率，讓難以預測的手占較大比重。老師是凍結預訓練編碼器、只訓練下一手頭 1 epoch 得到的模型（B84）。

玩家數與盤數見各 `train.log` 開頭；B90 的指令見 `runs/b90_wpool/run_b90.sh`。

**分池微調。** 每個候選池（val、test、pub2、priv2 各自）把候選人加成新的 ArcFace 類別，類別向量初始化為該候選人 gallery 的平均 embedding，
再微調 300 步（lr 1e-4、warmup 200、不用排程，每個 batch 64 盤訓練棋加 64 盤 gallery 棋）。
每個池只用自己的微調模型作答，Public 與 Private 的候選池不混用（官方 Q&A Q10）。

**打分**（[matching.py](../src/gowho/matching.py) 的 `colour_prototypes`、`score_colour_prototypes`、`gallery_hubness`）。
每位候選人依執色各算一個原型：候選人 gallery 中執該色的 `n_c` 盤 embedding 和 `S_c`，向他全部 gallery 盤的平均 `ē` 收縮，

```text
p_c = normalize((S_c + s·ē) / (n_c + s)),  s = 10
```

gallery 只有 10 盤、某一色可能只有 0 到 10 盤，收縮讓沒有該色棋譜的候選人也有原型。
題目的每一盤和同執色的原型算 cosine，同一題的各盤取平均，得到題目對候選人的分數。
最後扣掉 hub 懲罰：把每盤 gallery 棋對所有候選人的同色原型打分（遮掉它自己的主人），每位候選人取他得到的前 `k = 30` 高分的平均當懲罰，分數減去 0.5 倍懲罰，壓低和很多別人的棋都像的候選人。

## 重排器

程式：[rerank/model.py](../src/gowho/rerank/model.py)，設定 [rerank.yaml](../configs/rerank.yaml)。
原型打分把候選人的 10 盤 gallery 壓成一個向量，只在兩三盤出現的習慣會被平均掉。
重排器是一個小的 cross-attention 模型（寬 128、2 層、4 個 head、FFN 256）：兩邊都用凍結序列編碼器輸出的逐手向量（只取本人的手），
題目每一手對候選人 gallery 的所有手做 attention，每個區塊的更新看 attention 輸出 `a` 與 `q ⊙ a`，最後輸出一對（題目、候選人）的純量分數。
訓練用 episode：每個 episode 取一位錨點玩家和 15 位原型相近的鄰居（從最近的 50 人中抽），照考題格式抽 10 盤 gallery 與 1／2／3／5 盤題目，
AdamW lr 3e-4、warmup 500、cosine，最多 60,000 步或 160 分鐘。

最終流程用三個重排器，都在同一份候選池的前 20 名打分：

- B78：編碼器是 B63c。
- B110：編碼器是 B80，其他同 B78。
- B131：B78 的設定，只留 `HD ≤ 1` 的棋，訓練時另加 OGS 全部玩家（每人最多 60 盤）。

重排器的分數只在前 20 名有值。混入時先對有值的格子做 z-score，其餘格子補該題的最小值，加權相加後把整個矩陣縮回原本的標準差（`mix_rerank`），所以前 20 名以外的候選人不會只靠重排項超車。B78 與 B110 先各自 z-score 再平均，當成一項混入。

三個重排器打分用的「前 20 名」不是整體流程第 1 步的四成員序列混合，而是另一個只有兩個成員的混合：B138 的原始分數（不分池微調）與 B80 分池微調後的分數的平均，再縮放到 CNN 混合分數的標準差（CNN 權重為 0，只決定尺度；[ensemble.py](../src/gowho/ensemble.py) `combine`，`seq_weight=1.0`）。
重排器本身沒有重訓：B78 與 B131 用 B63c 編碼器、B110 用 B80 編碼器；把 B63c 換成 B138 只改了候選池，三個重排器在新的前 20 名重新打分。

## 段位先驗與對手社群項

程式：[rankprior.py](../src/gowho/rankprior.py)（`opponent_graph`、`community_term`）。
身分分數已經用到題目棋手自己的手，從同樣的手再猜段位不會多出資訊。多出來的資訊在對手那一側：序列模型的 ArcFace 頭常常認得出對手是哪位訓練玩家，而訓練玩家的段位是已知的（所在的等級檔），伺服器又是依段位配對（互先同段、讓先時弱的一方執黑、差一段）。

- 配對核：在訓練棋中，挑對手被身分頭高信心認出的棋，按棋局類型統計「本人段位 − 對手段位」的分布。
- 每盤棋把對手側 embedding 經身分頭的 softmax 依等級檔加總，得到對手的段位分布，經配對核推成本人段位的似然（每盤取 `α = 0.5` 次方）；候選人的 gallery 和題目的幾盤各自相乘成段位後驗 `P_c`、`P_q`。
- 段位項 `= log Σ_r P_q(r)·P_c(r) − log Σ_r P_q(r)·π(r)`，`π` 是池內候選人後驗的平均；以 0.5 個標準差加入。最終流程用五個身分頭讀對手（`b63c, b80raw, b80all, b63call24, mfa_all12`，前兩個 6,807 類，後三個 8,007 類）。

對手社群項看題目和候選人的對手是不是同一群人：每盤被認出的對手（信心至少 0.5）以信心投票，投票向量在對戰圖上擴散一次後做 L2 正規化，社群項是題目與候選人兩個向量的 cosine（每列置中、沒有認出對手的題目給 0），以 0.2 個標準差加入。
Tier-3 的對戰圖用三個 8,007 類的頭建圖：8,007 位玩家的訓練棋加上 val／test 玩家自己的棋，對手被認出的信心至少 0.90 才算一條邊，圖運算用 `0.65·A + 0.35·A²`（`A` 是列正規化鄰接矩陣，`A²` 是二跳）。對戰圖只用訓練棋與 val／test 玩家的 gallery 棋譜，不用任何題目答案。

## MFA-Conformer

程式：[jax_mfa.py](../scripts/mfa_conformer/jax_mfa.py)，用 JAX 在 Colab TPU 上訓練。Conformer 編碼器看完整盤面脈絡，各層輸出串接（multi-layer feature aggregation）後用 attentive statistics pooling（加權平均與標準差）成一盤的 embedding。
訓練分三階段：因果的下一手與下兩手預訓練、ArcFace 身分訓練、每個候選池 300 步分池微調。最終流程用兩個版本的分數 0.8 : 0.2 混合：全員 8,007 人訓練 12 epoch 的版本，和 6,807 人的 v1。

v1 的設定（[run_plan_c.sh](../scripts/mfa_conformer/run_plan_c.sh)、`runs/c1_mfaconformer/plan_c.log`）：寬 320、8 層、8 個 head、FFN 1280、MFA 512 維、embedding 320 維，batch 128，seed 42，Colab TPU v5e-1。

- 每個 epoch 抽 1,709,608 盤（官方 train 835,311 盤加 OGS 874,297 盤，OGS 從 29,983 人、3,858,745 盤 `HD ≤ 1` 的池子抽），13,356 步。
- 預訓練 5 epoch（lr 5e-4、warmup 800），held-out 下一手 top-1 0.5134，每 epoch 約 35 分。
- ArcFace 原定 12 epoch（lr 2.5e-4、warmup 1000、5.4 小時上限），第一次在第 1 個 epoch 結尾因程式錯誤（`ValueError: output array is read-only`）中止，重跑改為 7 epoch cosine，每 epoch 約 36 分；重跑的 log 沒有印出學習率，以 `run_plan_c.sh` 的設定為準。
- ArcFace 類別包含 6,807 位訓練玩家與 29,983 位 OGS 玩家，共 36,790 類。第 7 個 epoch 的 holdout top-1 0.6245；單模型在 v2 big val／test 全部 2,000 題、每題直接依分數排名的平均得分（`jax_mfa.py` 內建評估，不是 40 組抽樣分數）0.7964／0.7942，分池微調 300 步後 0.8021／0.7994。

## KataGo HumanSL 反事實殘差

程式：[probe_humansl.py](../scripts/humansl/probe_humansl.py)（`choose_own_plies`、`extract_games_humansl`）、[fit_all8007_humansl.py](../scripts/humansl/fit_all8007_humansl.py)。
用 KataGo 公開的 HumanSL 網路（`b18c384nbt-humanv0`，18 個 block、384 channel 的盤面 CNN），權重凍結不訓練。
對本人下的每一手 `m_t`，取網路最後一層的空間特徵 `F(s_t)` 和人類策略 `π_h(·|s_t)`：

```text
Δ_t = F(s_t)[:, m_t] − Σ_a π_h(a|s_t) · F(s_t)[:, a]
```

也就是「實際下的這一手」減去「一般人在這個局面預期會下的手」的特徵，抵掉局面本身，留下這位棋手系統性的偏離。

每盤只取本人的手、只看前 260 手，本人的手超過上限時沿手數等距抽樣：候選池的 gallery 與題目每盤最多 40 手，LDA 用的訓練玩家棋每人 12 盤、每盤最多 24 手（`colab_runner_plan_ab.py` 的 `--max-samples 40／24`、`--games-per-player 12`）。每盤的特徵由這些手的殘差 `Δ_t`（384 維）彙整成幾個 view：

- `delta_mean`：`Δ_t` 的平均；`delta_surp`：以意外度 `1 − π_h(m_t|s_t)`（截在 [0.01, 1]）加權的平均；`delta_ent`：以人類策略的熵（截在 [0.05, 10]）加權的平均；`delta_std`：逐維標準差。
- `delta_phases`：開局（第 0–59 手）、中盤（60–149）、官子（150 手以後）三段各自的平均，共 1,152 維；某段沒有手就用全盤平均。
- `chosen_mean`：實際落點特徵 `F(s_t)[:, m_t]` 的平均。
- `scalars`：16 個純量，例如實際落點的 `log π_h` 平均與標準差、意外度與熵的平均與標準差、落在人類策略第 1／前 5 名的比例、價值頭勝率的平均與標準差、前 60 手的比例、殘差範數的平均。

最終流程用的分數是兩項以 0.6 : 0.4 混合（各自 z-score），以 `w_A = 0.14` 加入：

- 全域 LDA：在 8,007 位玩家上擬合（6,807 位訓練玩家每人 12 盤共 77,873 盤，加上 val、test 候選人的 gallery 各 6,000 盤；不含 pub2、priv2）。把 `delta_surp, delta_mean, delta_ent, delta_std, chosen_mean, scalars` 接成 1,936 維，逐維標準化後，先用類內共變異（加 0.15 倍平均特徵值的對角正則）做 WCCN 白化，再對類別平均做特徵分解，每個方向依 SNR（特徵值減 0.08、截在 0 以上）以 `sqrt(snr / (snr + 0.1))` 縮放，不截斷維度（低 SNR 的方向權重為 0）。投影後的逐盤向量 L2 正規化，依執黑／執白各做一個原型（收縮 10），和序列模型同樣用原型 cosine 減去 0.5 倍 hub 懲罰打分。
- 4-view 分數：`delta_surp, delta_phases, delta_std, chosen_mean` 四個 view 各自只用該候選池的 gallery 擬合同樣的 SNR-WCCN（對角正則 0.2，`gallery_snr_wccn`），各自打分、z-score 後平均。

## 雙流重排器

程式：[model_dual_rerank.py](../scripts/dual_rerank/model_dual_rerank.py)。[重排器](#重排器)的加強版，在混合分數的前 30 名打分：
attention 的 query／key 用凍結下一手預訓練編碼器的局面 token 加手數、落點、執色等資訊決定「哪些手可以互相比」，value 用 B63c、B80 等身分 token 比較「下法像不像」；
兩個方向（題目看 gallery、gallery 看題目）都做 cross-attention，互動特徵用 `[a, q ⊙ a, |q − a|]`，最後用加權平均、標準差與最大值池化。
最終流程用兩個版本的分數平均，以 `a_B = 0.04` 混入：

- 25k 版（[colab_runner_b25k.py](../scripts/dual_rerank/colab_runner_b25k.py)、`runs/b160_dualrerank_25k/train.log`）：Colab GPU 上分兩段訓練。第 1 段設定 25,000 步、lr 3e-4、seed 160，150 分鐘上限到時停在第 9,842 步；第 2 段從第 1 段的權重續訓 15,000 步、lr 2e-4、seed 260、240 分鐘上限，合計 24,842 步。每個 episode 12 位玩家，題目側最多 256 手、gallery 側最多 768 手（打分時 1,024 手）；訓練玩家是 6,807 位訓練玩家加 29,983 位 OGS 玩家。
- 全員版（`runs/b160_dualrerank_all8007/run_b_all_now.cmd`、`train.log`）：從 25k 版的權重續訓，桌機 RTX 3070 Ti，12,000 步、lr 1.5e-4、seed 160、115 分鐘上限，實際 80.8 分鐘跑完（2026-11-24）。訓練玩家是官方訓練資料的全部 8,007 人（模擬切分的 train、val、test 都納入），加上同樣的 29,983 位 OGS 玩家，鄰居表共 36,793 人；其他設定和 25k 版相同。因為用到了 v2 big val／test 玩家的棋，全員版不能在本地模擬集評分；混入比例沿用 25k 版在模擬集上的設定。第 12,000 步附近的訓練 episode top-1 約 0.78。

## PSDA 後端

對 B138、B80_enr、MFA-Conformer 三個成員的逐盤 embedding，各自用 von Mises–Fisher 模型（EM 估參數，執色收縮與 hub 懲罰同原型打分）算題目與候選人來自同一人的對數概似比，三者以 1 : 1 : 2 平均，以 `b_PSDA = 0.04` 混入。

## 兩格 Sinkhorn 分配

程式：`build_grand_submission.py` 的 `sinkhorn_bucket_two_slot`（`t=0.03`、`lam=5.0`、`use_slack`、`bucket_cap`）。
官方說明候選庫中可能有不對應題目的玩家，也可能有人對應不只一題，所以不做嚴格一對一指派，而是用軟性的兩格分配：
每位候選人有兩格，第一格免費、第二格要先扣 `λ = 5`（以分數除以溫度 `t = 0.03` 之後的單位計），用 Sinkhorn 迭代 300 次求每題對每位候選人的機率。
另有一個「空位」吸收多出的容量，並限制同一個題目盤數（1／2／3／5）的題組內，每位候選人總共最多被分到一題。分配完的機率矩陣再取每題前 5 名。

## 前 5 名 logistic regression 重排

程式：[ensemble.py](../src/gowho/ensemble.py) 的 `top5_local_rerank`（`weight=0.5`、`C=0.03`）。
每一題對 Sinkhorn 後的前 5 名，用這 5 人的 gallery 棋（各 10 盤）訓練一個 5 類 logistic regression（`C = 0.03`），
特徵是 B138、B80_enr、MFA-Conformer（兩個版本各一塊）、HumanSL LDA 各自 L2 正規化後的逐盤 embedding 串接，加上執色。
題目各盤的對數機率加總得到 `g`，新順序依 `z(原分數) + 0.5·z(g)` 排（兩者都在這 5 人內 z-score），所以只會調整前 5 名的順序，不會換人。

## 舊題

舊題（`pub_`、`priv_` 共 800 列）是 400 位候選人各 100 盤黑棋、題目 5 到 20 盤黑棋。Tier-3 的舊題列和 2026-11-21 的提交檔逐格相同，B138、B80all、段位項與大合體都沒有用在舊題。指令見 [final_submission.md](final_submission.md#舊題pub_priv_)。

1. B63c（未微調）與 B80_enr（在舊題兩個候選池各微調 300 步）的原型分數平均；
2. 整個矩陣除以一個尺度（研究時是 CNN 混合分數的標準差，CNN 本身權重為 0；這個尺度不影響第 1 名，只影響 Sinkhorn 的有效溫度）；
3. 第 1 名用 Hungarian 一對一指派，第 2 到 5 名用 Sinkhorn 的機率排。

第 1 名的「一題對一人」是假設：成員檢查自己提交的檔案，發現舊題各題的第 1 名已經很接近一對一，因而推測舊題是一對一出題，之後用 Hungarian 指派的檔案上傳，Public 分數支持這個推測。Private 那一半沒有獨立的證據。
不做這個假設、每題直接取最高分時，`priv_` 只有 1／400 題的第 1 名不同（那題第 1、2 名的分數差 0.01 個標準差）。
