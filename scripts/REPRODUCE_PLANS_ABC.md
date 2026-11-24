# 可復現流程：Plan A / Plan B / Plan C（B158–B160）

本文件整理三個突破既有 B135 瓶頸的新方向完整可復現步驟、實驗結果與外部模型／論文引用，對應 GitHub Issues [#183](https://github.com/ShawnChiu/ai-cup-gowho/issues/183)、[#184](https://github.com/ShawnChiu/ai-cup-gowho/issues/184)、[#185](https://github.com/ShawnChiu/ai-cup-gowho/issues/185)。

---

## 實驗總表（在完整 B135 全鏈之上，`v2 big val` 選型 → `v2 big test` 完全盲測）

| 組合 | `val orig p=0.08` | `val xb p=0.08` | `test orig p=0.08` (盲測) | `test xb p=0.08` (盲測) | `test orig p=0.0` (盲測) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| B135 基準 | `0.8470` | `0.8473` | `0.8353` | `0.8401` | `0.8461` |
| + Plan A1（KataGo HumanSL 反事實殘差） | `+0.0042` | `+0.0038` | `+0.0021` (`w=0.12:+0.0032`) | `+0.0029` (`+2.6σ`) | `+0.0010` |
| + Plan B（解耦雙流重排器，25k 步版） | `+0.0046` | `+0.0039` | `+0.0027` | `+0.0031` (`+3.1σ`) | `+0.0028` |
| + Plan C（8L-320d Full-Board MFA-Conformer + 3頭） | `+0.0057` (`+4.4σ`) | `+0.0045` (`+3.5σ`) | `+0.0068` (`+5.2σ`) | `+0.0066` (`+5.5σ`) | `+0.0076` (`+5.8σ`) |
| **大合體（B135 + C + A1 + B 9.8k）** | `0.8566` (`+0.0096`) | `0.8555` (`+0.0083`) | `0.8431` (`+0.0078`) | `0.8491` (`+0.0090`) | `0.8551` (`+0.0090`) |
| **大合體 + 後端三升級（PSDA + B1 + LR+CA）** | **`0.8602` (`+0.0132`)** | **`0.8594` (`+0.0121`)** | **`0.8451` (`+0.0098`)** | **`0.8514` (`+0.0113`, `+4.3σ`)** | **`0.8598` (`+0.0137`, `+4.9σ`)** |

> 註：再疊加 Plan B `25k`（`a_b = 0.04`）於大合體上，盲測 `test xb p=0.08` 額外 `+0.0016`；Plan A2（超人版 KataGo `kata1-b18c384nbt`，[#188](https://github.com/ShawnChiu/ai-cup-gowho/issues/188)）疊加於 Plan A1 之上盲測無增益，已拒絕。

---

## 最終大合體組裝與全員 8,007 版官方無洩漏驗收（[#190](https://github.com/ShawnChiu/ai-cup-gowho/issues/190)）

所有跨家族權重（`w_c=0.65, w_A=0.14, a_b=0.04, b_psda=0.04`）完全鎖死於上方 6,807 訓練人版 `v2 big val → test` 盲測結果；全員 8,007 成員升級嚴格透過官方 `pub2 + priv2` 未微調（RAW）Gallery LOO 與對手 LOO AUC 逐項預先註冊驗收：

```bash
# 1. 項目 3（Family 1 槽位）、項目 4（Plan A1 8,007 vs 6,807 gal_lda）、項目 6a/6c（對手頭 AUC）
python scripts/final_assembly/check_loo_prechecks.py

# 2. 項目 5（Plan B 官方 Gallery 留 2 盤 LOO：50/50 平均 vs 25k）
python scripts/final_assembly/check_loo_plan_b.py

# 3. 項目 1、2、6-part2（Plan C ALL-12 RAW LOO、0.8/0.2 混用、Plan C ALL-12 8,007 類對手頭 AUC）
python scripts/final_assembly/check_loo_plan_c.py

# 4. 生成並稽核最終 Tier-2 Final 大合體提交 CSV（先以 Tier-2 Grand Top-30 聯集重打 Plan B）
#    下面只是最後一步；前面要先跑「不含 Plan B 的分數 → 候選池 → Plan B 重打」三步，
#    並加 --plan-b-25k-dir／--plan-b-all-dir 指到重打的輸出，完整指令見 docs/final_submission.md。
python scripts/final_assembly/build_grand_submission.py \
  --tag tier2_final --family1 4way --plan-c blend8020 --plan-b blend5050 \
  --plan-a 8007 --opp-heads b63c,b80raw,b80all,b63call24,mfa_all12 \
  --out-csv runs/submissions/20261124_grand_tier2_final.csv
```

---

## 1. Plan A：KataGo HumanSL 2D 全盤面反事實落子殘差（#183）

核心式：對每個抽樣己方落子 $m_t$（落子前盤面 $s_t$），從凍結的 KataGo HumanSL (`b18c384nbt-humanv0.ckpt`) 抽取 19×19 深層 trunk 張量 $F(s_t) \in \mathbb{R}^{384 \times 361}$ 與人類落子先驗 $\pi_h(a \mid s_t)$，計算反事實落子殘差：
$$\Delta_t = F(s_t)[:, m_t] - \sum_{a=0}^{360} \pi_h(a \mid s_t) F(s_t)[:, a]$$

```bash
# Step 1: 抽取四池反事實殘差（自動下載 KataGo v1.15.0 b18c384nbt-humanv0.ckpt 並作官方 GameState 對齊驗證）
python3 scripts/plan_a_humansl/probe_humansl.py \
  --data-root data --katago-dir /content/katago_humansl --out-dir runs/a1_humansl \
  --pools val test pub2 priv2 --max-samples 40 --batch-size 256

# Step 2: 抽取 6,807 訓練玩家 × 12 盤（77,873 盤）並擬合全局監督式閉式解 SNR-WCCN/LDA + ArcFace MLP
python3 scripts/plan_a_humansl/train_humansl_head.py \
  --data-root data --katago-dir /content/katago_humansl --emb-dir runs/a1_humansl \
  --games-per-player 12 --max-samples 24 --batch-size 256 --epochs 35 --enroll-steps 300 --seed 42 \
  --pools val test pub2 priv2

# Step 3: 本地 B135 全鏈驗證（val 選型 → test 盲測）
python3 scripts/plan_a_humansl/eval_plan_a_sup.py
```

---

## 2. Plan B：Flash-SDPA 解耦雙流雙向交叉注意力重排器（#184）

- Q/K 路由流：凍結因果 `moveseq_nextmove_pre` 落子前一步隱藏狀態 $h_{\text{sit}}[t-1]$ + 8 維代數結構通道（同執色、同讓子、3 頻率 $\cos/\sin$ 手數接近度）直接併入 Q/K 內積，啟用融合 SDPA。
- V 風格流：`B63c + B80 + post-sit` + 下一手驚訝度 $1 - p_t$，雙向 `q <-> g` + Attentive Statistics Pooling（Mean ⊕ Std ⊕ Max）。
- 候選池：`S_base Top-30 ∪ ens135 Top-30` 聯集（真解覆蓋率由 `0.9605 → 0.9790`）。

```bash
# Step 1: 建立含 RankPrior+Community 的 S_base 候選池矩陣
python3 scripts/plan_b_dualrerank/build_cand_pools.py

# Step 2: 訓練與四池 Top-30 聯集打分（支援 --resume 續訓）
python3 scripts/plan_b_dualrerank/train_dual_rerank.py \
  --data-root data --runs-root runs --cache-dir /content/mfa_cache \
  --out-dir runs/b160_dualrerank --base-scores-dir runs/b135_bundle \
  --steps 25000 --lr 3e-4 --q-limit 256 --g-limit 768 --eval-g-limit 1024 \
  --players-per-episode 12 --seed 160 --use-ogs --top-k 30 --score-pools val test pub2 priv2

# Step 3: 本地驗證
python3 scripts/plan_b_dualrerank/eval_plan_b.py
```

---

## 3. Plan C：全盤面上下文 8L-320d MFA-Conformer + ASP + 2-Ply Lookahead（#185）

全新 14.98M 骨幹架構家族（純 JAX/Flax/Optax on Colab TPU v5e-1）：
- 純 MXU 因果三角矩陣乘即時建構 19×19 全盤面上下文（`5×5` 粗化區域密度 + 四角 `3×3` 定石點 + 總手數 + 線位 + 前 4 手相對位移）+ 原生 `uint32 (lo, hi)` 無損 exact v1 5×5 提子／氣數／叫吃。
- 8 層 Conformer（Depthwise Conv kernel=9 + Multi-Head Attention + Macaron FFN）+ 跨層多尺度聚合（MFA）+ 注意力統計池化（Mean ⊕ Std, ASP）。
- Stage 1（5 epochs，1-ply + 0.5×2-ply 預訓練，`1-ply top1 = 0.5134`）→ Stage 2（ArcFace 36,790 類）→ Stage 3（四池 300 步分池微調）。

```bash
# Stage 1 -> Stage 2 (train-only 驗證版) -> Stage 3 (分池微調)
bash scripts/plan_c_mfaconformer/run_plan_c.sh

# 全員 8,007 玩家 12 輪滿血版（由桌機 Arch WSL 全自動執行並自動停機）
bash scripts/plan_c_mfaconformer/desk_run_plan_c_all12.sh

# 本地大合體（B135 + Plan C + 3rd Opponent Head + Plan A + Plan B）驗證
python3 scripts/plan_c_mfaconformer/eval_plan_c_and_grand.py
```

---

## 外部預訓練模型、資料集與論文引用

1. **KataGo & HumanSL (`b18c384nbt-humanv0.ckpt`, Release `v1.15.0`)**:
   - Wu, D. J., *Accelerating Self-Play Learning in Go*, arXiv:1902.10565, 2019.
   - Official release: https://github.com/lightvector/KataGo/releases/tag/v1.15.0
2. **MFA-Conformer**:
   - Zhang, Y. et al., *MFA-Conformer: Multi-scale Feature Aggregation Conformer for Automatic Speaker Verification*, Interspeech 2022 (arXiv:2203.15249).
3. **Conformer**:
   - Gulati, A. et al., *Conformer: Convolution-augmented Transformer for Speech Recognition*, Interspeech 2020 (arXiv:2005.08100).
4. **Attentive Statistics Pooling (ASP)**:
   - Okabe, K., Koshinaka, T., Shinoda, K., *Attentive Statistics Pooling for Deep Speaker Embedding*, Interspeech 2018 (arXiv:1803.10963).
5. **Within-Class Covariance Normalization (WCCN)**:
   - Hatch, A. O., Peskin, B., Stolcke, A., *Within-Class Covariance Normalization for SVM-based Speaker Recognition*, Interspeech 2006.
6. **ArcFace**:
   - Deng, J. et al., *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019.
7. **OGS Public Go Game Dataset** (external unsupervised/auxiliary pretraining & ArcFace classes, HD≤1, 29,983 players).
