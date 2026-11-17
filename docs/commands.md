# 指令速查

在 repo 根目錄、`gowho` 環境下執行，Windows 與 Linux 相同。第一次安裝見 [README](../README.md#快速開始)。

```bash
python -m gowho.cli <指令> --config <yaml> [--set key=value ...]
```

- 跑實驗用 `--set` 臨時改設定，**不要改 config 檔**
- `--set run.name=<名稱>`：log 與 checkpoint 都寫到 `runs/<名稱>/`，避免互相覆蓋

## 資料（一次性）

```bash
tar -xf <archive>.tar.xz -C data/raw --exclude "._*"                     # 解壓
python -m gowho.cli build-dataset --config configs/data.yaml             # 打包 → data/processed/train/
python -m gowho.cli make-splits   --config configs/local_eval.yaml       # 切分 → data/interim/splits_v2.csv
python -m gowho.cli make-eval     --config configs/local_eval.yaml       # 評分集 → data/interim/v2/eval_v2/
```

val、test 各 600 位候選人（50 位重度 + 550 位一般玩家，見 [data.md](data.md#切分)），應看到：

```
train  6807 players (85.0%),  869851 games (87.0%),   0 candidates (0 heavy)
val     600 players ( 7.5%),   62758 games ( 6.3%), 600 candidates (50 heavy)
test    600 players ( 7.5%),   67391 games ( 6.7%), 600 candidates (50 heavy)
```

- 數字對不上代表兩台機器的切分不一致，先不要訓練
- 新切分的訓練要從頭開始，不能 `train.resume` 舊切分的 checkpoint（類別數不同）
- **舊切分訓練的 run（`cnn_10ep`～`handicap_ep20`）不能用新評分集評估**：新候選人大多在它們的 train 裡。
  評估它們要用舊評分集（`data/interim/local_eval*`）；重建舊切分用 `--config configs/local_eval_v1.yaml`

## 評分集

| 評分集 | 模擬 | 指令 |
|---|---|---|
| **v2 big** | 新增測試集，2,000 題 | `make-eval --config configs/local_eval.yaml --set eval.questions_per_size=500 --set eval.out_dir=data/interim/v2/eval_v2_big` |
| v2（預設） | 新增測試集，400 題 | `make-eval --config configs/local_eval.yaml` |
| old | 原測試集，50 選 1 | `make-eval --config configs/eval_old.yaml` |

指令前面都要加 `python -m gowho.cli`。評估時用 `--set eval.out_dir=<目錄>` 指定評分集。

`eval.max_handicap: 1`（預設）把 HD ≥ 2 的讓子棋排除在評分集外：官方兩份考卷都沒有這類棋，而且它們的黑白標記是反的（見 [analysis.md](analysis.md) 第 3 節）。
排除後盤數不夠的候選人會從候選庫拿掉並印出 warning：v2 的 val 剩 588 位、test 剩 594 位，old 各剩 49 位。

```bash
python scripts/check_official.py      # 官方測試包的統計、重複棋譜檢查，並和 v2 評分集並排比較
```

舊切分的評分集（g100、g30、g10…big）用 `configs/local_eval_v1.yaml` 與 `local_eval_g*.yaml` 產生，指令見 git 歷史（`git show 53f3714:docs/commands.md`）。

## n-gram（純 CPU，約 7 秒）

```bash
python -m gowho.cli ngram     --config configs/ngram.yaml
python -m gowho.cli rank-eval --config configs/ngram.yaml   # 同棋力玩家互相比
```

| 設定 | 預設 | 說明 |
|---|---|---|
| `ngram.n_opening` | `30` | 只取前幾手 |
| `ngram.csls` | `false` | CSLS 重新計分（`csls_k` 預設 10） |
| `ngram.query_aggregation` | `mean` | `mean`、`score_mean`、`vote` |
| `ensemble.ngram_scores_path` | — | 存分數給 CNN 融合用（`.npz`） |

## CNN 訓練

```bash
python -m gowho.cli train --config configs/smoke.yaml                                  # CPU 快速檢查
python -m gowho.cli train --config configs/baseline_cnn.yaml --set run.name=<名稱>     # 正式訓練
python -m gowho.cli train --config configs/baseline_cnn.yaml --set run.name=speed --set train.max_steps=200   # 量速度
```

續跑（權重、優化器、步數都會還原）：

```bash
python -m gowho.cli train --config configs/baseline_cnn.yaml --set run.name=<新名稱> \
    --set train.resume=runs/<舊名稱>/final.pt --set train.epochs=2 --set train.schedule_epochs=10
```

| 設定 | 預設 | 說明 |
|---|---|---|
| `train.epochs` | `1` | 這次跑幾個 epoch；長跑用它切，不要用 `max_steps` |
| `train.schedule_epochs` | — | 分段續跑時設成總 epoch 數，學習率才是一條連續曲線 |
| `train.lr_schedule` | `cosine` | `none`：warmup 後維持定值 |
| `train.batch_size` | `24` | 3070 Ti 8 GB 可用 |
| `model.board_projection` | `flatten` | CNN 特徵圖 → 每手向量：`bottleneck`（1x1 卷積壓到 16 通道再攤平）、`landing_point`（落子點特徵 + 全盤池化，加落子點位置編碼） |
| `model.global_pool` | `mean_max` | `landing_point` 用的全盤池化：`mean`、`attention`（4 張權重圖）、`coarse`（5x5） |
| `features.situation` | `none` | 加在現有通道後的局勢通道：`captures`（雙方提子數）、`captures_influence`（再加雙方勢力圖） |

這三個設定都存進 checkpoint，評估時照 checkpoint 走；舊 checkpoint 沒有這些欄位，就當預設值載入。
各實驗一個設定檔，只改一項，輸出到 `runs/<設定檔名>/`：

```bash
python -m gowho.cli train --config configs/landing_point.yaml        # 也有 bottleneck.yaml、situation_captures.yaml
```

## CNN 評估

```bash
python -m gowho.cli cnn-eval --config configs/baseline_cnn.yaml --set run.name=<名稱>          # 評估 final.pt
python -m gowho.cli cnn-eval --config configs/baseline_cnn.yaml --set train.checkpoint=<路徑>   # 指定 checkpoint
```

| 設定 | 預設 | 說明 |
|---|---|---|
| `eval.ply_samples` | `1` | 每盤抽幾次再平均，時間成正比 |
| `eval.d4_tta` | `false` | 8 向對稱平均，限 `random_d4` 訓練的模型 |
| `eval.rank_filter` | `false` | 依預測段位過濾候選人（`rank_tolerance` 預設 1） |

融合 n-gram（兩邊的 `eval.out_dir`、`eval.run_on` 必須一致，否則會報錯）：

```bash
python -m gowho.cli ngram    --config configs/ngram.yaml        --set ensemble.ngram_scores_path=runs/ngram.npz
python -m gowho.cli cnn-eval --config configs/baseline_cnn.yaml --set run.name=<名稱> \
    --set ensemble.ngram_scores_path=runs/ngram.npz --set ensemble.ngram_weight=0.1 --set ensemble.cnn_weight=0.9
```

## 序列模型（moveseq）

每一手一個 token 的 Transformer，不經過盤面 CNN，說明見 [model_overview.md](model_overview.md#序列模型)。全部資料放在 GPU 上，不用 DataLoader。

```bash
python -m gowho.cli moveseq-train --config configs/moveseq.yaml --set run.name=<名稱>                    # 12 epoch，3070 Ti 約 3 小時
python -m gowho.cli moveseq-train --config configs/moveseq.yaml --set run.name=<名稱> --set train.epochs=5   # 75 分鐘的快速對照
python -m gowho.cli moveseq-eval  --config configs/moveseq.yaml --set run.name=<名稱>                    # 評估 final.pt（預設 v2 big）
# 原型對齊微調：從已訓練好的模型接 1 epoch，固定學習率 1e-4
python -m gowho.cli moveseq-train --config configs/moveseq.yaml --set run.name=<名稱> --set seed=<原模型 seed>   --set train.init_checkpoint=runs/<原模型>/final.pt --set train.epochs=1 --set train.learning_rate=0.0001   --set train.warmup_steps=200 --set train.lr_schedule=none --set train.proto.players=32
```

- 第一次訓練會把整個訓練集重播一遍算盤面特徵（約 2～4 分鐘），存到 `data/processed/moveseq_features_v<版本>.npy`，之後直接讀
- 每個 epoch 結束會在 log 印 holdout Top-1 與評分集分數，不需要另外跑 sweep
- `moveseq-eval` 加 `--set eval.scores_path=<路徑>.npz` 會存下分數矩陣，供 ensemble 用

| 設定 | 預設 | 說明 |
|---|---|---|
| `moveseq.exact_features` | `1` | 真實盤面特徵：`0` 不用、`1` 5×5 視窗 + 提子數／氣數／棋串大小／打吃數、`2` 7×7 視窗再加相鄰棋串的氣數與劫 |
| `moveseq.approx_patch` | `true` | 在 GPU 上重建、不處理提子的 7×7 近似盤面 |
| `moveseq.dim`／`layers` | `256`／`6` | 模型寬度與層數 |
| `train.epochs` | `12` | 學習率曲線照這個長度排，不支援續跑 |
| `train.d4` | `false` | 每盤隨機旋轉翻轉；評估時配 `eval.d4_tta` |
| `train.limit_games` | — | 只用隨機抽出的 N 盤（快速檢查用） |
| `train.init_checkpoint` | — | 從這個 checkpoint 的權重開始（模型設定須相同），用於微調 |
| `train.proto.players` | `0` | 原型 loss（GE2E 式）：每批 players 人 × `games_per_player` 盤，每盤對批內各人平均（自己的用 leave-one-out）做 cosine softmax（`temperature`），再加 `arcface_weight` × ArcFace；`0` 為關閉。`sampling: games` 玩家依盤數比例抽、`players` 每位玩家機率相同；`loss_weight: 0` 只保留分組抽樣（純 ArcFace） |
| `eval.shrinkage`／`hubness_weight`／`hubness_k` | `10`／`0.5`／`30` | 同色原型的收縮量與 hubness 懲罰 |
| `train.extra_players` | `0` | 從 `train.extra_store` 加入的外部玩家數（整數，或 `all`），每人多一個 ArcFace 類別；`train.extra_seed` 決定抽哪些人（預設同 `seed`）。只加進訓練，holdout 與評分集不變 |

## 外部棋譜（OGS）

[za3k.com/ogs](https://za3k.com/ogs/) 有 OGS（online-go.com）全站棋譜（2025 版 5,600 萬盤，2013～2025-05），經 OGS 許可轉發、OGS 表示可用於研究；使用時註明出處、不再散布。SGF 帶雙方暱稱，可以當作額外的訓練玩家。依據與判斷規則見 [#39](https://github.com/ShawnChiu/ai-cup-gowho/issues/39)。

```bash
curl -L -C - -o data/external/ogs/sgfs-by-date-2025.tar.gz https://za3k.com/ogs/ogs_games_2013_to_2025-05/sgfs-by-date.tar.gz   # 13 GB，可續傳
python -m gowho.cli build-external --config configs/ogs.yaml                         # → data/processed/ogs/
python -m gowho.cli moveseq-train --config configs/moveseq.yaml --set run.name=<名稱> --set train.extra_players=6807
```

`build-external` 會：

- 來源可以是 `.7z`／`.7z.001`、`.tar`／`.tar.gz`（串流讀一次，標籤是年份資料夾）或散的 `.sgf`
- 只留 19 路、`HA` ≤ 1、黑先、沒有擺子、≥ 100 手的棋（遇到 pass 就截斷）；非 19 路的棋只計數、不進記憶體；完全相同的棋只算一次
- 用前 60 手比對比賽資料：和**官方考卷**或 **val、test split** 重複的棋，雙方暱稱整個丟掉；和 **train split** 重複的，丟掉比賽那一方的暱稱（已經是類別），並記下對應的 `player_idx`
- 暱稱符合 `external.exclude_names`（不分大小寫的 regex，例如 bot）就丟掉；有 `external.min_rank` 時，玩家各盤段位的中位數要達到門檻（`-5` = 5 級，`1` = 1 段）
- 暱稱有亂碼（`?`、U+FFFD）時要留下 ≥ 2 個正常字，空名稱丟掉；≥ 20 盤才算一位玩家，每人最多隨機留 300 盤

輸出在 `external.out_dir`：store 本體（格式同 `data/processed/train`，`player_id` 是 `<id_prefix>:<暱稱>`、`rank` 是原始段位字串、多一欄 `date`）、`report.json`（各步驟盤數、重複數、`HD` 對 `HA` 與段位對照表）、`matched_names.csv`（被丟掉的暱稱與原因）。**`matches.official_test_games` 不是 0 就先停下來查原因，再決定要不要訓練。**

| 設定 | 預設 | 說明 |
|---|---|---|
| `external.sources` | — | 放壓縮檔或 `.sgf` 的資料夾或單一檔案 |
| `external.tests_dir` | `data/raw_tests_20261108_extract/tests` | 官方考卷；必填，`null` 會跳過檢查（只給測試用） |
| `external.sevenzip` | `7z` | 讀 `.7z` 用的 7-Zip 執行檔 |
| `external.id_prefix` | `fox` | `player_id` 前綴 |
| `external.exclude_names`／`min_rank` | `null`／`null` | 排除的暱稱 regex、段位中位數下限 |
| `external.min_games`／`max_games_per_player`／`max_players` | `20`／`300`／`null` | 玩家門檻、每人上限、玩家數上限（隨機抽，`external.seed`） |
| `external.match_moves` | `60` | 用前幾手比對比賽資料 |

## Ensemble 與提交檔（純 CPU）

把已存好的 embedding（`G`、`Q`、`owner`…）或分數矩陣（`moveseq-eval` 的 `scores_path`）混成一份排名。
流程：每個成員走同色原型 + hubness 算分 → CNN 依群組加權平均 → 序列模型平均後以全矩陣 z-score 混入、縮回 CNN 的標準差 → Sinkhorn（每位候選人最多被分到一題）→ Top-5。

```bash
python -m gowho.cli ensemble-eval   --config configs/ensemble.yaml    # 模擬集：全集 greedy 與 40 組一人一題 + Sinkhorn
python -m gowho.cli ensemble-submit --config configs/ensemble.yaml --set ensemble.submit.out=runs/submissions/<檔名>.csv
```

- 檔名裡的 `{set}` 代入題組：`ensemble-eval` 用 `ensemble.eval.set`（預設 `local`），`ensemble-submit` 依序用 `ensemble.submit.sets`（`pub2`、`priv2`）
- `in_eval: false` 的 CNN 群組（舊切分模型，看過 v2 評分集的玩家）只用在提交檔，模擬集分數不含它
- 提交檔從 `ensemble.submit.base` 複製，只覆寫設定的題組；第一輪測試題照舊
- 換成員用 `--set`，含 `{set}` 的路徑要加引號（否則 YAML 當成 dict），例如 `--set "ensemble.seq_files=['runs/seq_proto/emb/seq/seq_e_{set}.npz', runs/moveseq_s1/scores_v2big.npz]"`
- 序列模型在正式題（`pub2`、`priv2`）與模擬集的 embedding：`python scripts/moveseq_embed.py --checkpoint runs/<run>/final.pt --name <run> --sets local pub2 priv2 --out runs/b7_seq/emb`（embed 設定與 `moveseq-eval` 相同）
- 重排器分數：`ensemble.rerank.file`（`rerank-score` 存的分數檔，前 K 名以外是 NaN）、`ensemble.rerank.weight`（a）；有限值做全矩陣 z-score，缺的補該題最小 z，加權後縮回原本的標準差
- 兩格 Sinkhorn：`ensemble.sinkhorn_second_slot`（λ）設了之後，每位候選人可以再接一題，第二格 logit 扣 λ（以 分數/溫度 為單位）；不設就是一格
- `configs/ensemble_b64.yaml` 是 2026-11-20 的最佳（autopilot B64）：序列 x30k＋hd1_enr、重排 a=0.25、兩格 Sinkhorn t=0.03 λ=5，v2 big val 一人一題 0.8281、test 0.8182，提交檔 `20261120_v2_ens5w30_seqx30khd1enrw70_rerank025_twoslot003l5.csv`（`ensemble-submit` 重產逐格相同）。模擬集要換成模擬集的分數檔：
  `python -m gowho.cli ensemble-eval --config configs/ensemble_b64.yaml --set "ensemble.seq_files=[runs/moveseq_ogs30k/scores_v2big.npz, runs/b57_hd1_val_s300/scores_v2big.npz]" --set ensemble.rerank.file=runs/rerank_full_ogs/rerank_val.npz`
- `configs/ensemble.yaml` 是 11/16 的最佳：序列成員為 `moveseq_s1`、`moveseq_s2` 平均、`seq_weight` 0.7，v2 big val 一人一題 0.7697、全集 greedy 0.7533，v2 big test 一人一題 0.7459，提交檔 `20261116_v2_ens5w30_seqs1s2w70_sinkhorn005.csv`（Public 尚未回報）
- 上一版 `seq_weight` 0.5：val 0.7593、全集 greedy 0.7426，test 0.7375，提交檔 `20261116_v2_ens5w50_seqs1s2w50_sinkhorn005.csv`
- 前一版（Public 0.8460）是序列成員換成 `runs/seq_proto/emb/seq/seq_e_{set}.npz`：val 0.7484、全集 greedy 0.7263，提交檔與 `20261115_v2_ens5w50_seqe50_sinkhorn005.csv` 逐格相同

## 打分實驗台（CPU 可跑）

先把評分集每盤棋的向量算一次存起來，之後每試一種打分方式只要幾秒：

```bash
# 1. 算向量（每盤保留 4 組抽樣；--stratified 讓 4 組手數不重複、幾乎涵蓋整盤）
python scripts/cache_embeddings.py --checkpoint runs/<名稱>/checkpoints/<檔名>.pt \
    --eval-dir data/interim/v2/eval_v2_big --draws 4 --stratified \
    --out data/interim/v2/cache/<名稱>_val.npz
#    先用 --limit-candidates 60 試跑、看每秒幾盤，再跑全部

# 2. 打分：印出官方分數、Top-1／Top-5，以及「執色 × 題目盤數」的分數表
python scripts/score_lab.py --cache data/interim/v2/cache/<名稱>_val.npz

# 掃一個參數，並列出每種題目盤數的最佳值
python scripts/score_lab.py --cache <檔>.npz --sweep shrinkage=0,2,5,10,20,40
python scripts/score_lab.py --cache <檔>.npz --pool softmax_mean --sweep temperature=0.02,0.05,0.1,0.2

# 每種題目盤數用不同參數
python scripts/score_lab.py --cache <檔>.npz --shrinkage 1=5,2=10,3=10,5=20 --hub-weight 1=0.75,2=0.5,3=0.5,5=0.25

# 多個 checkpoint 集成：同一份評分集的多個快取，分數標準化後平均
python scripts/score_lab.py --cache ep16.npz ep18.npz ep20.npz

# CSLS、k-reciprocal 重排
python scripts/score_lab.py --cache <檔>.npz --sweep csls_k=0,5,10,20
python scripts/score_lab.py --cache <檔>.npz --sweep krecip_k=0,3,5,10

# WCCN／LDA：先用訓練集玩家算背景向量（不是評分集、不是官方候選人）
python scripts/background_embeddings.py --checkpoint <檔名>.pt --players 300 --games 10 \
    --out data/interim/v2/cache/background_<名稱>.npz
python scripts/score_lab.py --cache <檔>.npz --background data/interim/v2/cache/background_<名稱>.npz --backend wccn
python scripts/score_lab.py --cache <檔>.npz --background <背景>.npz --backend lda --lda-dims 128
```

每次執行最後一行會印出 `predict_official.py --rule2 …`：把它原樣貼到提交指令，提交時用的就是實驗台量到的同一套規則。

| 選項 | 預設 | 說明 |
|---|---|---|
| `--method` | `colour` | `colour` 同色 prototype（目前提交用）、`mean` 不分色、`pairwise` 逐盤比對取最像的 `--pairwise-k` 盤、`probe` 在候選庫向量上訓練 logistic regression |
| `--pool` | `mean` | 題目的幾盤怎麼合併：`mean` 平均 cosine；`softmax_mean` 每盤先轉成 softmax 機率再平均（`--temperature`），有把握的那盤影響較大；`z_mean` 每盤先標準化再平均。註：把每盤的 log 機率相加，排序和 `mean` 完全相同，所以不提供 |
| `--shrinkage` | `10` | 同色 prototype 往全部平均拉的力道 |
| `--hub-weight`、`--hub-k` | `0.5`、`30` | gallery hubness 懲罰 |
| `--znorm` | 關 | 每題的分數先減平均、除標準差 |
| `--hd-weight`、`--hd-strength` | `0`、`2` | 讓先率先驗 |
| `--draws` | 全部 | 只用前幾組抽樣，可以掃 `--sweep draws=1,2,3,4` |
| `--csls-k` | `0`（關） | CSLS：扣掉每位候選人和最像的 k 題的平均相似度 |
| `--krecip-k`、`--krecip-weight` | `0`（關）、`0.5` | k-reciprocal：候選人在題目前 k 名、題目也在候選人前幾名時加分 |
| `--backend`、`--background`、`--lda-dims` | `none`、—、`128` | WCCN／LDA 先轉換所有向量；需要 `background_embeddings.py` 的輸出 |

CSLS 和 k-reciprocal 會參考同一份檔案裡的其他題目，所以 Public、Private 一定分開算（`predict_official.py` 本來就分開）。

數字選項都可以寫一個值，或 `1=…,2=…,3=…,5=…` 每種題目盤數各一個。**在 val 上調、最後在 test 上確認一次**：「每種盤數的最佳值」是在同一批題目上挑的，會偏樂觀。

## 掃描腳本

```bash
# 每個 epoch × 評分集 × 查詢盤數的 loss 與準確率 → CSV（預設 v2 big；多個評分集時，其餘必須是最大 gallery 的前綴）
python scripts/epoch_sweep.py --run runs/<名稱>

# 用提交規則打分（--rule 單獨＝隊友的同色 prototype＋hub；後面可接 score_lab 的參數）
# 每個 epoch 會印「執色 × 題目盤數」官方分數表，並另存 epoch_sweep_val_colour.csv
python scripts/epoch_sweep.py --run runs/<名稱> --rule --ply-samples 4 --stratified

# 把 sweep CSV 畫成 loss／Top-1 曲線，可放多個 run 比較（怎麼看見 results.md）
python scripts/plot_sweep.py runs/<名稱>/epoch_sweep_val.csv --out runs/<名稱>/sweep.png

# 多個 run 資料夾並排比較：train.log 的訓練／驗證 loss、sweep*.csv 的 *_big Top-1 錯誤率、attention.csv 的 lift
python scripts/plot_runs.py runs/<a> runs/<b> runs/<c> --out runs/compare.png

# 融合權重 × 評分集 × 查詢盤數 → CSV
python scripts/fusion_sweep.py --checkpoint runs/<名稱>/checkpoints/<檔名>.pt --weights 0 0.1 0.2 0.3
```

兩個腳本都有 `--split`、`--batch-size`、`--ply-samples`、`--seed`、`--out`。
`epoch_sweep.py` 不加 `--rule` 時用平均 prototype 的 cosine（和以前一樣）；loss 欄位永遠用平均 prototype 算，換規則也能互相比較。

## 提交：新增測試集用實驗台的規則

```bash
python scripts/predict_official.py --checkpoint <檔名>.pt --tests-dir <官方 tests 資料夾> \
    --ngram-weight 0.2 --hd-prior-weight 0.05 --hungarian \
    --ngram-weight2 0 --hd-prior-weight2 0 --ply-samples2 4 \
    --rule2 krecip_k=5 shrinkage=1=5,2=10,3=10,5=20 \
    --stratified2 --extra-checkpoints2 <另一個 epoch>.pt \
    --out runs/submissions/submission_rule.csv
```

| 選項 | 說明 |
|---|---|
| `--rule2 …` | 新增測試集改用 `gowho.scoring` 規則打分；只寫 `--rule2` 就是隊友現在的規則（同色 shrinkage 10、hub 0.5），結果和 `--colour-shrinkage2 10 --hub-weight2 0.5` 相同。不能和那兩個選項同時用 |
| `--stratified2` | 每盤的幾組抽樣手數不重複 |
| `--extra-checkpoints2` | 多個 checkpoint 的分數標準化後平均 |
| `--background2` | 規則有 `backend=wccn/lda` 時，每個 checkpoint 一份背景向量（順序相同） |

不加這些選項時輸出和以前逐位元組相同；原測試集完全不受影響。

## 權重平均（SWA）

```bash
python scripts/average_checkpoints.py runs/handicap_split2/checkpoints/step_00651636.pt \
    runs/handicap_split2/checkpoints/step_00687838.pt runs/handicap_split2/checkpoints/step_00724040.pt \
    --out runs/handicap_split2/avg_ep18_20.pt
```

同一個 run 後段的 checkpoint 權重平均成一個模型，推論成本和單一模型一樣。BatchNorm 統計量也是直接平均（近似），用前先和原本的 checkpoint 比一次。

## KataGo 測速

```bash
python scripts/katago_speed.py --katago C:/katago/katago.exe --model C:/katago/<網路>.bin.gz --games 20 --plies 32
```

只跑 policy（`maxVisits=1`），印出每秒幾個局面，並換算訓練集、官方測試、模擬評分集各要幾小時；`--out` 另存每手「實際著手的 policy 機率與排名」。
KataGo 執行檔（Eigen 是 CPU 版）從 GitHub releases 下載，網路從 katagotraining.org 下載，CPU 上用小網路（b10／b15）快很多。HD ≥ 2 的棋略過。

## 黑白棋取樣對照

候選庫與題目只有黑棋，訓練資料黑白各半。三組只改「用哪些棋」，模型都用 [color_v2.yaml](../configs/color_v2.yaml)（`landing_point` + `captures`）：

```bash
python -m gowho.cli train --config configs/color_v2.yaml --set run.name=color2_both       --set train.epochs=10
python -m gowho.cli train --config configs/color_v2.yaml --set run.name=color2_white_late --set train.epochs=10     --set features.white_opening_fraction=0 --set features.white_opening_moves=30
python -m gowho.cli train --config configs/color_v2.yaml --set run.name=color2_black      --set train.epochs=10 --set train.colors=black
```

| 設定 | 預設 | 說明 |
|---|---|---|
| `train.colors` | `both` | `black`：只用黑棋，約 31 萬盤，每個 epoch 步數只有一半（給 2 倍 epoch 步數才相近） |
| `train.sampling` | `game` | 每位玩家在一個 epoch 占的份量：`game` 正比盤數、`sqrt` 正比 √盤數、`player` 每人相同；每個 epoch 步數不變 |
| `train.schedule_restart` | `false` | `true`：resume 後學習率重新 warmup 再 cosine（微調用），不接原本的曲線 |
| `features.white_opening_fraction` | `null` | 白棋的開局取樣比例；`null` 跟黑棋相同，`0` 完全不抽開局 |
| `features.white_opening_moves` | `null` | 白棋開局到第幾手（棋盤手數）；`null` 跟 `opening_moves`（60）相同 |
| `train.max_handicap` | `null` | 設成 `1` 排除 HD ≥ 2 的讓子棋（黑白標記相反，見 [analysis.md](analysis.md) 第 3 節） |

## 訓練曲線（自動）

訓練時每個 epoch 結束、以及訓練結束時，會在最終 checkpoint 旁邊（用 `run.name` 時是 `runs/<名稱>/`）更新兩個檔：

- `train_curves.png`：訓練 loss（有模擬考試 loss 時另畫一條）、holdout loss、holdout Top-1、學習率，epoch 交界畫淡線
- `train_history.csv`：同樣的數字，訓練 loss 是每 `log_every` 步的平均

| 設定 | 預設 | 說明 |
|---|---|---|
| `train.plot_every_epochs` | `1` | 每幾個 epoch 重畫一次；`0` 關閉 |
| `train.plot_dir` | checkpoint 所在資料夾 | 圖和 CSV 寫到哪 |

續跑時若寫進同一個資料夾，會接著原本的 CSV 畫成一條連續曲線。畫圖失敗只會記 warning，不會中斷訓練。
holdout 是訓練玩家的其他棋，**不能拿來挑 checkpoint**，挑 checkpoint 仍用 `scripts/epoch_sweep.py`。

## 下一輪訓練的設定檔

```bash
# 模擬考試式微調：每個 batch 4 位玩家 × (5 盤 gallery + 1～3 盤題目)，題目要認出自己的 prototype
python -m gowho.cli train --config configs/episode.yaml \
    --set train.resume=runs/handicap_split2/checkpoints/step_XXXXXXXX.pt

# 白棋只有 1/4 從開局抽（黑棋不變），可從頭訓練或從 handicap checkpoint 微調
python -m gowho.cli train --config configs/white_midgame.yaml
```

兩個設定檔都已設 `train.max_handicap: 1`。

| 設定 | 預設 | 說明 |
|---|---|---|
| `train.episode.players` | — | 每個 batch 幾位玩家；設了就啟用模擬考試式 batch |
| `train.episode.support` | — | 每位玩家幾盤當 gallery |
| `train.episode.query_sizes` | `[1, 2, 3]` | 題目盤數，每個 batch 抽一個 |
| `train.episode.weight` | `1.0` | 模擬考試 loss 的權重 |
| `train.episode.arcface_weight` | `1.0` | ArcFace loss 的權重（設 0 只用模擬考試 loss） |
| `train.episode.batches_per_epoch` | 自動 | 預設讓一個 epoch 看過的盤數和一般訓練差不多 |
| `train.episode.colour_shrinkage` | `null` | 設數字就改用同色 prototype（和提交規則相同），題目每盤只和同色 prototype 比；`null` 是原本不分色 |
| `train.episode.align_weight` | `0` | 拉近同一玩家黑棋、白棋 prototype 的 loss 權重；可試 `0.1` 搭配 `colour_shrinkage: 10` |

一個 batch 最多 `players × (support + 最大題目盤數)` 盤（預設 32），比一般訓練的 24 盤多；記憶體不夠就調低 `players`。

兩個 `white_*` 都存進 checkpoint。評分集全是黑棋，三組評估時抽法相同，可以直接比。

訓練完各跑 sweep，再看 attention 落在哪些手數：

```bash
python -m gowho.cli attention-stats --config configs/color_v2.yaml --set run.name=color2_both   # → runs/<名稱>/attention.csv
```

`attention-stats` 從 val 玩家黑白各抽 1,000 盤（`attention.games_per_color`），把每層 attention 依實際手數分段（`attention.ply_bins`，預設 `[0, 30, 60, 100, 150, 200, 250]`）。
看 `lift`（attention 比例 ÷ token 比例），大於 1 代表比抽到的份量更受重視；三組之間比**黑棋**那幾列。

## 其他

```bash
python -m gowho.cli ngram --config configs/ngram.yaml --set eval.run_on=test   # test split，留到最後
bash scripts/sync_to_trainer.sh user@gpu-box [遠端路徑]                          # 資料同步到訓練機
pytest                                                                         # 測試，不碰 data/
ruff check --fix src tests && black src tests                                  # lint、格式化
```
