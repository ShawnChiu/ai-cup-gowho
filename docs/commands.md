# 指令速查

在 repo 根目錄、`gowho` 環境下執行，Windows 與 Linux 相同。第一次安裝見 [README](../README.md#快速開始)。

這份文件負責指令、設定鍵與預設值。方法原理見 [model_overview.md](model_overview.md)，資料與評分集見 [data.md](data.md)，最後一次上傳用的參數值與權重見 [final_submission.md](final_submission.md)。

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

`eval.max_handicap: 1`（預設）把 HD ≥ 2 的讓子棋排除在評分集外：官方兩份考卷都沒有這類棋，而且它們的黑白標記是反的（見 [data.md](data.md#讓子棋hd--2要注意)）。例外：**v2 big** 是 11-13 建的，早於這個設定（11-15，`9a560fe`），所以含讓子棋（val 181 題、test 150 題，各 2,000 題中至少含一盤 HD ≥ 2）；要和官方題型一致，得用現在的預設重建。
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
# 下一手預訓練（因果遮罩，最多 4 小時，每小時存一次，增益 < 0.005 提早停），再從它起訓身分模型（身分頭重新初始化）
python -m gowho.cli moveseq-train --config configs/moveseq.yaml --set run.name=moveseq_nextmove_pre --set train.objective=nextmove   --set train.epochs=7 --set train.max_hours=4 --set train.checkpoint_hours=1 --set train.min_hourly_gain=0.005   --set train.checkpoint=runs/moveseq_nextmove_pre/final.pt --set train.checkpoint_dir=runs/moveseq_nextmove_pre/checkpoints
python -m gowho.cli moveseq-train --config configs/moveseq.yaml --set run.name=<名稱> --set train.learning_rate=0.00025   --set train.init_checkpoint=runs/moveseq_nextmove_pre/final.pt --set train.init_skip_head=true
# 凍結預訓練編碼器、只訓下一手頭（B84），再用它當老師加權池化訓身分模型（B90，x30k 資料）
python -m gowho.cli moveseq-train --config configs/moveseq.yaml --set seed=8 --set train.extra_store=data/processed/ogs --set train.extra_players=all --set train.extra_games_per_epoch=874297 --set train.feature_cache=data/processed/moveseq_features_x30k.npy --set run.name=b84_nexthead --set train.objective=nextmove   --set train.init_checkpoint=runs/moveseq_nextmove_pre/final.pt --set train.freeze_encoder=true --set train.learning_rate=0.001   --set train.warmup_steps=200 --set train.epochs=1 --set train.max_hours=0.6 --set train.checkpoint_hours=10   --set train.checkpoint=runs/b84_head/nexthead/final.pt --set train.checkpoint_dir=runs/b84_head/nexthead/checkpoints
python -m gowho.cli moveseq-train --config configs/moveseq.yaml --set seed=8 --set train.extra_store=data/processed/ogs --set train.extra_players=all --set train.extra_games_per_epoch=874297 --set train.feature_cache=data/processed/moveseq_features_x30k.npy --set run.name=moveseq_b90_wpool --set train.learning_rate=0.00025   --set train.init_checkpoint=runs/moveseq_nextmove_pre/final.pt --set train.checkpoint=runs/moveseq_b90_wpool/final.pt   --set train.pool_weight_teacher=runs/b84_head/nexthead/final.pt --set train.pool_gamma=1.0
```

- 第一次訓練會把整個訓練集重播一遍算盤面特徵（約 2～4 分鐘），存到 `data/processed/moveseq_features_v<版本>.npy`，之後直接讀
- 每個 epoch 結束會在 log 印 holdout Top-1 與評分集分數，不需要另外跑 sweep
- `moveseq-eval` 加 `--set eval.scores_path=<路徑>.npz` 會存下分數矩陣，供 ensemble 用
- `moveseq-eval` 加 `--set eval.embeddings_path=<路徑>.npz` 另外存逐盤 embedding（gallery 與題目盤，含擁有者、執色、題號），供 `ensemble.local_rerank` 用；檔案另含每盤是否讓先（`gal_hd1`、`q_hd1`）
- 再加 `--set eval.opponent_embeddings=true` 會把每盤對手那一方（同一盤換執色）的 embedding 一併存成 `opp_gal`、`opp_q`，供 `ensemble.rank_prior` 用；要同時設 `eval.embeddings_path`

| 設定 | 預設 | 說明 |
|---|---|---|
| `moveseq.exact_features` | `1` | 真實盤面特徵：`0` 不用、`1` 5×5 視窗 + 提子數／氣數／棋串大小／打吃數、`2` 7×7 視窗再加相鄰棋串的氣數與劫 |
| `moveseq.approx_patch` | `true` | 在 GPU 上重建、不處理提子的 7×7 近似盤面 |
| `moveseq.dim`／`layers` | `256`／`6` | 模型寬度與層數 |
| `train.epochs` | `12` | 學習率曲線照這個長度排，不支援續跑 |
| `train.d4` | `false` | 每盤隨機旋轉翻轉；評估時配 `eval.d4_tta` |
| `train.limit_games` | — | 只用隨機抽出的 N 盤（快速檢查用） |
| `train.init_checkpoint` | — | 從這個 checkpoint 的權重開始（模型設定須相同），用於微調 |
| `train.init_skip_head` | `false` | 載入 `train.init_checkpoint` 時略過身分頭（`identity_head.*`）、重新初始化，用於從玩家數不同的 checkpoint（例如下一手預訓練）起訓；身分頭以外有鍵對不上仍會報錯 |
| `train.init_next_head` | — | 只在 `nextmove` 有效：下一手頭（`next_head`）從這個 checkpoint 起訓；`nextmove` 的 checkpoint 都會存 `next_head` |
| `train.freeze_encoder` | `false` | 只在 `nextmove` 有效：編碼器凍結（eval 模式、dropout 關），只訓下一手頭；用來幫已訓好的預訓練編碼器補一個頭而不改它的輸出 |
| `train.pool_weight_teacher` | — | 只在 `arcface` 有效：凍結的下一手 checkpoint（要有 `next_head`）當老師，ArcFace embedding 對本人每手以 (1 − p_t)^γ 加權平均，p_t 是老師給實際那手的機率；checkpoint 記住老師，評分與預測自動用同樣的加權 |
| `train.pool_gamma` | `1.0` | 上一列的 γ |
| `train.objective` | `arcface` | `nextmove`：不訓練身分，改用因果遮罩預測每一手的下一手（預訓練用）；不能和 `train.proto`、`train.d4`、`train.ema_decay`、`train.enroll` 一起用 |
| `train.max_hours`／`checkpoint_hours`／`min_hourly_gain` | —／`1`／— | 只在 `nextmove` 有效：最多訓練幾小時；每隔幾小時在 holdout 量一次下一手 Top-1 並存 `train.checkpoint_dir/hour_NN.pt`；比上一次增益小於 `min_hourly_gain` 就提早停 |
| `train.proto.players` | `0` | 原型 loss（GE2E 式）：每批 players 人 × `games_per_player` 盤，每盤對批內各人平均（自己的用 leave-one-out）做 cosine softmax（`temperature`），再加 `arcface_weight` × ArcFace；`0` 為關閉。`sampling: games` 玩家依盤數比例抽、`players` 每位玩家機率相同；`loss_weight: 0` 只保留分組抽樣（純 ArcFace） |
| `eval.shrinkage`／`hubness_weight`／`hubness_k` | `10`／`0.5`／`30` | 同色原型的收縮量與 hubness 懲罰 |
| `train.extra_players` | `0` | 從 `train.extra_store` 加入的外部玩家數（整數，或 `all`），每人多一個 ArcFace 類別；`train.extra_seed` 決定抽哪些人（預設同 `seed`）。只加進訓練，holdout 與評分集不變 |
| `train.extra_games_per_epoch` | — | 外部玩家每個 epoch 只重抽這麼多盤，大 store 也維持固定步數與記憶體；要配 `train.feature_cache` |
| `train.player_splits` | `[train]` | 哪些切分的玩家拿來訓練。加 `val`、`test` 會把這些玩家用掉，之後不能再用該切分的評分集評這個模型（B14b 用 `[train,val,test]` 全員重訓） |
| `train.resume_dir` | — | 每個 epoch 結束（最後一個除外）把模型、optimizer、scheduler、EMA、亂數狀態寫到 `<resume_dir>/resume.pt`（先寫暫存檔再換名）；同一個指令重跑時從最後存的 epoch 接著訓練，和不中斷的結果逐位相同（CPU 測試）。總步數不同就報錯。不支援 `nextmove` 與 `train.proto`。用途：主機當機時只損失一個 epoch |
| `train.feature_cache` | — | 真實盤面特徵的快取檔路徑（檔名會加上特徵版本） |
| `train.max_handicap` | — | 設成 `1` 排除 HD ≥ 2 的讓子棋 |
| `train.enroll` | — | 候選池 CSV（格式同評分集的 `candidates.csv`）：從 `train.init_checkpoint` 開始，把每位候選人加成一個 ArcFace 類別，微調 `train.steps` 步。微調過的模型只能回答同一個候選池 |

## 對手錨定段位先驗（rank-prior）

用序列模型的 ArcFace 頭認出訓練棋對手那一方是哪位訓練玩家，對手的段位檔是已知標籤；統計「本人段位 − 對手段位」在互先、讓先執黑、讓先執白三種棋裡的分布（配對核），存成 `ensemble.rank_prior.model` 讀的檔。說明見 [model_overview.md](model_overview.md#推論)。

```bash
python -m gowho.cli rank-prior --config configs/rank_prior.yaml                                                     # 從頭算：對所有選到的盤重算對手 embedding
python -m gowho.cli rank-prior --config configs/rank_prior.yaml --set rank_prior.heads=runs/b120_opplabel/heads.npz   # 讀已存的頭輸出，只重算配對核
```

| 設定 | 預設 | 說明 |
|---|---|---|
| `rank_prior.encoder` | — | 序列模型 checkpoint（目前用 B63c） |
| `rank_prior.class_splits` | `[train]` | 身分頭前面依 `player_idx` 排的類別屬於哪些切分；只用這些玩家的 HD ≤ 1 棋 |
| `seed`／`train.val_games` | `8`／`2048` | 要和編碼器訓練時相同，才會排除它的 holdout 盤 |
| `rank_prior.min_confidence` | `0.9` | 對手的頭 softmax 最大值 ≥ 這個值才算進配對核 |
| `rank_prior.pseudo_count` | `1.0` | 配對核每格加的虛擬次數 |
| `rank_prior.heads` | — | 讀已存的頭輸出（`a_opp`、`a_opp_rows`，`rank-prior` 輸出檔本身也有），必須涵蓋所有選到的盤 |
| `rank_prior.limit_games` | — | 只隨機取 N 盤（快速檢查用） |
| `rank_prior.device`／`batch_size` | `auto`／`512` | 算對手 embedding 的裝置與批次 |
| `rank_prior.out` | `runs/b126_opprank/rank_prior.npz` | 輸出：頭權重、各類別段位、配對核與次數，另存頭輸出 |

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
| `external.id_prefix` | `fox` | `player_id` 前綴；`ogs.yaml` 設成 `ogs` |
| `external.exclude_names`／`min_rank` | `null`／`null` | 排除的暱稱 regex、段位中位數下限 |
| `external.min_games`／`max_games_per_player`／`max_players` | `20`／`300`／`null` | 玩家門檻、每人上限、玩家數上限（隨機抽，`external.seed`） |
| `external.match_moves` | `60` | 用前幾手比對比賽資料 |

## Ensemble 與提交檔（純 CPU）

把已存好的 embedding（`G`、`Q`、`owner`…）或分數矩陣（`moveseq-eval` 的 `scores_path`）混成一份排名。
流程：每個成員走同色原型 + hubness 算分 → CNN 依群組加權平均 → 序列模型平均後以全矩陣 z-score 混入、縮回 CNN 的標準差 → Sinkhorn（每位候選人最多被分到一題）→ Top-5。

```bash
python -m gowho.cli ensemble-eval   --config configs/ensemble.yaml    # 模擬集：全集 greedy 與 40 組一人一題 + Sinkhorn
python -m gowho.cli ensemble-submit --config configs/ensemble.yaml --set ensemble.submit.out=runs/submissions/<檔名>.csv
python scripts/check_submission.py runs/submissions/<檔名>.csv --ref <上次上傳的檔>.csv   # 上傳前檢查（只讀、不用答案）
```

- 檔名裡的 `{set}` 代入題組：`ensemble-eval` 用 `ensemble.eval.set`（預設 `local`），`ensemble-submit` 依序用 `ensemble.submit.sets`（`pub2`、`priv2`）
- `in_eval: false` 的 CNN 群組（舊切分模型，看過 v2 評分集的玩家）只用在提交檔，模擬集分數不含它
- 提交檔從 `ensemble.submit.base` 複製，只覆寫設定的題組；第一輪測試題照舊
- 換成員用 `--set`，含 `{set}` 的路徑要加引號（否則 YAML 當成 dict），例如 `--set "ensemble.seq_files=['runs/seq_proto/emb/seq/seq_e_{set}.npz', runs/moveseq_s1/scores_v2big.npz]"`
- 序列模型在正式題（`pub2`、`priv2`）與模擬集的 embedding：`python scripts/moveseq_embed.py --checkpoint runs/<run>/final.pt --name <run> --sets local pub2 priv2 --out runs/b7_seq/emb`（embed 設定與 `moveseq-eval` 相同）
- 重排器分數：`ensemble.rerank.file`（`rerank-score` 存的分數檔，前 K 名以外是 NaN）、`ensemble.rerank.weight`（a）；有限值做全矩陣 z-score，缺的補該題最小 z，加權後縮回原本的標準差
- 多個重排項：`ensemble.rerank` 也可以是清單，每項 `{file 或 files, weight}`，依序套用（每一項都照上面的方式混進去）；`files` 列多個在同一批候選人上打分的重排器，先各自做 z-score 再平均，才混進去（B110）；weight 0 的項略過
- 兩格 Sinkhorn：`ensemble.sinkhorn_second_slot`（λ）設了之後，每位候選人可以再接一題，第二格 logit 扣 λ（以 分數/溫度 為單位）；不設就是一格
- `ensemble.save_scores`：混合後、重排前的分數存到這個路徑（含 `{set}`），給 `rerank-score` 當 `eval.base_scores`
- 前 5 名 LR 重排：`ensemble.local_rerank.weight`（a，`0` 為關閉）、`c`（logistic regression 的 C，預設 0.03）、`embeddings`（`moveseq-eval` 的 `eval.embeddings_path` 檔，可列多個、各自 L2 後並排）。Sinkhorn 之後，每題用前 5 名的 gallery 逐盤訓 5 類 LR，前 5 名內依 z(分數) + a·z(LR 對數機率和) 重排，人選不變；只在 `ensemble-submit` 生效，提交檔要剛好 5 欄
- 段位先驗：`ensemble.rank_prior.model`（`rank-prior` 的輸出）、`embeddings`（`moveseq-eval` 加 `eval.opponent_embeddings=true` 存的檔，含 `{set}`）、`weight`（w，以分數矩陣的標準差為單位，`0` 為關閉）、`alpha`（各盤段位似然相乘前的次方，預設 0.5）。每盤對手的段位分布經配對核推成本人段位的似然，候選人的 gallery 與每題的題目盤各自相乘成段位後驗，在重排器之後、Sinkhorn 之前加上 w·sd·(log Σ P題·P候選 − log Σ P題·π)，π 是池內候選人後驗的平均
- 段位先驗的第二個身分頭：`ensemble.rank_prior.extra_heads` 清單，每項 `{head, embeddings}`：`head` 是序列模型 checkpoint（`.pt`，取 `identity_head` 前面 train 類別）或 `rank-prior` 輸出檔（`.npz`），`embeddings` 是那個模型存的對手 embedding 檔；各頭對 train 類別的 softmax 平均後再依段位加總，配對核與類別段位用 `model` 的
- 對手社群項：`ensemble.rank_prior.community.{weight, heads, min_confidence, threshold}`（weight `0` 或不設為關閉）。`heads` 是訓練棋的頭輸出（`a_opp`、`a_opp_rows`，同 `rank_prior.heads`），頭 softmax ≥ `min_confidence`（預設 0.9）的訓練棋連成對戰圖（對稱、每列除以度數）；題目盤與候選人 gallery 盤各自把認得出的對手（頭 softmax 平均 ≥ `threshold`，預設 0.5）以信心加權投票、沿圖擴散一步、L2 正規化，兩者 cosine 去掉每題平均（認不出對手的題目為 0）再除以標準差，加上 weight·sd·社群項（sd 和段位先驗同一個）。類別是 `splits`（預設 `data/interim/splits_v2.csv`）`class_splits`（預設 `[train]`）的玩家依 `player_idx` 排序，`store_dir` 預設 `data/processed/train`；只用訓練資料
- 段位項的全員身分頭（B137）：`ensemble.rank_prior.wide_head.{head, embeddings, weight, store_dir}`（weight `0` 或不設為關閉）。`head` 的身分頭涵蓋 `store_dir`（預設 `data/processed/train`）全部玩家、依 `player_idx` 排（例如 B80all 的 8,007 類），類別段位讀那個 store 的 `meta.parquet`；對手段位分布改成 `(1 − weight)·extra_heads 平均 + weight·全員頭`，再套配對核。只改段位項，社群項照舊
- `configs/ensemble_b135.yaml` 是目前最佳，步驟見[重現目前最佳](#重現目前最佳)；`configs/ensemble_b126.yaml`、`ensemble_b104.yaml` 是之前的最佳
- 上傳前檢查（`scripts/check_submission.py`）：欄位、1,600 列、題號與順序和官方 sample 相同，每列 5 人不重複、都在該題所屬池的候選人檔裡，舊題（`pub_`、`priv_`）top-1 一對一；給 `--ref` 時舊題列要和參考檔逐列相同。任一項不過就印 FAIL、結束碼 1。另外只描述：新題的 top-1 不同人數、同盤數組內 top-1 撞號的題數（官方答案在同一盤數組內不重複），以及和參考檔相比 top-1 依盤數的改動比例，超過 15% 會警告。`--tests` 指官方測試包目錄，預設 `data/raw_tests_20261108_extract/tests`

## 重排器（rerank）設定鍵

- `rerank-train`／`rerank-score` 的基本用法見下方「重現目前最佳」第 3 步；設定在 `configs/rerank.yaml`。
- `rerank.stem`：設成一組 MoveSequenceModel 設定（如 `--set rerank.stem.dim=128 --set rerank.stem.layers=4 --set rerank.stem.heads=4 --set rerank.stem.ffn=512`）時，重排器的逐手 token 改由一個從零訓練的小序列模型產生、和重排器一起訓練（不設＝原本用凍結的 `rerank.encoder`，結果逐位不變）。`rerank.encoder` 仍要給：用來找 episode 鄰居，exact features 版本和 max_moves 也跟它。stem 存在重排器 checkpoint 裡，`rerank-score` 會自動用它。
- `train.extra_store`：再加一個 store（例如 `data/processed/ogs`）的玩家進 episode；`train.extra_players`（`all` 或人數，用 `train.extra_seed` 抽）、`train.extra_max_games_per_player`（每人最多幾盤）、`train.extra_feature_cache`（這個 store 的 exact features 快取）。`train.max_handicap` 兩個 store 都套用。

## 第一輪測試題（pub_、priv_）

上傳檔的舊題 800 列只用 B63c 與 B80_enr 兩個序列模型，Hungarian 取第 1 名、Sinkhorn 排第 2～5 名（做法見 [model_overview.md](model_overview.md#推論)，重跑檢查見 [final_submission.md](final_submission.md#舊題pub_priv_)）。

```bash
python scripts/final_assembly/prep_official.py       # 官方考卷 → data/interim/official1/{pub,priv}、official2/{pub2,priv2}
# GPU 約 30 分：B63c 推論、B80 在兩池各微調 300 步再推論，最後出檔；runs/b82_b80_off<pool>_s300 已存在就只推論
bash scripts/final_assembly/run_old_questions.sh runs/oldq <base-csv> <輸出 csv> [對照 csv]
# CPU：讀已存的分數（預設 runs/b82_oldq/{b63c,b80_enr}_<pool>.npz）只重出最後一步
python scripts/final_assembly/build_old_questions.py --base-csv <base-csv> --out <輸出 csv> [--ref <對照 csv>]
```

- `--base-csv` 是 1,600 列的檔，新題列原樣保留，只換舊題 800 列；`--ref` 只比對舊題列，不同就結束碼 1
- 分數尺度預設用當時 CNN 混合分數的標準差（只影響第 2～5 名）；有 `runs/b82_oldq/emb_off/` 的 CNN embedding 時可用 `--cnn-dir` 重算

## 大合體成員（scripts/）

最後上傳檔（[final_submission.md](final_submission.md)）另外三個家族與對手社群圖的研究腳本。路徑、預設值寫在各腳本開頭；`runs/a1_humansl`、`runs/b160_*`、`runs/c1_mfaconformer` 是當時的輸出目錄。

```bash
# KataGo HumanSL 反事實落子殘差特徵（B158，issue #183）
# 1. 四池殘差（自動下載 KataGo v1.15.0 的 b18c384nbt-humanv0.ckpt）
python scripts/humansl/probe_humansl.py \
  --data-root data --katago-dir /content/katago_humansl --out-dir runs/a1_humansl \
  --pools val test pub2 priv2 --max-samples 40 --batch-size 256
# 2. 訓練玩家 6,807 人 × 12 盤：監督式 WCCN／LDA 閉式解＋ArcFace 頭
python scripts/humansl/train_humansl_head.py \
  --data-root data --katago-dir /content/katago_humansl --emb-dir runs/a1_humansl \
  --games-per-player 12 --max-samples 24 --batch-size 256 --epochs 35 --enroll-steps 300 --seed 42 \
  --pools val test pub2 priv2
# 3. 本地驗證（v2 big val／test，B135 全鏈）
python scripts/humansl/eval_plan_a_sup.py

# 雙流重排器（B159，issue #184）
python scripts/dual_rerank/build_cand_pools.py      # 候選池分數矩陣
python scripts/dual_rerank/train_dual_rerank.py \
  --data-root data --runs-root runs --cache-dir /content/mfa_cache \
  --out-dir runs/b160_dualrerank --base-scores-dir runs/b135_bundle \
  --steps 25000 --lr 3e-4 --q-limit 256 --g-limit 768 --eval-g-limit 1024 \
  --players-per-episode 12 --seed 160 --use-ogs --top-k 30 --score-pools val test pub2 priv2
python scripts/dual_rerank/eval_plan_b.py           # 本地驗證

# MFA-Conformer 身分模型（B160，issue #185；JAX，Colab TPU）
bash scripts/mfa_conformer/run_plan_c.sh             # 預訓練 → ArcFace（6,807 人）→ 分池微調
bash scripts/mfa_conformer/desk_run_plan_c_all12.sh  # 全員 8,007 人 12 epoch 版
python scripts/mfa_conformer/eval_plan_c_and_grand.py

# 超人版 KataGo 特徵（issue #188，沒有用在上傳檔）
python scripts/katago_ai/probe_katago_ai.py
python scripts/katago_ai/fit_katago_ai_lda.py

# 8,007 人對手社群圖（B170 F1，issue #198，用在 Tier-3）
python scripts/opp_community/opp_labels_b120.py embed   # 對手頭標籤 runs/b120_opplabel/heads.npz（GPU 約 7 分）
python scripts/opp_community/eval_f1_off8007.py          # 官方池留一法：社群項 AUC
python scripts/opp_community/eval_f1_full_loo_pts.py     # 官方池留一法：完整大合體前 5 名分數
python scripts/opp_community/eval_f1_local.py            # 6,807 人軌：v2 big val 選圖運算，過了才看 test

# 跨模態雙流重排器（B170 F2，issue #198，沒有用在上傳檔）
python scripts/cross_modal_rerank/parity_and_bench.py    # PyTorch 版 MFA-Conformer 對齊 JAX 版（GPU）
bash scripts/cross_modal_rerank/launch_colab_f2.sh       # Colab GPU 訓練＋四池打分
python scripts/cross_modal_rerank/eval_f2_grand.py       # v2 big val 驗證
```

`scripts/grand_eval/` 是 v2 big 上的大合體評測台（`grand_bench.py`）和它共用的模組（B146 `lib146.py`、B152 `common152.py` 等）；issue #198 的腳本和 `scripts/humansl/eval_plan_a_sup.py`、`scripts/mfa_conformer/eval_plan_c_and_grand.py` 從這裡 import。腳本用 `GOWHO_ROOT` 找專案根目錄，跑之前先 `export GOWHO_ROOT=$(pwd)`。細節見 [final_submission.md](final_submission.md#對手社群圖與跨模態重排器issue-198)。

## 重現目前最佳

最後一次上傳的檔案（Tier-3：Tier-2 大合體換掉對手社群項）另見 [final_submission.md](final_submission.md#重現從已存的中間產物)；下面是研究基準 B135。

[results.md](results.md#目前最佳2026-11-23) 的組合。官方考卷放在 `data/interim/official2/{pub2,priv2}/`（格式同評分集，由 `scripts/final_assembly/prep_official.py` 產生）。下面的 `<tag>` 是 `pub2`、`priv2`。

```bash
X30K="--set seed=8 --set train.extra_store=data/processed/ogs --set train.extra_players=all --set train.extra_games_per_epoch=874297 --set train.feature_cache=data/processed/moveseq_features_x30k.npy"
HD1="--set seed=12 --set train.max_handicap=1 --set train.extra_store=data/processed/ogs --set train.extra_players=6807 --set train.extra_seed=8 --set train.feature_cache=data/processed/moveseq_features_hd1.npy"

# 0. 下一手預訓練（指令見上方「序列模型」），輸出 runs/moveseq_nextmove_pre/final.pt

# 1. 序列成員 B63c：x30k 資料，從下一手預訓練起訓
python -m gowho.cli moveseq-train --config configs/moveseq.yaml $X30K --set run.name=moveseq_nextmove_arc12     --set train.learning_rate=0.00025 --set train.init_checkpoint=runs/moveseq_nextmove_pre/final.pt
python -m gowho.cli moveseq-eval --config configs/moveseq.yaml --set run.name=moveseq_nextmove_arc12     --set eval.out_dir=data/interim/official2 --set eval.run_on=<tag>     --set eval.scores_path=runs/moveseq_nextmove_arc12/scores_<tag>.npz     --set eval.embeddings_path=runs/b104_pipeline/games_b63c_<tag>.npz
python -m gowho.cli moveseq-eval --config configs/moveseq.yaml --set run.name=moveseq_nextmove_arc12     --set eval.out_dir=data/interim/official2 --set eval.run_on=<tag>     --set eval.embeddings_path=runs/b126_pipeline/opp_b63c_<tag>.npz --set eval.opponent_embeddings=true

# 2. 序列成員 B80：hd1 資料，從下一手預訓練起訓（身分頭重新初始化），再在每個題組的候選池各微調 300 步
python -m gowho.cli moveseq-train --config configs/moveseq.yaml $HD1 --set run.name=moveseq_nextmove_hd1     --set train.learning_rate=0.00025 --set train.init_checkpoint=runs/moveseq_nextmove_pre/final.pt --set train.init_skip_head=true
python -m gowho.cli moveseq-train --config configs/moveseq.yaml $HD1 --set run.name=b80_hd1_<tag>_s300     --set train.init_checkpoint=runs/moveseq_nextmove_hd1/final.pt --set train.enroll=data/interim/official2/<tag>/candidates.csv     --set train.steps=300 --set train.learning_rate=0.0001 --set train.warmup_steps=200 --set train.lr_schedule=none     --set train.eval_every_epochs=0
python -m gowho.cli moveseq-eval --config configs/moveseq.yaml --set run.name=b80_hd1_<tag>_s300     --set eval.out_dir=data/interim/official2 --set eval.run_on=<tag>     --set eval.scores_path=runs/b80_hd1_<tag>_s300/scores_<tag>.npz     --set eval.embeddings_path=runs/b104_pipeline/games_b80enr_<tag>.npz

# 3. 重排器 rerank_b63c（B63c 當編碼器），在混合分數的前 20 名打分
python -m gowho.cli rerank-train --config configs/rerank.yaml --set run.name=rerank_b63c     --set rerank.encoder=runs/moveseq_nextmove_arc12/final.pt --set train.steps=60000 --set train.max_minutes=160
python -m gowho.cli ensemble-submit --config configs/ensemble_b104.yaml --set ensemble.rerank.weight=0     --set ensemble.local_rerank.weight=0 --set ensemble.submit.out=runs/b104_pipeline/no_rerank.csv   # 只為了存 ens_<tag>.npz
python -m gowho.cli rerank-score --config configs/rerank.yaml --set run.name=rerank_b63c     --set rerank.encoder=runs/moveseq_nextmove_arc12/final.pt --set train.checkpoint=runs/rerank_b63c/final.pt     --set eval.out_dir=data/interim/official2 --set eval.run_on=<tag>     --set eval.base_scores=runs/b104_pipeline/ens_<tag>.npz --set eval.scores_path=runs/b104_pipeline/rerank_<tag>.npz

# 4. B112：B63c 也在每個題組的候選池各微調 300 步（B80 同設定，資料 x30k）
python -m gowho.cli moveseq-train --config configs/moveseq.yaml $X30K --set run.name=b112_b63c_<tag>_s300     --set train.init_checkpoint=runs/moveseq_nextmove_arc12/final.pt --set train.enroll=data/interim/official2/<tag>/candidates.csv     --set train.steps=300 --set train.learning_rate=0.0001 --set train.warmup_steps=200 --set train.lr_schedule=none     --set train.eval_every_epochs=0 --set train.checkpoint=runs/b112_b63c_<tag>_s300/final.pt
python -m gowho.cli moveseq-eval --config configs/moveseq.yaml --set run.name=b112_b63c_<tag>_s300 --set train.checkpoint=runs/b112_b63c_<tag>_s300/final.pt     --set eval.out_dir=data/interim/official2 --set eval.run_on=<tag> --set eval.scores_path=runs/b112_b63cenr/scores_<tag>.npz

# 5. B113：序列成員 B90（B63c 設定，池化用凍結下一手老師加權）。
#    老師 runs/b84_head/nexthead/final.pt 是 train.freeze_encoder 訓的下一手頭（指令見上方「序列模型」B84）
python -m gowho.cli moveseq-train --config configs/moveseq.yaml $X30K --set run.name=moveseq_b90_wpool --set train.learning_rate=0.00025     --set train.init_checkpoint=runs/moveseq_nextmove_pre/final.pt --set train.checkpoint=runs/moveseq_b90_wpool/final.pt     --set train.pool_weight_teacher=runs/b84_head/nexthead/final.pt --set train.pool_gamma=1.0
python -m gowho.cli moveseq-eval --config configs/moveseq.yaml --set run.name=moveseq_b90_wpool --set train.checkpoint=runs/moveseq_b90_wpool/final.pt     --set eval.out_dir=data/interim/official2 --set eval.run_on=<tag> --set eval.scores_path=runs/moveseq_b90_wpool/scores_<tag>.npz

# 6. B110、B131：另外兩個重排器，同樣在 runs/b104_pipeline/ens_<tag>.npz（第 3 步存的 B126 混合分數）前 20 名打分
python -m gowho.cli rerank-train --config configs/rerank.yaml --set run.name=rerank_b80     --set rerank.encoder=runs/moveseq_nextmove_hd1/final.pt --set train.steps=60000 --set train.max_minutes=160
python -m gowho.cli rerank-score --config configs/rerank.yaml --set run.name=rerank_b80     --set rerank.encoder=runs/moveseq_nextmove_hd1/final.pt --set train.checkpoint=runs/rerank_b80/final.pt     --set eval.out_dir=data/interim/official2 --set eval.run_on=<tag>     --set eval.base_scores=runs/b104_pipeline/ens_<tag>.npz --set eval.scores_path=runs/rerank_b80/rr_B104_<tag>.npz
# B131：B78 架構（不設 rerank.stem），訓練時加 OGS 全部玩家（train.extra_store）
python -m gowho.cli rerank-train --config configs/rerank.yaml --set run.name=b131 --set rerank.encoder=runs/moveseq_nextmove_arc12/final.pt     --set train.max_handicap=1 --set train.extra_store=data/processed/ogs --set train.extra_players=all     --set train.extra_max_games_per_player=60 --set train.feature_cache=data/processed/rerank_hd1_features.npy     --set train.extra_feature_cache=data/processed/rerank_ogs60_features.npy --set train.steps=60000 --set train.max_minutes=160     --set train.checkpoint=runs/b131_ogsrr/model/final.pt
python -m gowho.cli rerank-score --config configs/rerank.yaml --set run.name=b131 --set rerank.encoder=runs/moveseq_nextmove_arc12/final.pt     --set train.checkpoint=runs/b131_ogsrr/model/final.pt --set eval.out_dir=data/interim/official2 --set eval.run_on=<tag>     --set eval.base_scores=runs/b104_pipeline/ens_<tag>.npz --set eval.scores_path=runs/b131_ogsrr/rr131_<tag>.npz

# 7. 段位先驗與社群項：配對核（用 B63c 認對手），兩個序列成員（未微調）的對手 embedding
python -m gowho.cli rank-prior --config configs/rank_prior.yaml --set rank_prior.heads=runs/b120_opplabel/heads.npz
python -m gowho.cli moveseq-eval --config configs/moveseq.yaml --set run.name=moveseq_nextmove_arc12     --set eval.out_dir=data/interim/official2 --set eval.run_on=<tag>     --set eval.embeddings_path=runs/b71_pool/emb/eval_b63c_<tag>.npz --set eval.opponent_embeddings=true
python -m gowho.cli moveseq-eval --config configs/moveseq.yaml --set run.name=moveseq_nextmove_hd1     --set eval.out_dir=data/interim/official2 --set eval.run_on=<tag>     --set eval.embeddings_path=runs/b71_pool/emb/eval_b80raw_<tag>.npz --set eval.opponent_embeddings=true

# 8. 融合、三個重排器、段位先驗與社群項、兩格 Sinkhorn、前 5 名 LR 重排 → 提交檔
python -m gowho.cli ensemble-submit --config configs/ensemble_b135.yaml
```

- CNN 成員（`configs/ensemble_b135.yaml` 的 `cnn_groups`）只用來定分數尺度（`seq_weight` 1.0），沿用已存好的 embedding
- 序列模型 12 epoch 各約 6 小時（3070 Ti），重排器各約 2.5 小時；微調 300 步、打分、LR 重排都只要幾分鐘
- 第一輪測試題（pub_、priv_）不在 `ensemble.submit.sets`，從 `ensemble.submit.base` 帶入；那 800 列用 `scripts/final_assembly/build_old_questions.py` 產生（見下方「第一輪測試題」）
- 三個重排器都在 B126 的混合分數（B63c＋B80_enr，第 3 步用 `ensemble_b104.yaml` 存的 `ens_<tag>.npz`）前 20 名打分，不是 B135 的三成員混合；研究時就這樣做，重打會改變結果
- 第 7 步的 `rank-prior` 讀 B120 存的頭輸出，選到的 835,384 盤、配對核與頭權重和研究時的結果逐位元相同；社群項的對戰圖也讀同一個 `heads.npz`
- 檢查（2026-11-23）：用已存的序列分數、重排器分數、逐盤與對手 embedding 跑第 8 步，1,600 列和 results.md 列的提交檔逐列相同（MD5 也相同）；`ensemble_b126.yaml` 用同一份程式也逐列重現 B126 檔（對手 embedding 指到 `runs/b71_pool/emb/eval_b63c_<tag>.npz`）
- B126（`configs/ensemble_b126.yaml`）只要第 1–3 步與第 7 步的配對核、B63c 對手 embedding

## 重現最終提交檔（2026-11-24）

最終上傳的檔是 B135 流程加三個改動。研究基準（[results.md](results.md)）仍然是 B135。

1. B63c 那一格換成 B138：B63c 配方，`train.player_splits=[train,val,test]`（全員），訓練 24 epoch，輸出 `runs/moveseq_b63call24`。這一格出現在三個地方，都要換：序列成員、B126 混合、LR 逐盤 embedding。B112 拿掉，三個重排器在新的 B126 混合前 20 名重新打分。
2. 加 B80all_enr 當第四個序列成員：B80 配方全員版（`runs/moveseq_nextmove_hd1all`），在 pub2、priv2 各自的候選池微調 300 步。
3. 段位項加全員頭（`wide_head`，weight 1/3）：B80all 未微調的身分頭，配上它的對手 embedding（`runs/b71_pool/emb/eval_b80all_<tag>.npz`）。

```bash
python -m gowho.cli ensemble-submit --config configs/ensemble_final.yaml
```

- 設定檔裡的重排器分數（`runs/b138_ep24/sub/rr*_<tag>.npz`）、B138 逐盤 embedding，以及重排器打分用的候選池（B126 混合換成 B138，`configs/ensemble_b138_base126.yaml`），由下面這行從權重重算（GPU，3070 Ti 上全部約 2 分鐘）。產物也收在中間產物包 `gowho_final_intermediates.zip`，只重出上傳檔時不必重算：

  ```bash
  bash scripts/final_assembly/make_b138_sub.sh                          # 輸出到 runs/repro/b138_sub，和 runs/b138_ep24/sub 比對
  OUT=runs/b138_ep24/sub bash scripts/final_assembly/make_b138_sub.sh   # 從頭訓練時：產生在 ensemble_final.yaml 與大合體讀的位置
  ```

  依序跑 moveseq-eval（B138 原始分數與逐盤 embedding）→ ensemble-submit `ensemble_b138_base126.yaml`（候選池）→ rerank-score B78、B110、B131 → ensemble-submit `ensemble_final.yaml`（存 `ens_final_<tag>.npz`，大合體的輸入），最後比對提交檔 MD5。B138 分數、重排器分數、逐盤 embedding 的路徑改指到輸出資料夾，改好的設定檔存在那裡，不動 `configs/`。需要的輸入（序列成員分數、CNN embedding `runs/seq_proto/emb/` 等）缺檔時會先列出來。這一串原本由研究腳本產生，這支腳本用 repo 的指令照同樣順序重做
- 檢查（2026-12-07）：從權重跑 `make_b138_sub.sh`，`runs/b138_ep24/sub/` 的候選池、三個重排器分數、`ens_final` 兩池共 10 個分數檔與 2 個逐盤 embedding，和研究時的檔逐位元相同（最大差 0），提交檔 MD5 也相同（`28b2a396…`）
- 全員重訓用 `train.player_splits=[train,val,test]`（設定鍵見上方「序列模型」）
- 檢查（2026-11-24）：用已存的分數與 embedding 跑上面這行，1,600 列和提交檔逐列相同，MD5 也相同（`28b2a396…`）。`wide_head` 的 weight 設 0 時，會重現不含 B137 的版本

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

CSLS 和 k-reciprocal 會參考同一份檔案裡的其他題目，所以 Public、Private 一定分開算。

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

## 其他

```bash
python -m gowho.cli ngram --config configs/ngram.yaml --set eval.run_on=test   # test split，留到最後
bash scripts/sync_to_trainer.sh user@gpu-box [遠端路徑]                          # 資料同步到訓練機
pytest                                                                         # 測試，不碰 data/
ruff check --fix src tests && black src tests                                  # lint、格式化
```
