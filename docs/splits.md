# 切分改版：val／test 只留候選人

2026-10-01 起，預設切分改成 val、test 各只放 400 位候選人，其餘玩家全部進 train。
`configs/local_eval.yaml` 已經改好，**拉下這版之後要重切一次**，否則後續指令會報 `splits_full.csv missing`。

## 改了什麼

| | 舊（8:1:1） | 新 |
|---|---:|---:|
| 檔案 | `data/interim/splits.csv` | `data/interim/splits_full.csv` |
| train 玩家 | 6,405 | **7,207** |
| val 玩家 | 801（400 候選 + 401 補額） | 400（只有候選人） |
| test 玩家 | 801（400 候選 + 401 補額） | 400（只有候選人） |
| train 棋譜 | 573,404 | **643,509（+12.2%）** |

原因：補額的 802 人只是為了湊 8:1:1 比例，從來沒有用來出題或評分，卻因此不能訓練。
其中還有 52 位盤數很多的合格玩家（約 2.3 萬盤）。

**候選人沒有變。** 程式先挑完 val、test 的 400 位候選人才處理補額，所以兩版的候選人完全相同，
用新切分重建的評分集（gallery、題目、答案）也和舊的逐位元相同。`results.md` 裡的數字可以直接拿來和新模型比較。

## 要做的事

### 1. 重切

```bash
git pull
python -m gowho.cli make-splits --config configs/local_eval.yaml
```

預期最後幾行：

```
train  7207 players (90.0%),  643509 games (64.4%),   0 candidates
val     400 players ( 5.0%),  177300 games (17.7%), 400 candidates
test    400 players ( 5.0%),  179191 games (17.9%), 400 candidates
splits written to .../data/interim/splits_full.csv
```

數字對不上就代表兩台機器的切分不一致，先不要開始訓練。

舊的 `data/interim/splits.csv` 已經用不到，可以刪掉；需要時見第 4 步重建。

### 2. 評分集不用重建

`data/interim/local_eval*` 底下的評分集都可以照舊用。

### 3. 新的訓練要從頭開始

ArcFace 的類別數從 6,405 變成 7,207，玩家對應的類別編號也重排了，
所以**不能用 `train.resume` 接續 `runs/cnn_10ep` 的 checkpoint**。新的 run 請取新名字：

```bash
python -m gowho.cli train --config configs/baseline_cnn.yaml --set run.name=cnn_full
```

訓練完後用 g100 big、g30 big 和 `cnn_10ep` epoch 7 比較，就能知道多 12% 的資料有沒有幫助。

### 4. 需要重現舊的 run 時

舊切分是固定種子產生的，重跑一次就能得到一模一樣的檔案：

```bash
python -m gowho.cli make-splits --config configs/local_eval.yaml \
    --set split.path=data/interim/splits.csv --set split.return_fill_to_train=false
```

之後的指令也帶上同樣兩個 `--set`。

`cnn_10ep` 的評估（`cnn-eval`、`epoch_sweep.py`、`fusion_sweep.py`）不讀切分檔，不受影響。
