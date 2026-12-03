# 外部資料（OGS）消融的研究腳本（B171）

這個資料夾是報告第陸節〈外部資源對分數的貢獻〉（官方 Q&A Q5）那組數字的程式與結果。
設計、做法、完整結果與限制見研究紀錄 #204。

**這不是重現上傳檔需要的東西。** 重現最後上傳檔請照根目錄 README 的三層重現步驟；
這裡的腳本只用來比較「有 OGS」和「拿掉 OGS 全部重訓」兩條流程，結果不影響上傳檔。

## 先讀：這些是原樣保留的研究腳本

- 腳本照當時在開發機 `runs/b171/` 跑的版本原樣放進來，沒有改程式碼，所以：
  - 路徑寫死在開發機（`D:/Project/ai-cup-gowho/...`、`runs/b171/...`），Colab 腳本寫死 WSL 與 `colab` CLI 的設定；
  - 註解裡的 `state/plan.md`、`S0`–`S15`、`jobs/b171-*` 指的是開發時的工作計畫與排程紀錄，不在這個 repo；
  - ruff／black 對這個資料夾不做風格檢查（見 `pyproject.toml`，和其他上傳檔用的研究腳本同樣處理）。
- 要在別台機器重跑，需要：把這個資料夾的檔案放回 `runs/b171/`（子資料夾照原樣），
  `deps/` 的檔案放回下面表格的原位置，路徑改成自己的專案根目錄，
  再加上原本有 OGS 流程的所有權重與分數檔（release `final-artifacts` 的兩個壓縮包只含最後上傳檔用到的部分，**不含**這組消融的無 OGS 權重）。
- 無 OGS 流程的權重與中間產物（約 2 GB）沒有上傳；這裡只放程式與文字結果。

### `deps/`：腳本依賴、但原本不在 repo 的評分模組

| 檔案 | 原位置 | 用途 |
|---|---|---|
| `eval165.py` | `runs/b165_grand135/` | 對照組 B165（B135 底大合體）的本地評分管線 |
| `j126local.py` | `runs/b116_rerank_enroll/` | 一人一題抽樣、Sinkhorn、官方計分 |
| `judge135.py` | `runs/b135_bundle/` | B135 的成員組合與重排融合 |
| `comm126.py`、`comm126b.py` | `runs/b134_oppcomm/` | 對手社群項 |
| `embed_pool.py` | `runs/b71_pool/` | 評分集對手／本人 embedding（`embed_pool_noogs.py` 執行它、只換輸出目錄） |
| `step0.py` | `runs/b120_opplabel/` | B120 對手頭（`heads_noogs.py` 讀它的原始碼、換編碼器） |

`eval165.py` 另外 import `runs/final_grand/build_grand_submission.py`，內容和 repo 的
`scripts/final_assembly/build_grand_submission.py` 相同。

## 有／無 OGS 兩條流程怎麼共用同一套評分程式

有 OGS 流程直接讀原本的權重與分數檔。無 OGS 流程不改評分模組，而是用 `pathmap.py`
在執行期攔截讀檔（`open`、`pd.read_parquet`、`os.path.exists`、`glob` 等），
依 `map.json` 的前綴對照把讀檔路徑改到 `runs/b171/pipe/...` 的無 OGS 產物；
專案 `runs/` 底下沒被改寫、也不在允許清單的讀檔一律報錯，避免悄悄讀到有 OGS 的檔。
`eval165_paths_{val,test}.tsv`、`sbase_paths.tsv` 是 `pathmap.py trace` 記下的讀檔清單，
`check_map.py` 用它檢查每個讀檔改寫後的路徑。

## 檔案與步驟

| 步驟 | 內容 | 檔案 |
|---|---|---|
| S1–S5 | 無 OGS 的下一手預訓練、下一手頭、B63c、B80（＋分池微調）、B90 | `chain_1.sh` |
| S6–S7 | 三個重排器、B112'、對手 embedding、B120 頭、段位配對核 | `chain_2.sh`、`embed_pool_noogs.py`、`heads_noogs.py`、`fuse_rf.py`、`dry_rr_players.py`、`dry_chain_2.cmd.sh` |
| S8 | MFA-Conformer v1 無 OGS（Colab TPU） | `colab_mfa.sh`、`mfa/colab_runner_noogs.py`、`mfa_head.py` |
| S9 | 雙流重排器 25k 無 OGS（Colab L4）與候選池 | `colab_dualrr.sh`、`colab_dualrr_score.sh`、`dualrr/`、`build_sbase.py` |
| 共用 | 序列混合重建、讀檔改寫 | `seqmix.py`、`pathmap.py`、`map.json`、`check_map.py` |
| S10 | 權重網格（兩邊同一個，972 組）、選點與 test 評分、主表／附表、逐段表、單模型表 | `grid171.py`、`grid/`、`test171.py`、`compare171.py`、`stages171.py`、`single171.py`、`test/` |
| S11 | 官方舊題換成無 OGS 的 B63c'＋B80' | `s11.sh`、`build_old_questions.py`、`cmp_old.py` |
| S15 | 有 OGS 流程的分組平均與成功／失敗例子 | `s15_ogs.py` |

`build_old_questions.py` 是 `scripts/final_assembly/build_old_questions.py` 當時的版本。

## `results/`：報告用到的輸出

| 檔案 | 內容 |
|---|---|
| `compare171.txt` | 主表（各自在 val 重調）、附表（B165 原樣權重）、HumanSL 消融 |
| `stages_ogs.txt`、`stages_noogs.txt` | 逐段表（序列混合 → ＋重排器 → ＋段位與社群 → ＋大合體） |
| `single171.txt` | 單模型表（B63c、B80、B90 有／無 OGS） |
| `grid_ogs_val.tsv`、`grid_noogs_val.tsv` | 兩條流程的 val 權重網格（各 972 組） |
| `cmp_old.txt` | 舊題：無 OGS 版和上傳檔的第 1 名／前 5 名一致比例 |
| `groups.tsv`、`examples.txt` | 有 OGS 流程依盤數與等級分組的平均得分、成功／失敗例子 |

主要結果（test，p=0.08）：有 OGS 0.8477、無 OGS 0.8157，差 +0.0320（±2sd [+0.0232, +0.0407]）。
