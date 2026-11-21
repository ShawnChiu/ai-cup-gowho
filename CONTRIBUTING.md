# 參與開發

環境安裝見 [README](README.md#快速開始)。這份文件寫開發時要遵守的約定，以及發 PR 前要做的事。

## 發 PR 前

1. `pre-commit install` 裝好 hook，或手動跑 `pre-commit run --all-files`（ruff、black、nbstripout 等）。
2. `pytest` 全部通過。測試不碰 `data/`，新測試也維持這樣。
3. 照下面的[文件同步](#文件同步)把文件改好，跟程式碼放在同一個 PR。
4. 照 PR 模板寫描述，最後的「文件」一節一定要勾一項。review 時先看這一節。

## 文件同步

改了用法、行為或現況，就在**同一個 PR** 改文件，不要留到之後另開 PR 補。

| 改了什麼 | 要更新 |
|---|---|
| 新增或修改 CLI 指令、`--set` 設定鍵、預設值、`configs/*.yaml` | [commands.md](docs/commands.md) |
| 新增、改名或刪除 `src/gowho/` 底下的模組、`scripts/` 的腳本 | [README](README.md#目錄結構) 的目錄結構；腳本用法寫進 [commands.md](docs/commands.md) |
| 資料前處理、切分、評分集、外部棋譜 | [data.md](docs/data.md)，指令同時寫進 [commands.md](docs/commands.md) |
| 模型架構、訓練目標、推論與融合流程 | [model_overview.md](docs/model_overview.md) |
| 目前最佳組合換了 | [results.md](docs/results.md)、README「方法概覽」的分數、commands.md「重現目前最佳」 |
| 環境、依賴、安裝步驟 | README「快速開始」 |
| 官方公告、規則、上傳格式 | [competition.md](docs/competition.md) |
| 開發流程與約定 | 這份文件 |

文件只寫「怎麼用、有什麼功能」和現況事實：

- 實驗的假設、做法、試過什麼、數字比較，寫在 GitHub issue（label「研究紀錄」）和 PR，不寫進 repo 文件。
- 文件裡的數字要查得到來源（log、評分輸出、`results.md` 引用的設定檔），不寫憑印象的數字。
- 刪掉或改名的指令、設定鍵、檔案，文件裡提到它的地方一併改掉；相對連結和 `#錨點` 要指得到。

純重構、只改測試、不影響用法的 bug fix 可以不改文件，但要在 PR 描述勾「不需要改文件」並寫一句原因。

## 工程約定

- 所有工作邏輯放在 `python -m gowho.cli <cmd> --config <yaml>`，Makefile 只是 Linux 端的薄包裝。
- 路徑一律用 `pathlib`，進入點一律用 `if __name__ == "__main__"` 保護（Windows 用 spawn）。
- 設定用 YAML，臨時調整用 `--set key.path=value`，不要改 config 檔來跑實驗。
- pre-commit 含 nbstripout，notebook 不會產生無法 review 的 diff。
- `data/`、`runs/`、checkpoint 都不進 git。

## 排版約定

- 遵守[盤古之白](https://github.com/vinta/pangu.js)的規則：中日韓文字與英文字母、數字、符號之間加一個半形空格。
- 中文句子裡的標點一律用全形，例如 `，。：（）`。程式碼、指令、路徑，以及 commit 的 `type(scope): ` 前綴這類語法本身的部分維持半形。

## 協作約定

- Commit 訊息遵守 [Conventional Commits](https://www.conventionalcommits.org/zh-hant/v1.0.0/)，內容用精簡的中文，例如 `feat(scripts): 新增 fusion_sweep 一次掃融合權重`。
- 分支依用途命名為 `feat/...`、`fix/...`、`docs/...`、`refactor/...` 等，前綴與 commit type 一致。
- PR 的 base 是 `dev`，不直接 push 到 `dev` 或 `main`。
- 發 PR 時請在 Reviewers 指定對應的隊友。
- 每個 PR 都要用中文寫清楚描述，不要留空。
