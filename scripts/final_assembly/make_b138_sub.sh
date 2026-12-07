#!/bin/bash
# 從權重重算 runs/b138_ep24/sub/：最終上傳檔的 B138 出檔混合（ens_final）、三個重排器在候選池前 20 名的分數（rr78、rr80、rr131）、
# B138 的逐盤 embedding（games_b63call24，前 5 名 LR 用）。這些檔原本由研究腳本產生，這支用 repo 的指令照同樣的順序重做。
# 在專案根目錄跑；Windows 用 Git Bash。moveseq-eval、rerank-score 用 GPU（各幾分鐘），ensemble-submit 是 CPU。
#
#   bash scripts/final_assembly/make_b138_sub.sh                          # 輸出到 runs/repro/b138_sub，最後和 runs/b138_ep24/sub 比對
#   OUT=runs/b138_ep24/sub bash scripts/final_assembly/make_b138_sub.sh   # 從頭訓練時：直接產生在下游讀的位置
#
# 步驟（每個測試池 pub2、priv2 各做一次）：
#   1. moveseq-eval B138（runs/moveseq_b63call24）：原始分數與逐盤 embedding
#   2. ensemble-submit configs/ensemble_b138_base126.yaml：B138＋B80_enr 兩成員混合，三個重排器的候選池（ens126）
#   3. rerank-score B78、B110（rerank_b80）、B131：在 ens126 的前 20 名打分
#   4. ensemble-submit configs/ensemble_final.yaml：存四成員序列混合（ens_final），並出 1,600 列提交檔
#
# 需要的輸入見 docs/commands.md「重現最終提交檔」：權重包裡的序列模型與重排器權重、CNN embedding（runs/seq_proto/emb/，只定分數尺度）、
# B80_enr、B90、B80all_enr 的分數，以及 ensemble_final.yaml 其餘各項。缺檔時會先列出來再停。
# 設定檔裡的 B138 分數、重排器分數、逐盤 embedding 路徑會換成 OUT 底下的檔（換好的設定存在 OUT/），不改 configs/。
# 同一個 OUT 重跑會跳過已存在的檔。環境變數：PY（預設 python）、OUT、REF（比對對象，預設 runs/b138_ep24/sub）。
set -eo pipefail
PY=${PY:-python}
OUT=${OUT:-runs/repro/b138_sub}
REF=${REF:-runs/b138_ep24/sub}
export GOWHO_ROOT=$(pwd)
export PYTHONIOENCODING=utf-8
POOLS="pub2 priv2"
# 研究時用同一份設定與分數跑出的提交檔（configs/ensemble_final.yaml，docs/commands.md「重現最終提交檔」的檢查）
EXPECT_CSV=28b2a39692beb7d3b6bf3103433d980f

missing=0
for f in runs/moveseq_b63call24/final.pt runs/moveseq_nextmove_arc12/final.pt runs/moveseq_nextmove_hd1/final.pt \
  runs/rerank_b63c/final.pt runs/rerank_b80/final.pt runs/b131_ogsrr/model/final.pt; do
  [ -f "$f" ] || { echo "缺少 $f"; missing=1; }
done
for p in $POOLS; do
  [ -f "data/interim/official2/$p/questions.csv" ] || { echo "缺少 data/interim/official2/$p/（scripts/final_assembly/prep_official.py）"; missing=1; }
done
$PY - configs/ensemble_b138_base126.yaml configs/ensemble_final.yaml <<'PY' || missing=1
import sys
from pathlib import Path

import yaml

skip = ("runs/moveseq_b63call24/scores_", "runs/b138_ep24/sub/", "runs/ensemble_final/", "runs/submissions/ensemble_final")


def paths(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from paths(v)
    elif isinstance(node, list):
        for v in node:
            yield from paths(v)
    elif isinstance(node, str) and node.startswith("runs/"):
        yield node


bad = set()
for cfg in sys.argv[1:]:
    e = yaml.safe_load(Path(cfg).read_text(encoding="utf-8"))["ensemble"]
    for p in paths(e):
        if p.startswith(skip) or p == e["submit"]["out"]:
            continue
        for s in ("pub2", "priv2"):
            if not Path(p.format(set=s)).exists():
                bad.add(p.format(set=s))
for p in sorted(bad):
    print(f"缺少 {p}")
sys.exit(1 if bad else 0)
PY
[ $missing = 0 ] || { echo "先準備上面缺的檔（docs/commands.md「重現最終提交檔」）"; exit 1; }
mkdir -p "$OUT"

echo "== 0/4 設定檔：B138 分數、重排器分數、逐盤 embedding、輸出改指到 $OUT"
$PY - "$OUT" <<'PY'
import sys
from pathlib import Path

import yaml

out = sys.argv[1].rstrip("/")


def load(name):
    return yaml.safe_load(Path("configs", name).read_text(encoding="utf-8"))


def dump(cfg, name):
    Path(out, name).write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")


B138 = "runs/moveseq_b63call24/scores_{set}.npz"
base = load("ensemble_b138_base126.yaml")
e = base["ensemble"]
assert e["seq_files"][0] == B138, e["seq_files"]
e["seq_files"][0] = f"{out}/scores_b63call24_{{set}}.npz"
e["save_scores"] = f"{out}/ens126_{{set}}.npz"
e["submit"]["out"] = f"{out}/no_rerank.csv"
dump(base, "base126.yaml")

final = load("ensemble_final.yaml")
e = final["ensemble"]
assert e["seq_files"][0] == B138, e["seq_files"]
e["seq_files"][0] = f"{out}/scores_b63call24_{{set}}.npz"
r = e["rerank"]
assert r[0]["files"] == ["runs/b138_ep24/sub/rr78_{set}.npz", "runs/b138_ep24/sub/rr80_{set}.npz"], r
assert r[1]["file"] == "runs/b138_ep24/sub/rr131_{set}.npz", r
r[0]["files"] = [f"{out}/rr78_{{set}}.npz", f"{out}/rr80_{{set}}.npz"]
r[1]["file"] = f"{out}/rr131_{{set}}.npz"
lr = e["local_rerank"]["embeddings"]
assert lr[0] == "runs/b138_ep24/sub/games_b63call24_{set}.npz", lr
lr[0] = f"{out}/games_b63call24_{{set}}.npz"
e["save_scores"] = f"{out}/ens_final_{{set}}.npz"
e["submit"]["out"] = f"{out}/ensemble_final.csv"
dump(final, "final.yaml")
print(f"{out}/base126.yaml、{out}/final.yaml")
PY

echo "== 1/4 B138 原始分數與逐盤 embedding（GPU）"
for p in $POOLS; do
  if [ -f "$OUT/games_b63call24_$p.npz" ] && [ -f "$OUT/scores_b63call24_$p.npz" ]; then echo "跳過 $p（已存在）"; continue; fi
  $PY -m gowho.cli moveseq-eval --config configs/moveseq.yaml --set run.name=moveseq_b63call24 \
    --set train.checkpoint=runs/moveseq_b63call24/final.pt --set eval.out_dir=data/interim/official2 --set eval.run_on=$p \
    --set eval.scores_path=$OUT/scores_b63call24_$p.npz --set eval.embeddings_path=$OUT/games_b63call24_$p.npz
done

echo "== 2/4 重排器的候選池：B138＋B80_enr 兩成員混合（CPU）"
CUDA_VISIBLE_DEVICES=-1 $PY -m gowho.cli ensemble-submit --config "$OUT/base126.yaml"

echo "== 3/4 三個重排器在候選池前 20 名打分（GPU）"
rscore() {  # run_name encoder checkpoint out pool
  if [ -f "$4" ]; then echo "跳過 $4（已存在）"; return; fi
  $PY -m gowho.cli rerank-score --config configs/rerank.yaml --set run.name=$1 --set rerank.encoder=$2 \
    --set train.checkpoint=$3 --set eval.out_dir=data/interim/official2 --set eval.run_on=$5 \
    --set eval.base_scores=$OUT/ens126_$5.npz --set eval.scores_path=$4
}
for p in $POOLS; do
  rscore rerank_b63c runs/moveseq_nextmove_arc12/final.pt runs/rerank_b63c/final.pt "$OUT/rr78_$p.npz" $p
  rscore rerank_b80 runs/moveseq_nextmove_hd1/final.pt runs/rerank_b80/final.pt "$OUT/rr80_$p.npz" $p
  rscore b131 runs/moveseq_nextmove_arc12/final.pt runs/b131_ogsrr/model/final.pt "$OUT/rr131_$p.npz" $p
done

echo "== 4/4 四成員序列混合與提交檔（CPU）"
CUDA_VISIBLE_DEVICES=-1 $PY -m gowho.cli ensemble-submit --config "$OUT/final.yaml"

echo "== 比對"
CUDA_VISIBLE_DEVICES=-1 $PY - "$OUT" "$REF" "$EXPECT_CSV" <<'PY'
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out, ref, expect = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
if out.resolve() == ref.resolve() or not ref.is_dir():
    print(f"沒有比對對象（REF={ref}），只檢查提交檔")
else:
    names = [f"{n}_{p}.npz" for p in ("pub2", "priv2") for n in ("ens126", "rr78", "rr80", "rr131", "ens_final")]
    for name in names:
        if not (ref / name).exists():
            print(f"{name}：{ref} 沒有這個檔，略過")
            continue
        a, b = np.load(out / name, allow_pickle=True), np.load(ref / name, allow_pickle=True)
        for k in ("question_ids", "candidate_ids"):
            if k in a.files and k in b.files:
                assert np.array_equal(a[k], b[k]), f"{name}.{k} 和 {ref} 不同"
        x, y = a["scores"].astype(np.float64), b["scores"].astype(np.float64)
        fx, fy = np.isfinite(x), np.isfinite(y)
        ok = fx & fy
        moved = int((fx != fy).any(axis=1).sum())  # 重排器只打前 20 名：候選池變了，打分的格子就不同
        same = float((np.argmax(np.where(fx, x, -np.inf), 1) == np.argmax(np.where(fy, y, -np.inf), 1)).mean())
        print(f"{name}：最大差 {float(np.abs(x[ok] - y[ok]).max()):.3g}，每題最高分同一人 {same:.4f}"
              + (f"，打分的候選不同 {moved} 題" if moved else ""))
    for p in ("pub2", "priv2"):
        name = f"games_b63call24_{p}.npz"
        if (ref / name).exists():
            a, b = np.load(out / name, allow_pickle=True), np.load(ref / name, allow_pickle=True)
            d = max(float(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)).max())
                    for k in b.files if b[k].dtype.kind == "f")
            print(f"{name}：最大差 {d:.3g}")
csv = out / "ensemble_final.csv"
got = hashlib.md5(csv.read_bytes()).hexdigest()
print(f"提交檔 {csv}：MD5 {got}（研究時 {expect}）")
if got == expect:
    print("重現成功：提交檔和研究時逐位元相同")
else:
    print("MD5 不同：GPU 推論有浮點差異時會這樣；可用 scripts/check_submission.py --ref 看逐列差異")
    sys.exit(1)
PY
