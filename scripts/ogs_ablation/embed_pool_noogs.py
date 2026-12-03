"""B171 S7：執行 runs/b71_pool/embed_pool.py，只把輸出目錄換成 $EMB_OUT（預設 runs/b171/pipe/b71_pool/emb）。

原腳本把 OUT 寫死在 runs/b71_pool/emb；這裡讀原始碼、替換那一行後執行，其他程式碼完全相同，避免覆蓋原檔。
chain_1 的 games_<set>.npz 只有本人那一方（fwd），沒有 opp_gal／opp_q 與手順，所以 eval165 讀的
eval_<tag>_<set>.npz 要用這支重算。用法同原腳本，例如：
  python runs/b171/embed_pool_noogs.py eval --enc runs/b171/b63c/final.pt --tag b63c --sets val test
"""
import os
import sys
from pathlib import Path

R = Path("D:/Project/ai-cup-gowho")
src_path = R / "runs/b71_pool/embed_pool.py"
src = src_path.read_text(encoding="utf-8")
old = 'OUT = R / "runs/b71_pool/emb"'
assert src.count(old) == 1, "embed_pool.py 的 OUT 那一行變了"
out = os.environ.get("EMB_OUT", "runs/b171/pipe/b71_pool/emb")
src = src.replace(old, f"OUT = R / {out!r}")
# 試跑用：EMB_DEVICE=cpu（原腳本寫死 cuda；只有 eval 子指令的 load() 與 --head 用到）
src = src.replace('torch.device("cuda")', f"torch.device({os.environ.get('EMB_DEVICE', 'cuda')!r})")
sys.argv[0] = str(src_path)
exec(compile(src, str(src_path), "exec"), {"__name__": "__main__", "__file__": str(src_path)})
