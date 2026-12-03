"""B171：由 MFA arcface_final.pkl 產生 head_6807.npy（L2 正規化的 arcface_weight 前 6807 列，同 build_grand_submission.py 的 mfa_all12 做法）。
    python runs/b171/mfa_head.py <arcface_final.pkl> <輸出 head_6807.npy> [--ref <原 head_6807.npy>]
--ref：自我檢查，用原 v1 的 pkl 重算要和原 head_6807.npy 相同。"""
import pickle, sys
import numpy as np

pkl, out = sys.argv[1], sys.argv[2]
ck = pickle.load(open(pkl, "rb"))
Wall = np.asarray(ck["params"]["arcface_weight"], dtype=np.float32)
print("arcface_weight", Wall.shape)
W = np.array(Wall[:6807], dtype=np.float32, copy=True)
W /= np.linalg.norm(W, axis=1, keepdims=True)
if "--ref" in sys.argv:
    ref = np.load(sys.argv[sys.argv.index("--ref") + 1])
    print("[健全性] 對原 head 最大差", float(np.abs(ref - W).max()), ref.shape)
else:
    assert Wall.shape[0] == 6807, f"無 OGS 版類別數應為 6807，得到 {Wall.shape[0]}"
    np.save(out, W)
    print("saved", out)
