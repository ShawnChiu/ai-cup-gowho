"""B171 S7（autopilot state/plan.md）：B120 heads.npz 的無 OGS 版（GPU 約 10 分）。

照抄 runs/b120_opplabel/step0.py 的 setup()／cmd_embed()，只改三件事：
  1. 編碼器換成 --enc（預設 runs/b171/b63c/final.pt，S3 的 B63c'）；
  2. 原版斷言身分頭有 36,790 類（含 OGS 玩家），這裡改成斷言類別數＝官方 train 玩家數 T（證明沒有 OGS 類別），
     所以第 2、3 列（全部類別的 max／argmax）會和第 0、1 列（train 類別）相同；
  3. 輸出到 --out（預設 runs/b171/pipe/b120_opplabel/heads.npz）。
選盤（a_opp／b_fwd／c_fwd／b_opp、holdout seed 8、2048）與原版逐行相同，所以各 *_rows 必須和原 heads.npz 一致（結尾檢查）。
試跑：CUDA_VISIBLE_DEVICES=-1 python runs/b171/heads_noogs.py --enc runs/b171_dry/b63c/final.pt --out runs/b171_dry/heads.npz --limit 200
"""
import argparse

import time
from pathlib import Path

import numpy as np

R = Path("D:/Project/ai-cup-gowho")
_src = (R / "runs/b120_opplabel/step0.py").read_text(encoding="utf-8")
_g = {"__name__": "step0"}
exec(compile(_src[: _src.index("def cmd_embed(")], "step0_head", "exec"), _g)  # 只取 setup()，原檔結尾會 parse argv
step0 = argparse.Namespace(**_g)
CHUNK, BS = step0.CHUNK, step0.BS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", default="runs/b171/b63c/final.pt")
    ap.add_argument("--out", default="runs/b171/pipe/b120_opplabel/heads.npz")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    import torch
    from gowho.moveseq.features import store_features
    from gowho.moveseq.inference import embed_games, load_checkpoint
    from gowho.moveseq.model import pad_games
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store, m, player, train_players, cls, sets = step0.setup(a.limit)
    model = load_checkpoint(R / a.enc, dev); T = len(train_players)
    C = model.identity_head.weight.shape[0]
    assert C == T, f"身分頭有 {C} 類，官方 train 玩家 {T} 人：編碼器含 OGS 類別？"
    W = torch.nn.functional.normalize(model.identity_head.weight.detach().float(), dim=1)
    sc = float(model.identity_head.scale)
    own_black = (m.color == "B").to_numpy(); hd1 = (m.hd == 1).to_numpy()
    print(f"enc={a.enc} T={T} 類別 {C}；" + "、".join(f"{k} {len(v):,}" for k, v in sets.items()), flush=True)
    out = {}
    for name, rows in sets.items():
        black = ~own_black[rows] if name.endswith("opp") else own_black[rows]
        res = np.zeros((4, len(rows)), np.float32); t0 = time.time()
        for s in range(0, len(rows), CHUNK):
            r = rows[s:s + CHUNK]
            mv = pad_games([store.moves(i) for i in r], model.max_moves)
            ft = store_features(store, r, model.exact_features, model.max_moves, None) if model.exact_features else None
            e = embed_games(model, mv, black[s:s + CHUNK], hd1[r], ft, batch_size=BS)
            with torch.no_grad():
                for i in range(0, len(e), 2048):
                    x = torch.nn.functional.normalize(torch.as_tensor(e[i:i + 2048], device=dev).float(), dim=1)
                    lg = sc * x @ W.T
                    pt = torch.softmax(lg[:, :T], 1).max(1); pa = torch.softmax(lg, 1).max(1)
                    j = s + i; n = len(x)
                    res[0, j:j + n] = pt.values.cpu().numpy(); res[1, j:j + n] = pt.indices.cpu().numpy()
                    res[2, j:j + n] = pa.values.cpu().numpy(); res[3, j:j + n] = pa.indices.cpu().numpy()
            done = s + len(r); el = time.time() - t0
            if done == len(rows) or (s // CHUNK) % 10 == 0:
                print(f"   {name} {done:,}/{len(rows):,}  {done / el:.0f} 盤/s", flush=True)
        out[name] = res; out[name + "_rows"] = rows
    if not a.limit:
        ref = np.load(R / "runs/b120_opplabel/heads.npz")
        for k in ("a_opp_rows", "b_fwd_rows", "c_fwd_rows", "b_opp_rows"):
            assert np.array_equal(ref[k], out[k]), f"{k} 和原 heads.npz 不同"
        print("選盤和原 heads.npz 相同", flush=True)
    dst = R / a.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst.with_suffix(".tmp.npz"), T=T, **out)
    dst.with_suffix(".tmp.npz").replace(dst)
    print(f"-> {dst}", flush=True)


if __name__ == "__main__":
    main()
