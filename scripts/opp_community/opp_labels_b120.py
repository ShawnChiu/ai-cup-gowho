"""B120 第 0 步：訓練棋對手那一方的 ArcFace 頭偽標籤品質（先行檢查）。規則見 autopilot backlog B120／issue #143（計算前寫，不改）。

  embed   [--limit N]  （GPU）B63c 對 (a) train 玩家擁有的 hd≤1 盤（不含 holdout）的對手那一方、
                        (b) val／test 玩家擁有的 hd≤1 盤的本人與對手那一方、(c) holdout hd≤1 盤的本人那一方
                        算頭的 softmax（train 類別與含 OGS 兩種）的 max／argmax → heads.npz
  analyze              （CPU）FPR、R、f、prec_train、閘門、段位一致、互相標到、讓先方向 → 印出結論
"""
import argparse, os, time
from pathlib import Path
import numpy as np, pandas as pd

R = Path(os.environ.get("GOWHO_ROOT", "D:/Project/ai-cup-gowho")); O = R / "runs/b120_opplabel"
ENC = R / "runs/moveseq_nextmove_arc12/final.pt"
TAUS = (0.5, 0.6, 0.7, 0.8, 0.9)
CHUNK, BS = 16384, 512


def setup(limit=None):
    from gowho.data import GameStore
    from gowho.models.training import split_holdout
    store = GameStore.open(R / "data/processed/train"); m = store.meta
    sp = pd.read_csv(R / "data/interim/splits_v2.csv")
    split = np.full(store.n_players, "", object); split[sp.player_idx.to_numpy()] = sp.split.to_numpy()
    player = m.player_idx.to_numpy(); hd = m.hd.to_numpy()
    train_players = np.sort(sp.loc[sp.split == "train", "player_idx"].to_numpy())
    cls = np.full(store.n_players, -1, np.int64); cls[train_players] = np.arange(len(train_players))
    rows_tr = np.flatnonzero(cls[player] >= 0)            # B63c：沒有 max_handicap、沒有 limit_games
    _, hold = split_holdout(rows_tr, 2048, 8)
    is_hold = np.zeros(len(m), bool); is_hold[hold] = True
    own = split[player]; ok = hd <= 1
    sets = {"a_opp": np.flatnonzero((own == "train") & ok & ~is_hold),
            "b_fwd": np.flatnonzero(np.isin(own, ["val", "test"]) & ok),
            "c_fwd": np.flatnonzero(is_hold & ok)}
    if limit:
        rng = np.random.default_rng(120)
        sets = {k: np.sort(rng.choice(v, min(limit, len(v)), replace=False)) for k, v in sets.items()}
    sets["b_opp"] = sets["b_fwd"]
    return store, m, player, train_players, cls, sets


def cmd_embed(a):
    import torch
    from gowho.moveseq.features import store_features
    from gowho.moveseq.inference import embed_games, load_checkpoint
    from gowho.moveseq.model import pad_games
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store, m, player, train_players, cls, sets = setup(a.limit)
    model = load_checkpoint(ENC, dev); T = len(train_players)
    assert model.identity_head.weight.shape[0] == 36790 and T < 36790
    W = torch.nn.functional.normalize(model.identity_head.weight.detach().float(), dim=1)
    sc = float(model.identity_head.scale)
    own_black = (m.color == "B").to_numpy(); hd1 = (m.hd == 1).to_numpy()
    print(f"T={T} 類別 36790；" + "、".join(f"{k} {len(v):,}" for k, v in sets.items()), flush=True)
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
    fn = "heads_smoke.npz" if a.limit else "heads.npz"
    np.savez(O / fn, T=T, **out)
    print(f"-> {fn}", flush=True)


def cmd_analyze(a):
    from gowho.data import GameStore
    z = np.load(O / ("heads_smoke.npz" if a.smoke else "heads.npz"))
    m = GameStore.open(R / "data/processed/train").meta
    sp = pd.read_csv(R / "data/interim/splits_v2.csv")
    train_players = np.sort(sp.loc[sp.split == "train", "player_idx"].to_numpy()); T = int(z["T"])
    assert T == len(train_players)
    player = m.player_idx.to_numpy(); ridx = m.rank_idx.to_numpy()
    prank = pd.Series(ridx).groupby(player).median().reindex(range(player.max() + 1)).to_numpy()
    rk = m.groupby("rank_idx")["rank"].first().to_dict()
    print("rank_idx 對照：", rk)
    inv = {r: i for i, r in rk.items()}
    stronger_up = inv["9D"] > inv["1D"] if ("9D" in inv and "1D" in inv) else True
    A, Bf, Bo, C = z["a_opp"], z["b_fwd"], z["b_opp"], z["c_fwd"]
    ra, rc = z["a_opp_rows"], z["c_fwd_rows"]
    owner_a = player[ra]; lab_a = train_players[A[1].astype(int)]
    true_c = player[rc]; pred_c = train_players[C[1].astype(int)]
    is_owner = lab_a == owner_a
    print(f"\n(a) {len(ra):,} 盤、(b) {Bf.shape[1]:,} 盤、(c) {len(rc):,} 盤")
    print(f"[描述] (a) argmax＝擁有者 比例 {is_owner.mean():.3f}；max≥0.5 中 {is_owner[A[0] >= .5].mean():.3f}")
    fpr = lambda t: (Bf[0] >= t).mean()
    r_any = lambda t: (C[0] >= t).mean()
    r_ok = lambda t: ((C[0] >= t) & (pred_c == true_c)).mean()
    f = ((Bo[0] >= .5).mean() - fpr(.5)) / (r_any(.5) - fpr(.5))
    ra5, rb5 = (A[0] >= .5).mean(), (Bo[0] >= .5).mean()
    print(f"[描述] 對手那一方 max≥0.5：(a) 訓練過的盤 {ra5:.3f}、(b) 沒訓練過 {rb5:.3f}（比值 {ra5 / max(rb5, 1e-9):.2f}）；"
          f"本人那一方 (b) {fpr(.5):.3f}；holdout top-1 {(pred_c == true_c).mean():.3f}")
    print(f"f（τ=0.5 反推）= {f:.3f}")
    print("\n| τ | FPR | R_any | R | (a) 可用比例 | (a) 可用盤數 | prec_train | 未訓練盤 prec | 含 OGS (a) max≥τ |")
    print("|---|---|---|---|---|---|---|---|---|")
    chosen = None
    for t in TAUS:
        use = (A[0] >= t) & ~is_owner; u = use.mean()
        pt = min(1.0, f * r_ok(t) / max(u, 1e-12)); pu = min(1.0, f * r_ok(t) / max((Bo[0] >= t).mean(), 1e-12))
        print(f"| {t} | {fpr(t):.4f} | {r_any(t):.3f} | {r_ok(t):.3f} | {u:.3f} | {use.sum():,} | {pt:.3f} | {pu:.3f} | {(A[2] >= t).mean():.3f} |")
        if chosen is None and pt >= 0.85:
            chosen = t
    g1 = chosen is not None
    print(f"\n閘門 1 prec_train ≥ 0.85：{'τ=' + str(chosen) if g1 else '不存在'}")
    t = chosen if g1 else 0.9
    use = (A[0] >= t) & ~is_owner; n_use = int(use.sum()); g2 = g1 and n_use >= 150_000
    print(f"閘門 2 τ={t} 可用盤數 {n_use:,} ≥ 150,000：{g2}")
    o, x = owner_a[use], lab_a[use]; rng = np.random.default_rng(120)
    hd_u = m.hd.to_numpy()[ra][use] == 1; blk_u = m.color.to_numpy()[ra][use] == "B"

    def dan(xx):
        return np.nanmean(np.abs(prank[xx] - prank[o]) <= 1)

    def mutual(xx):
        key = o.astype(np.int64) * 100_000 + xx; u = np.unique(key)
        rev = xx.astype(np.int64) * 100_000 + o
        return np.isin(u, np.unique(rev)).mean() if len(u) else np.nan

    def hd1dir(xx):
        d = (prank[xx] - prank[o]) * (1 if stronger_up else -1)
        good = np.where(blk_u, d >= 0, d <= 0)  # 擁有者執黑＝下手 → 對手（X）不弱於擁有者
        return good[hd_u].mean() if hd_u.any() else np.nan

    res = {}
    for nm, fn in (("段位一致", dan), ("互相標到", mutual), ("讓先方向（描述）", hd1dir)):
        obs = fn(x); sh = np.array([fn(rng.permutation(x)) for _ in range(20)])
        res[nm] = bool(obs > sh.mean() + 2 * sh.std(ddof=1))
        print(f"{nm}：觀察 {obs:.4f}，打亂 {sh.mean():.4f} ± {sh.std(ddof=1):.4f}（高 2sd 以上：{res[nm]}）")
    g3, g4 = res["段位一致"], res["互相標到"]
    cnt = np.bincount(np.searchsorted(train_players, x), minlength=T)
    print(f"[描述] 每位 train 玩家多出的盤數：中位數 {np.median(cnt):.0f}、p10 {np.percentile(cnt, 10):.0f}、"
          f"p90 {np.percentile(cnt, 90):.0f}、0 盤 {(cnt == 0).mean():.3f}")
    print(f"[描述] 偽標籤盤中 X 執黑比例 {(~blk_u).mean():.3f}；hd1 盤比例 {hd_u.mean():.3f}；擁有者段位分布：",
          pd.Series(prank[o]).value_counts().sort_index().to_dict())
    if g1 and g2 and g3 and g4:
        print("B120 第 0 步結論：閘門通過 → 做第 1 步")
    elif g3 and not g4:
        print("B120 第 0 步結論：偽標籤不可靠（段位一致成立、互相標到不成立）")
    else:
        print(f"B120 第 0 步結論：先行檢查未過（閘門 1 {g1}、2 {g2}、段位 {g3}、互相 {g4}）")


ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("embed"); p.add_argument("--limit", type=int)
p = sub.add_parser("analyze"); p.add_argument("--smoke", action="store_true")
a = ap.parse_args(); t0 = time.time()
{"embed": cmd_embed, "analyze": cmd_analyze}[a.cmd](a)
print(f"完成 {time.time() - t0:.0f}s", flush=True)
