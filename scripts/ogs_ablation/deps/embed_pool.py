"""B71（GPU）：訓練資料「對手那一方」棋庫與評分集的逐盤 embedding。規則見 autopilot backlog B71／issue #82。

子指令（輸出都在 runs/b71_pool/emb/）：
  pool --enc E --tag T --rows all|sim [--sides opp fwd] [--budget-hours H]
      棋庫＝data/processed/train 中 hd<2 的盤（all：全部 100 萬盤；sim：只有 splits_v2 train split 玩家）。
      opp＝反色（對手那一方），fwd＝本人那一方（機制對照用）。先測 1 萬盤速度，全量超過預算就隨機抽樣（seed 71）並註明。
      → pool_<T>_<side>.npy（float16，未正規化）、pool_<T>_rows.npy（store 列號）
  eval --enc E --tag T --sets val test pub2 priv2 [--ref val=path ...] [--head]
      評分集 gallery／題目盤的本人與反色 embedding；--ref 給已存分數檔時檢查 prototype_scores 重現；--head 存 ArcFace 頭 max softmax。
      → eval_<T>_<set>.npz
  fox --enc E --tag T [--players 600 --games 10]
      對照組：野狐 600 人（seed 71）各隨機 10 盤，黑白混合（本人那一方）。→ fox_<T>.npz
"""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from gowho.data import GameStore
from gowho.localeval import LocalEvalSet
from gowho.moveseq.evaluation import EvalGames, GameBatch, prototype_scores
from gowho.moveseq.features import store_features
from gowho.moveseq.inference import embed_games, load_checkpoint
from gowho.moveseq.model import pad_games

R = Path("D:/Project/ai-cup-gowho")
OUT = R / "runs/b71_pool/emb"
SETS = {"val": ("data/interim/v2/eval_v2_big", "val"), "test": ("data/interim/v2/eval_v2_big", "test"),
        "pub2": ("data/interim/official2", "pub2"), "priv2": ("data/interim/official2", "priv2")}
BS, CHUNK = 512, 16384


def load(enc):
    p = Path(enc) if enc.endswith(".pt") else R / "runs" / enc / "final.pt"
    return load_checkpoint(p, torch.device("cuda"))


def embed_rows(model, store, rows, black, handicap, out=None, log_every=200_000):
    """store 列 rows 逐塊 embed；black／handicap 與 rows 對齊。回傳 (n, dim) float16。"""
    n = len(rows)
    if out is None:
        out = np.empty((n, 256), np.float16)
    t0, last = time.time(), 0
    for s in range(0, n, CHUNK):
        r = rows[s:s + CHUNK]
        mv = pad_games([store.moves(i) for i in r], model.max_moves)
        ft = store_features(store, r, model.exact_features, model.max_moves, None) if model.exact_features else None
        out[s:s + len(r)] = embed_games(model, mv, black[s:s + CHUNK], handicap[s:s + CHUNK], ft, batch_size=BS)
        if s + len(r) - last >= log_every or s + len(r) == n:
            last = s + len(r); el = time.time() - t0
            print(f"   {last:,}/{n:,}  {last / el:.0f} 盤/s  剩約 {(n - last) / max(last / el, 1e-9) / 60:.1f} 分", flush=True)
    return out


def cmd_pool(a):
    model = load(a.enc); store = GameStore.open(R / "data/processed/train"); meta = store.meta
    ok = (meta["hd"].to_numpy() < 2)
    if a.rows == "sim":
        sp = pd.read_csv(R / "data/interim/splits_v2.csv")
        train = np.zeros(store.n_players, bool); train[sp.loc[sp.split == "train", "player_idx"].to_numpy()] = True
        ok &= train[meta["player_idx"].to_numpy()]
    rows = np.flatnonzero(ok)
    if a.rows_from:  # 沿用另一個編碼器的棋庫列（含抽樣），再套 rows 篩選
        rows = np.intersect1d(np.load(OUT / f"pool_{a.rows_from}_rows.npy"), rows)
    own_black = (meta["color"] == "B").to_numpy(); hd1 = (meta["hd"] == 1).to_numpy()
    print(f"== pool {a.tag} rows={a.rows} from={a.rows_from}：{len(rows):,} 盤（hd<2）", flush=True)
    # 測速：前 1 萬盤（反色）
    probe = rows[:10_000]; t0 = time.time()
    embed_rows(model, store, probe, ~own_black[probe], hd1[probe], log_every=10**9); torch.cuda.synchronize()
    rate = len(probe) / (time.time() - t0)
    need_h = len(rows) * len(a.sides) / rate / 3600
    print(f"   測速 {rate:.0f} 盤/s → 全量 {len(a.sides)} 面約 {need_h:.2f} h（預算 {a.budget_hours} h）", flush=True)
    if need_h > a.budget_hours and not a.rows_from:
        keep = int(len(rows) * a.budget_hours / need_h)
        rows = np.sort(np.random.default_rng(71).choice(rows, keep, replace=False))
        print(f"   超過預算 → 隨機抽樣棋庫到 {keep:,} 盤（seed 71）", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"pool_{a.tag}_rows.npy", rows)
    for side in a.sides:
        black = ~own_black[rows] if side == "opp" else own_black[rows]
        out = np.lib.format.open_memmap(OUT / f"pool_{a.tag}_{side}.tmp.npy", mode="w+", dtype=np.float16, shape=(len(rows), 256))
        print(f"-- {side}", flush=True)
        embed_rows(model, store, rows, black, hd1[rows], out=out); out.flush(); del out
        (OUT / f"pool_{a.tag}_{side}.tmp.npy").replace(OUT / f"pool_{a.tag}_{side}.npy")
    print(f"-> pool_{a.tag}_*.npy", flush=True)


@torch.no_grad()
def headmax(model, x):
    W = torch.nn.functional.normalize(model.identity_head.weight.detach().float(), dim=1); out = []
    for i in range(0, len(x), 1024):
        e = torch.nn.functional.normalize(torch.as_tensor(x[i:i + 1024], device="cuda").float(), dim=1)
        out.append(torch.softmax(model.identity_head.scale * e @ W.T, 1).max(1).values.cpu().numpy())
    return np.concatenate(out)


def cmd_eval(a):
    model = load(a.enc); refs = dict(x.split("=", 1) for x in a.ref)
    flip = lambda b: GameBatch(b.moves, ~b.black, b.handicap, b.features)
    for name in a.sets:
        root, split = SETS[name]
        g = EvalGames.load(LocalEvalSet.at(R / root, split), model.exact_features, model.max_moves)
        fg, fq = g.gallery.embed(model, batch_size=256), g.queries.embed(model, batch_size=256)
        og, oq = flip(g.gallery).embed(model, batch_size=256), flip(g.queries).embed(model, batch_size=256)
        extra, diff = {}, np.nan
        if name in refs:
            ref = np.load(R / refs[name])
            assert (ref["question_ids"].astype(str) == g.question_ids.astype(str)).all()
            assert (ref["candidate_ids"].astype(str) == g.candidate_ids.astype(str)).all()
            s = prototype_scores(fg, g.gallery_owner, g.gallery.black, fq, g.query_question, g.queries.black, len(g.candidate_ids))
            diff = float(np.abs(s - ref["scores"]).max())
            print(f"[健全性] {a.tag} {name} 分數對已存 {refs[name]} 最大差 {diff:.2e}", flush=True)
        if a.head:
            extra = dict(hm_fwd_gal=headmax(model, fg), hm_opp_gal=headmax(model, og), hm_fwd_q=headmax(model, fq), hm_opp_q=headmax(model, oq))
        # gal_moves／q_moves 給 judge 做手順雜湊比對（棋庫不得含評分集的盤）
        np.savez(OUT / f"eval_{a.tag}_{name}.npz", fwd_gal=fg, fwd_q=fq, opp_gal=og, opp_q=oq,
                 gal_owner=g.gallery_owner, gal_black=g.gallery.black, gal_hd1=g.gallery.handicap,
                 q_question=g.query_question, q_black=g.queries.black, q_hd1=g.queries.handicap,
                 gal_moves=g.gallery.moves, q_moves=g.queries.moves,
                 qids=g.question_ids.astype(str), cids=g.candidate_ids.astype(str), nq=g.query_sizes,
                 check_maxdiff=diff, **extra)
        print(f"-> eval_{a.tag}_{name}.npz（gallery {len(fg):,}、題目盤 {len(fq):,}）", flush=True)


def cmd_fox(a):
    model = load(a.enc); store = GameStore.open(R / "data/processed/fox"); meta = store.meta
    rng = np.random.default_rng(71); by = store.player_indices()
    elig = np.array([p for p, r in by.items() if len(r) >= a.games])
    players = np.sort(rng.choice(elig, a.players, replace=False))
    rows = np.concatenate([np.sort(rng.choice(by[p], a.games, replace=False)) for p in players])
    owner = np.repeat(np.arange(a.players), a.games)
    black = (meta["color"].to_numpy()[rows] == "B")
    hd1 = (meta["hd"].to_numpy()[rows] == 1) if "hd" in meta.columns else np.zeros(len(rows), bool)
    e = embed_rows(model, store, rows, black, hd1, out=np.empty((len(rows), 256), np.float16))
    np.savez(OUT / f"fox_{a.tag}.npz", emb=e, rows=rows, owner=owner, black=black, players=players)
    print(f"-> fox_{a.tag}.npz（{a.players} 人 × {a.games} 盤，黑 {black.mean():.2f}）", flush=True)


ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("pool"); p.add_argument("--enc", required=True); p.add_argument("--tag", required=True)
p.add_argument("--rows", choices=("all", "sim"), required=True); p.add_argument("--sides", nargs="+", default=["opp"])
p.add_argument("--budget-hours", type=float, default=2.0); p.add_argument("--rows-from")
p = sub.add_parser("eval"); p.add_argument("--enc", required=True); p.add_argument("--tag", required=True)
p.add_argument("--sets", nargs="+", required=True); p.add_argument("--ref", nargs="*", default=[]); p.add_argument("--head", action="store_true")
p = sub.add_parser("fox"); p.add_argument("--enc", required=True); p.add_argument("--tag", required=True)
p.add_argument("--players", type=int, default=600); p.add_argument("--games", type=int, default=10)
a = ap.parse_args(); t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
{"pool": cmd_pool, "eval": cmd_eval, "fox": cmd_fox}[a.cmd](a)
print(f"({time.time() - t0:.0f}s)", flush=True)
