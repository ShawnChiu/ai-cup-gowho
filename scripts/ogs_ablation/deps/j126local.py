"""B126 對手錨定段位先驗接在 B104 上的判讀（CPU、只讀）。規則見同目錄 RULES.md（計算前寫，不改）。

B104 = F_r（mix(ens10, rr10, 0.25)）→ 兩格 Sinkhorn t=0.03 λ=5 → B101 A（cat＋執色、C=0.03、5 類 LR、a=0.5）。
候選 = F_r + w·sd(F_r)·term，其他不變。helper 照抄 runs/b62_twoslot/judge.py、runs/b101_post/judge101.py。

    python judge126.py            → 判讀（val、b93test、test）
"""
import math
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, "D:/Project/ai-cup-gowho/src")
from gowho.ensemble import RANK_POINTS, official_points, one_per_player_samples, sinkhorn_capped  # noqa: E402

REPO = "D:/Project/ai-cup-gowho/"
TR = "/tmp/claude-1000/-home-shawn-Projects-ai-cup-gowho/91cda2a7-6a6f-4065-9baa-77487df5f664/scratchpad/trainer/"
E94 = REPO + "runs/b94_seqonly/"
TWO, A_RR, A_LR, C_LR, PS, MAIN = (0.03, 5.0), 0.25, 0.5, 0.03, (0.0, 0.08, 0.1), 0.08
ALPHA, W = 0.5, 0.5
R = 10
SPLITS = {
    "val": dict(ev="data/interim/v2/eval_v2_big/val", ens=E94 + "ens10_val.npz", rr=E94 + "rr10_val.npz",
                emb={"b63c": REPO + "runs/b71_pool/emb/eval_b63c_val.npz", "b80": REPO + "runs/b71_pool/emb/eval_b80val_val.npz"},
                ref94=(0.8490, 0.8303, 0.8249), ref104=(0.8487, 0.8351, 0.8306)),
    "b93test": dict(ev="data/interim/v2/eval_v2_b93/test", ens=E94 + "ens10_b93test.npz", rr=E94 + "rr10_b93test.npz",
                    emb={"b63c": REPO + "runs/b98_lcls/emb/eval_b63c_b93test.npz", "b80": REPO + "runs/b98_lcls/emb/eval_b80enr_b93test.npz"},
                    ref94=(0.8352, 0.8104, 0.8123), ref104=(0.8374, 0.8193, 0.8218)),
    "test": dict(ev="data/interim/v2/eval_v2_big/test", ens=E94 + "ens10_test.npz", rr=E94 + "rr10_test.npz",
                 emb={"b63c": REPO + "runs/b71_pool/emb/eval_b63c_test.npz", "b80": REPO + "runs/b71_pool/emb/eval_b80test_test.npz"},
                 ref94=(0.8336, 0.8190, 0.8164), ref104=(0.8344, 0.8256, 0.8235)),
}


# ---------------- helpers（runs/b62_twoslot/judge.py 原樣）
def aligned(path, qids, cids):
    f = np.load(path)
    r = {q: i for i, q in enumerate(f["question_ids"].astype(str))}
    k = {c: i for i, c in enumerate(f["candidate_ids"].astype(str))}
    return f["scores"][np.ix_([r[q] for q in qids], [k[c] for c in cids])]


def mix(E, rr, a):
    m = ~np.isnan(rr)
    z = (rr - rr[m].mean()) / rr[m].std()
    z = np.where(m, z, np.nanmin(np.where(m, z, np.nan), 1, keepdims=True))
    F = E + a * z
    return F * (E.std() / F.std())


def val_of(tc, mask=None):
    tot, cnt = tc
    m = cnt > 0 if mask is None else (cnt > 0) & mask
    return tot[m].sum() / cnt[m].sum()


def paired_sd(tb, ta, truth, B=2000, seed=123):
    cnt = ta[1]
    qs = {p: np.flatnonzero(truth == p) for p in np.unique(truth[cnt > 0])}
    players = np.array(list(qs))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(B):
        idx = np.concatenate([qs[p] for p in rng.choice(players, len(players))])
        d.append(ta[0][idx].sum() / cnt[idx].sum() - tb[0][idx].sum() / cnt[idx].sum())
    return float(np.std(d))


def dup_samples(sizes, truth, p, n_samples=40, per_size=100, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_samples):
        picked, used, pset = [], set(), set()
        for k in rng.permutation([1, 2, 3, 5] * per_size):
            pool = np.flatnonzero(sizes == k)
            want_dup = used and rng.random() < p
            for _try in range(5000):
                i = rng.choice(pool)
                if i in pset:
                    continue
                if (truth[i] in used) == bool(want_dup):
                    break
            else:
                while True:
                    i = rng.choice(pool)
                    if truth[i] not in used and i not in pset:
                        break
            picked.append(i)
            pset.add(i)
            used.add(truth[i])
        out.append(np.array(picked))
    return out


def post(S, t, lam):
    c = S.shape[1]
    out = sinkhorn_capped(np.hstack([S, S - lam * t]), t)
    return np.logaddexp(out[:, :c], out[:, c:])


def l2(x):
    x = x.astype(np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def z5(x):
    s = x.std(1, keepdims=True)
    s[s < 1e-12] = 1.0
    return (x - x.mean(1, keepdims=True)) / s


# ---------------- 前 5 名 LR（runs/b101_post/judge101.py 的 _local_sets）
_W = {}


def _init(G, Q, owner, qq, nq_rows):
    _W.update(G=G, Q=Q)
    _W["by_owner"] = [np.flatnonzero(owner == k) for k in range(int(owner.max()) + 1)]
    _W["by_q"] = [np.flatnonzero(qq == i) for i in range(nq_rows)]


def _local_sets(items):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    warnings.simplefilter("ignore", ConvergenceWarning)
    G, Q = _W["G"], _W["Q"]
    out = np.zeros((len(items), 5))
    for j, (i, cs) in enumerate(items):
        rows = [_W["by_owner"][k] for k in cs]
        X = G[np.concatenate(rows)]
        y = np.repeat(np.arange(5), [len(r) for r in rows])
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-8] = 1.0
        clf = LogisticRegression(C=C_LR, max_iter=300, solver="lbfgs").fit((X - mu) / sd, y)
        out[j] = clf.predict_log_proba((Q[_W["by_q"][i]] - mu) / sd).sum(0)
    return out


def local_sets(D, keys, cache, procs=4):
    todo = sorted(k for k in keys if k not in cache)
    if todo:
        chunks = [c for c in np.array_split(np.arange(len(todo)), procs * 8) if len(c)]
        with Pool(procs, initializer=_init, initargs=(D["G"], D["Q"], D["owner"], D["qq"], len(D["qids"]))) as p:
            res = p.map(_local_sets, [[todo[k] for k in c] for c in chunks])
        g = np.vstack(res)
        for n, k in enumerate(todo):
            cache[k] = dict(zip(k[1], g[n]))
    return cache


# ---------------- 對手錨定段位
def train_classes(meta):
    held = set()
    for s in ("val", "test"):
        held |= set(pd.read_csv(REPO + f"data/interim/v2/eval_v2_big/{s}/candidates.csv")["player_id"])
    players = meta.groupby("player_idx").agg(pid=("player_id", "first"), rank_idx=("rank_idx", "first"))
    train = players[~players["pid"].isin(held)].sort_index()
    assert len(train) == 6807
    return train


def make_head():
    import torch

    ckpt = torch.load(REPO + "runs/moveseq_nextmove_arc12/final.pt", map_location="cpu", weights_only=False)
    W_ = ckpt["state"]["identity_head.weight"].float().numpy()[:6807]
    return W_ / np.linalg.norm(W_, axis=1, keepdims=True)


def opp_rank_dist(opp, Wc, onehot):
    x = opp / np.linalg.norm(opp, axis=1, keepdims=True)
    out = np.zeros((len(x), R))
    conf = np.zeros(len(x))
    for s in range(0, len(x), 2048):
        lg = 32.0 * (x[s:s + 2048] @ Wc.T)
        lg -= lg.max(1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(1, keepdims=True)
        out[s:s + 2048] = p @ onehot
        conf[s:s + 2048] = p.max(1)
    return out, conf


def kernel_from_heads(meta, train):
    h = np.load(REPO + "runs/b120_opplabel/heads.npz")
    a, rows = h["a_opp"], h["a_opp_rows"]
    mx, am = a[0], a[1].astype(np.int64)
    pidx = meta["player_idx"].to_numpy()[rows]
    cls_of = {p: i for i, p in enumerate(train.index.to_numpy())}
    assert all(p in cls_of for p in np.unique(pidx)), "(a) 的擁有者應該都是 train 類別"
    own_rank = meta["rank_idx"].to_numpy()[rows]
    opp_rank = train["rank_idx"].to_numpy()[am]
    black = (meta["color"].to_numpy()[rows] == "B")
    hd1 = (meta["hd"].to_numpy()[rows] == 1)
    typ = np.where(hd1, np.where(black, 1, 2), 0)
    lab = mx >= 0.9
    d = own_rank - opp_rank
    K = np.ones((3, 2 * R - 1))
    for t in range(3):
        m = lab & (typ == t)
        K[t] += np.bincount(d[m] + R - 1, minlength=2 * R - 1)
    n = [int((lab & (typ == t)).sum()) for t in range(3)]
    return K / K.sum(1, keepdims=True), n


def kernel_from_gallery(emb, c_rank_true, Wc, onehot):
    dist, conf = opp_rank_dist(emb["opp_gal"], Wc, onehot)
    lab = conf >= 0.9
    d = c_rank_true[emb["gal_owner"]] - dist.argmax(1)
    typ = np.where(emb["gal_hd1"], np.where(emb["gal_black"], 1, 2), 0)
    K = np.ones((3, 2 * R - 1))
    for t in range(3):
        m = lab & (typ == t)
        K[t] += np.bincount(d[m] + R - 1, minlength=2 * R - 1)
    return K / K.sum(1, keepdims=True)


def game_lik(dist, hd1, black, K):
    typ = np.where(hd1, np.where(black, 1, 2), 0)
    out = np.zeros((len(dist), R))
    for r in range(R):
        idx = r - np.arange(R) + R - 1
        out[:, r] = (dist * K[typ][:, idx]).sum(1)
    return out


def posterior(lik, groups, n, alpha):
    logp = np.zeros((n, R))
    np.add.at(logp, groups, alpha * np.log(lik + 1e-12))
    logp -= logp.max(1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(1, keepdims=True)


def rank_term(emb, K, n_c, n_q, Wc, onehot, alpha=ALPHA):
    g_dist, g_conf = opp_rank_dist(emb["opp_gal"], Wc, onehot)
    q_dist, q_conf = opp_rank_dist(emb["opp_q"], Wc, onehot)
    Pc = posterior(game_lik(g_dist, emb["gal_hd1"], emb["gal_black"], K), emb["gal_owner"], n_c, alpha)
    Pq = posterior(game_lik(q_dist, emb["q_hd1"], emb["q_black"], K), emb["q_question"], n_q, alpha)
    pi = Pc.mean(0)
    term = np.log(Pq @ Pc.T + 1e-12) - np.log(Pq @ pi + 1e-12)[:, None]
    return term, Pc, Pq, g_conf, q_conf


# ---------------- 一個評分集
def load(split):
    c = SPLITS[split]
    d = np.load(c["ens"])
    qids, cids = d["question_ids"].astype(str), d["candidate_ids"].astype(str)
    Fr = mix(aligned(c["ens"], qids, cids), aligned(c["rr"], qids, cids), A_RR)
    ans = pd.read_csv(REPO + c["ev"] + "/answers.csv").set_index("question_id")
    pos = {x: i for i, x in enumerate(cids)}
    truth = np.array([pos[p] for p in ans.loc[qids, "player_id"].astype(str)])
    nq = pd.read_csv(REPO + c["ev"] + "/questions.csv", usecols=["question_id", "num_games"]).set_index("question_id")["num_games"].loc[qids].to_numpy()
    subs = {0.0: one_per_player_samples(nq, truth, seed=1), 0.08: dup_samples(nq, truth, 0.08), 0.1: dup_samples(nq, truth, 0.1)}
    em = {k: np.load(p, allow_pickle=True) for k, p in c["emb"].items()}
    e0 = em["b63c"]
    for k, e in em.items():
        assert (e["qids"].astype(str) == qids).all() and (e["cids"].astype(str) == cids).all(), k
        for f in ("gal_owner", "gal_black", "q_question", "q_black"):
            assert (e[f] == e0[f]).all(), (k, f)
    gb, qb = e0["gal_black"].astype(np.float64)[:, None], e0["q_black"].astype(np.float64)[:, None]
    G = np.hstack([l2(em["b63c"]["fwd_gal"]), l2(em["b80"]["fwd_gal"]), gb])
    Q = np.hstack([l2(em["b63c"]["fwd_q"]), l2(em["b80"]["fwd_q"]), qb])
    return dict(qids=qids, cids=cids, Fr=Fr, truth=truth, nq=nq, subs=subs, G=G, Q=Q, owner=e0["gal_owner"],
                qq=e0["q_question"], emb=e0, cfg=c)


def run_pipeline(D, S, cache, ps=PS):
    """B104：每組兩格 → 前 5 名 LR 重排。回傳 {p: (tot, cnt)}、{p: (top1 tot, cnt)}。"""
    truth = D["truth"]
    posts = {}
    keys = set()
    for p in ps:
        lst = []
        for s in D["subs"][p]:
            P = post(S[s], *TWO)
            t5 = np.argsort(-P, 1, kind="stable")[:, :5]
            lst.append((t5, np.take_along_axis(P, t5, 1)))
            keys |= {(i, tuple(sorted(c))) for i, c in zip(s, t5)}
        posts[p] = lst
    local_sets(D, keys, cache)
    res, res94, top1 = {}, {}, {}
    for p in ps:
        tot = np.zeros(len(truth)); cnt = np.zeros(len(truth)); tot94 = np.zeros(len(truth)); hit = np.zeros(len(truth))
        for s, (t5, P5) in zip(D["subs"][p], posts[p]):
            g = np.array([[cache[(i, tuple(sorted(c)))][k] for k in c] for i, c in zip(s, t5)])
            key = z5(P5) + A_LR * z5(g)
            order = np.take_along_axis(t5, np.argsort(-key, 1, kind="stable"), 1)
            np.add.at(tot, s, ((order == truth[s][:, None]) * RANK_POINTS).sum(1))
            np.add.at(tot94, s, ((t5 == truth[s][:, None]) * RANK_POINTS).sum(1))
            np.add.at(cnt, s, 1)
            np.add.at(hit, s, (order[:, 0] == truth[s]).astype(float))
        res[p], res94[p], top1[p] = (tot, cnt), (tot94, cnt), (hit, cnt)
    return res, res94, top1


def main():
    t0 = time.time()
    meta = pd.read_parquet(REPO + "data/processed/train/meta.parquet")
    train = train_classes(meta)
    Wc = make_head()
    onehot = np.eye(R)[train["rank_idx"].to_numpy()]
    rank_of_pid = meta.groupby("player_id")["rank_idx"].first()
    K, nk = kernel_from_heads(meta, train)
    names = ("互先", "讓先執黑", "讓先執白")
    print(f"配對核（訓練資料 (a)，max≥0.9，盤數 {nk}）：" + "；".join(
        f"{names[t]} P(d=-2..+2)={K[t][R - 3:R + 2].round(3).tolist()} 平均 {(K[t] * np.arange(-R + 1, R)).sum():+.2f}" for t in range(3)), flush=True)
    summary = {}
    for split in ("val", "b93test", "test"):
        D = load(split)
        e = D["emb"]
        c_rank_true = rank_of_pid.loc[D["cids"]].to_numpy()
        term, Pc, Pq, g_conf, q_conf = rank_term(e, K, len(D["cids"]), len(D["qids"]), Wc, onehot)
        sdF = D["Fr"].std()
        cache = {}
        base, base94, top_b = run_pipeline(D, D["Fr"], cache)
        for p, r104, r94 in zip(PS, D["cfg"]["ref104"], D["cfg"]["ref94"]):
            print(f"   [{split}] 自我檢查 p={p}: B94 {val_of(base94[p]):.4f}（應 {r94}）B104 {val_of(base[p]):.4f}（應 {r104}）", flush=True)
            assert abs(val_of(base[p]) - r104) <= 1e-4 + 5e-5 and abs(val_of(base94[p]) - r94) <= 1e-4 + 5e-5, "沒有重現 → 停"
        cand, cand94, top_c = run_pipeline(D, D["Fr"] + W * sdF * term, cache)
        q_true = c_rank_true[D["truth"]]
        print(f"== {split}（{time.time() - t0:.0f}s）：候選人段位 MAP ±1 {np.mean(np.abs(Pc.argmax(1) - c_rank_true) <= 1):.3f}、"
              f"題目 ±1 {np.mean(np.abs(Pq.argmax(1) - q_true) <= 1):.3f}（1 盤題 {np.mean((np.abs(Pq.argmax(1) - q_true) <= 1)[D['nq'] == 1]):.3f}）；"
              f"對手 max≥0.7 覆蓋 gallery {np.mean(g_conf >= 0.7):.3f}、題目盤 {np.mean(q_conf >= 0.7):.3f}", flush=True)
        out = {}
        for p in PS:
            d = val_of(cand[p]) - val_of(base[p])
            sd = paired_sd(base[p], cand[p], D["truth"])
            d94 = val_of(cand94[p]) - val_of(base94[p])
            out[p] = (d, sd)
            by = "  ".join(f"{k}盤 {val_of(cand[p], D['nq'] == k) - val_of(base[p], D['nq'] == k):+.4f}" for k in (1, 2, 3, 5))
            t1 = val_of(top_c[p]) - val_of(top_b[p])
            print(f"   {split} p={p}: B104 {val_of(base[p]):.4f} → {val_of(cand[p]):.4f}  差 {d:+.4f}  成對 sd {sd:.4f}"
                  f"  ±2sd [{d - 2 * sd:+.4f}, {d + 2 * sd:+.4f}] | 不接 LR（B94）差 {d94:+.4f} | top-1 {t1:+.4f} | {by}", flush=True)
        summary[split] = out
        if split != "val":
            # 只描述：探索版配對核（模擬集 gallery 交叉估）
            other = "test" if split == "val" else "val"
            eo = np.load(SPLITS[other]["emb"]["b63c"], allow_pickle=True)
            Kx = kernel_from_gallery(eo, rank_of_pid.loc[eo["cids"].astype(str)].to_numpy(), Wc, onehot)
            tx = rank_term(e, Kx, len(D["cids"]), len(D["qids"]), Wc, onehot)[0]
            cx, _, _ = run_pipeline(D, D["Fr"] + W * sdF * tx, cache, ps=(MAIN,))
            print(f"   [描述] {split} 探索版配對核（{other} gallery）p=0.08 差 {val_of(cx[MAIN]) - val_of(base[MAIN]):+.4f}", flush=True)
    dv, sdv = summary["val"][MAIN]
    dt, sdt = summary["b93test"][MAIN]
    need_v = max(0.005, math.ceil(2 * sdv * 1000) / 1000)
    need_t = max(0.005, math.ceil(2 * sdt * 1000) / 1000)
    ok_v = dv >= need_v
    ok_t = dt >= need_t and summary["b93test"][0.0][0] >= 0 and summary["b93test"][0.1][0] >= 0
    print(f"val p=0.08 差 {dv:+.4f} 門檻 {need_v:+.4f} → {'過' if ok_v else '未過'}；"
          f"b93 p=0.08 差 {dt:+.4f} 門檻 {need_t:+.4f}、p=0 {summary['b93test'][0.0][0]:+.4f}、p=0.1 {summary['b93test'][0.1][0]:+.4f} → {'過' if ok_t else '未過'}")
    concl = "採用" if ok_v and ok_t else ("方向為正但未確認" if dv > 0 and dt > 0 else "無差異／無效")
    print(f"結論：{concl}（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
