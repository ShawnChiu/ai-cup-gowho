"""#146／#147（之後 #148）共用：B104 流程與評分，照抄訓練機的 runs/b62_twoslot、b98_lcls、b101_post、b104_recheck。

B104：F_r＝mix(ens10, rr10, 0.25) → 新項 F''＝mix(F_r, X, b) → 每組抽樣兩格 Sinkhorn（t=0.03、λ=5）
→ Sinkhorn 後前 5 名用這 5 人 gallery 逐盤 embedding（cat：B63c、B80_enr 各自 L2 並排＋執色）訓 5 類 LR（C=0.03）
→ 前 5 名內依 z(P)+0.5·z(g) 重排。LR 特徵用訓練機存的向量（和 B104 完全相同）。
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # LR 子行程與抽樣執行緒各自單執行緒，不搶 CPU
import math, pickle, time, warnings
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from gowho.ensemble import RANK_POINTS, official_points, one_per_player_samples, sinkhorn_capped
from gowho.moveseq.evaluation import prototype_scores

ROOT = Path(os.environ.get("GOWHO_ROOT", "/home/shawn/Projects/ai_cup_gowho"))
CACHE = Path(os.environ.get("GOWHO_CACHE", str(ROOT / "runs/lr_cache"))); CACHE.mkdir(parents=True, exist_ok=True)
TWO, A_RR, A_LR, C_LR, PS, MAIN = (0.03, 5.0), 0.25, 0.5, 0.03, (0.0, 0.08, 0.1), 0.08
E94 = ROOT / "runs/b94_seqonly"
SPLITS = {
    "val": dict(ev="data/interim/v2/eval_v2_big/val", ens=E94 / "ens10_val.npz", rr=E94 / "rr10_val.npz",
                emb={"b63c": ROOT / "runs/b71_pool/emb/eval_b63c_val.npz", "b80enr": ROOT / "runs/b71_pool/emb/eval_b80val_val.npz"},
                scores={"b63c": ROOT / "runs/moveseq_nextmove_arc12/scores_v2big.npz", "b80enr": ROOT / "runs/b80_hd1_val_s300/scores_v2big.npz"},
                ref=(0.8487, 0.8351, 0.8306)),
    "b93test": dict(ev="data/interim/v2/eval_v2_b93/test", ens=E94 / "ens10_b93test.npz", rr=E94 / "rr10_b93test.npz",
                    emb={"b63c": ROOT / "runs/b98_lcls/emb/eval_b63c_b93test.npz", "b80enr": ROOT / "runs/b98_lcls/emb/eval_b80enr_b93test.npz"},
                    scores={"b63c": ROOT / "runs/b93_newtest/scores_b63c_test.npz", "b80enr": ROOT / "runs/b93_newtest/scores_b80enr_test.npz"},
                    ref=(0.8374, 0.8193, 0.8218)),
    "test": dict(ev="data/interim/v2/eval_v2_big/test", ens=E94 / "ens10_test.npz", rr=E94 / "rr10_test.npz",
                 emb={"b63c": ROOT / "runs/b71_pool/emb/eval_b63c_test.npz", "b80enr": ROOT / "runs/b71_pool/emb/eval_b80test_test.npz"},
                 scores={"b63c": ROOT / "runs/moveseq_nextmove_arc12/scores_v2big_test.npz", "b80enr": ROOT / "runs/b80_hd1_test_s300/scores_v2big_test.npz"},
                 ref=(0.8344, 0.8256, 0.8235)),
}
MEMBERS = ("b63c", "b80enr")
tpool = ThreadPoolExecutor(4)


# ---- b62_twoslot/judge.py
def aligned(path, qids, cids):
    f = np.load(path); r = {q: i for i, q in enumerate(f["question_ids"].astype(str))}
    k = {c: i for i, c in enumerate(f["candidate_ids"].astype(str))}
    return f["scores"][np.ix_([r[q] for q in qids], [k[c] for c in cids])]


def mix(E, rr, a):
    m = ~np.isnan(rr); z = (rr - rr[m].mean()) / rr[m].std()
    z = np.where(m, z, np.nanmin(np.where(m, z, np.nan), 1, keepdims=True))
    F = E + a * z
    return F * (E.std() / F.std())


def val_of(tc, mask=None):
    tot, cnt = tc; m = cnt > 0 if mask is None else (cnt > 0) & mask
    return tot[m].sum() / cnt[m].sum()


def paired_sd(tb, ta, truth, B=2000, seed=123):
    cnt = ta[1]; qs = {p: np.flatnonzero(truth == p) for p in np.unique(truth[cnt > 0])}
    players = np.array(list(qs)); rng = np.random.default_rng(seed); d = []
    for _ in range(B):
        idx = np.concatenate([qs[p] for p in rng.choice(players, len(players))])
        d.append(ta[0][idx].sum() / cnt[idx].sum() - tb[0][idx].sum() / cnt[idx].sum())
    return float(np.std(d))


def dup_samples(sizes, truth, p, n_samples=40, per_size=100, seed=1):
    rng = np.random.default_rng(seed); out = []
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
            picked.append(i); pset.add(i); used.add(truth[i])
        out.append(np.array(picked))
    return out


def post(S, t, lam):
    c = S.shape[1]
    out = sinkhorn_capped(np.hstack([S, S - lam * t]), t)
    return np.logaddexp(out[:, :c], out[:, c:])


# ---- b98_lcls/judge98.py、b101_post/judge101.py
def l2(x):
    x = x.astype(np.float64); return x / np.linalg.norm(x, axis=1, keepdims=True)


def z5(x):
    s = x.std(1, keepdims=True); s[s < 1e-12] = 1.0
    return (x - x.mean(1, keepdims=True)) / s


_W = {}


def _init(G, Q, owner, qq, nq_rows):
    _W.update(G=G, Q=Q)
    _W["by_owner"] = [np.flatnonzero(owner == k) for k in range(int(owner.max()) + 1)]
    _W["by_q"] = [np.flatnonzero(qq == i) for i in range(nq_rows)]


def _local_sets(items):
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    warnings.simplefilter("ignore", ConvergenceWarning)
    G, Q = _W["G"], _W["Q"]; out = np.zeros((len(items), 5))
    for j, (i, cs) in enumerate(items):
        rows = [_W["by_owner"][k] for k in cs]
        X = G[np.concatenate(rows)]; y = np.repeat(np.arange(5), [len(r) for r in rows])
        mu, sd = X.mean(0), X.std(0); sd[sd < 1e-8] = 1.0
        clf = LogisticRegression(C=C_LR, max_iter=300, solver="lbfgs").fit((X - mu) / sd, y)
        out[j] = clf.predict_log_proba((Q[_W["by_q"][i]] - mu) / sd).sum(0)
    return out


class Split:
    """一個評分集：B104 的 F_r、答案、抽樣、LR 特徵與 LR 快取。"""

    def __init__(self, name):
        c = SPLITS[name]; self.name = name; self.ref = c["ref"]
        d = np.load(c["ens"]); self.qids, self.cids = d["question_ids"].astype(str), d["candidate_ids"].astype(str)
        self.E = aligned(c["ens"], self.qids, self.cids)
        self.Fr = mix(self.E, aligned(c["rr"], self.qids, self.cids), A_RR)
        ans = pd.read_csv(ROOT / c["ev"] / "answers.csv").set_index("question_id"); pos = {x: i for i, x in enumerate(self.cids)}
        self.truth = np.array([pos[p] for p in ans.loc[self.qids, "player_id"].astype(str)])
        self.nq = pd.read_csv(ROOT / c["ev"] / "questions.csv", usecols=["question_id", "num_games"]).set_index("question_id")["num_games"].loc[self.qids].to_numpy()
        self.subs = {0.0: one_per_player_samples(self.nq, self.truth, seed=1), 0.08: dup_samples(self.nq, self.truth, 0.08),
                     0.1: dup_samples(self.nq, self.truth, 0.1)}
        em = {k: np.load(p) for k, p in c["emb"].items()}; e0 = em["b63c"]; self.layout = e0
        for k, e in em.items():
            assert (e["qids"].astype(str) == self.qids).all() and (e["cids"].astype(str) == self.cids).all(), k
            for f in ("gal_owner", "gal_black", "q_question", "q_black"):
                assert (e[f] == e0[f]).all(), (k, f)
        gb, qb = e0["gal_black"].astype(np.float64)[:, None], e0["q_black"].astype(np.float64)[:, None]
        self.G = np.hstack([l2(em["b63c"]["fwd_gal"]), l2(em["b80enr"]["fwd_gal"]), gb])
        self.Q = np.hstack([l2(em["b63c"]["fwd_q"]), l2(em["b80enr"]["fwd_q"]), qb])
        self.owner, self.qq = e0["gal_owner"], e0["q_question"]
        qb_by_q = pd.Series(e0["q_black"].astype(int)).groupby(e0["q_question"]).mean().to_numpy()
        self.qcolour = np.where(qb_by_q == 1, "黑", np.where(qb_by_q == 0, "白", "混"))
        self.cache_path = CACHE / f"gd_{name}.pkl"
        self.gd = pickle.load(open(self.cache_path, "rb")) if self.cache_path.exists() else {}
        self.stored_scores = c["scores"]

    # -- 新項的分數
    def member_scores(self, gal, q):
        e = self.layout
        return prototype_scores(gal, e["gal_owner"], e["gal_black"], q, e["q_question"], e["q_black"], len(self.cids)).astype(np.float64)

    # -- LR
    def ensure_lr(self, keys, procs=4):
        todo = sorted(k for k in keys if k not in self.gd)
        if not todo:
            return 0
        t0 = time.time(); chunks = [c for c in np.array_split(np.arange(len(todo)), procs * 8) if len(c)]
        ctx = mp.get_context("fork")
        with ctx.Pool(procs, initializer=_init, initargs=(self.G, self.Q, self.owner, self.qq, len(self.qids))) as p:
            res = p.map(_local_sets, [[todo[k] for k in c] for c in chunks])
        g = np.vstack(res)
        for n, k in enumerate(todo):
            self.gd[k] = dict(zip(k[1], g[n]))
        pickle.dump(self.gd, open(self.cache_path, "wb"))
        print(f"      [LR] 新訓 {len(todo)} 個（題目, 5 人）（{time.time() - t0:.0f}s，快取共 {len(self.gd)}）", flush=True)
        return len(todo)

    def posts(self, S, p):
        def one(s):
            P = post(S[s], *TWO); t5 = np.argsort(-P, 1, kind="stable")[:, :5]
            return t5, np.take_along_axis(P, t5, 1)
        return list(tpool.map(one, self.subs[p]))

    def evaluate(self, S, ps=PS):
        """B104 流程（S＝Sinkhorn 前分數）→ {p: (tot, cnt)}，另回傳每題 top-1 命中（Sinkhorn＋LR 後）。"""
        res, hit = {}, {}
        for p in ps:
            pl = self.posts(S, p)
            self.ensure_lr({(i, tuple(sorted(c))) for s, (t5, _) in zip(self.subs[p], pl) for i, c in zip(s, t5)})
            tot = np.zeros(len(self.truth)); cnt = np.zeros(len(self.truth)); h1 = np.zeros(len(self.truth))
            for s, (t5, P5) in zip(self.subs[p], pl):
                g = np.array([[self.gd[(i, tuple(sorted(c)))][k] for k in c] for i, c in zip(s, t5)])
                key = z5(P5) + A_LR * z5(g); order = np.take_along_axis(t5, np.argsort(-key, 1, kind="stable"), 1)
                tr = self.truth[s]
                np.add.at(tot, s, ((order == tr[:, None]) * RANK_POINTS).sum(1)); np.add.at(cnt, s, 1)
                np.add.at(h1, s, (order[:, 0] == tr).astype(float))
            res[p] = (tot, cnt); hit[p] = h1
        return res, hit


def gz(x):
    return (x - x.mean()) / x.std()


def greedy_top1(S, truth):
    return float((S.argmax(1) == truth).mean())


def row_pearson(A, B):
    a = A - A.mean(1, keepdims=True); b = B - B.mean(1, keepdims=True)
    return float(((a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))).mean())


def need_of(sd):
    return max(0.003, math.ceil(2 * sd * 1000 - 1e-9) / 1000)


def diff_table(sp, base, cand, ps=PS):
    out = {}
    for p in ps:
        d = val_of(cand[p]) - val_of(base[p]); sd = paired_sd(base[p], cand[p], sp.truth); out[p] = (d, sd)
        print(f"   {sp.name} p={p}: {val_of(base[p]):.4f} → {val_of(cand[p]):.4f}  差 {d:+.4f}  成對 sd {sd:.4f}  ±2sd [{d - 2 * sd:+.4f}, {d + 2 * sd:+.4f}]", flush=True)
    return out


def describe_breakdown(sp, base, cand, p=MAIN):
    parts = [f"{k} 盤 {val_of(cand[p], sp.nq == k) - val_of(base[p], sp.nq == k):+.4f}" for k in sorted(set(sp.nq))]
    cols = [f"{c} {val_of(cand[p], sp.qcolour == c) - val_of(base[p], sp.qcolour == c):+.4f}（{(sp.qcolour == c).sum()} 題）"
            for c in ("黑", "白", "混") if (sp.qcolour == c).any()]
    print(f"   [描述 {sp.name} p={p}] 依盤數：" + "  ".join(parts) + "；依題目執色：" + "  ".join(cols), flush=True)
