"""探索（非正式判讀）：對手社群分數疊在 B126 上。w 只在 val 選；test、b93test 只看選中的 w。"""
import sys, time
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, "D:/Project/ai-cup-gowho/runs/b116_rerank_enroll")
import j126local as J

def build_graph(meta, train, tau=0.9):
    T = len(train)
    cls = np.full(meta.player_idx.max() + 1, -1); cls[train.index.to_numpy()] = np.arange(T)
    h = np.load(J.REPO + "runs/b120_opplabel/heads.npz")
    a, rows = h["a_opp"], h["a_opp_rows"]
    own = cls[meta.player_idx.to_numpy()[rows]]
    k = a[0] >= tau
    A = sp.coo_matrix((np.ones(k.sum()), (own[k], a[1][k].astype(int))), shape=(T, T)).tocsr()
    A = A + A.T
    deg = np.asarray(A.sum(1)).ravel()
    return sp.diags(1 / np.maximum(deg, 1)) @ A

def opp_top(opp, Wc, scale=32.0):
    x = opp / np.linalg.norm(opp, axis=1, keepdims=True)
    mx = np.zeros(len(x)); am = np.zeros(len(x), int)
    for s in range(0, len(x), 2048):
        lg = scale * (x[s:s + 2048] @ Wc.T); lg -= lg.max(1, keepdims=True)
        p = np.exp(lg); p /= p.sum(1, keepdims=True)
        mx[s:s + 2048] = p.max(1); am[s:s + 2048] = p.argmax(1)
    return mx, am

def comm_term(e, An, Wc, n_c, n_q, th=0.5):
    T = An.shape[0]
    mg, ag = opp_top(e["opp_gal"], Wc); mq, aq = opp_top(e["opp_q"], Wc)
    tg, tq = mg >= th, mq >= th
    Og = sp.coo_matrix((mg[tg], (e["gal_owner"][tg], ag[tg])), shape=(n_c, T)).tocsr()
    Oq = sp.coo_matrix((mq[tq], (e["q_question"][tq], aq[tq])), shape=(n_q, T)).tocsr()
    Cg = (Og @ An).toarray(); Cq = (Oq @ An).toarray()
    Cg /= np.maximum(np.linalg.norm(Cg, axis=1, keepdims=True), 1e-9)
    Cq /= np.maximum(np.linalg.norm(Cq, axis=1, keepdims=True), 1e-9)
    C = Cq @ Cg.T
    hq = np.asarray(Oq.sum(1)).ravel() > 0
    C = C - C.mean(1, keepdims=True); C[~hq] = 0
    return C / C.std(), hq.mean()

def main():
    t0 = time.time()
    meta = pd.read_parquet(J.REPO + "data/processed/train/meta.parquet")
    train = J.train_classes(meta)
    Wc = J.make_head()
    onehot = np.eye(J.R)[train["rank_idx"].to_numpy()]
    K, nk = J.kernel_from_heads(meta, train)
    An = build_graph(meta, train)
    print(f"graph ok ({time.time()-t0:.0f}s)", flush=True)
    ws = [float(x) for x in sys.argv[2].split(",")]
    for split in sys.argv[1].split(","):
        D = J.load(split); e = D["emb"]
        term = J.rank_term(e, K, len(D["cids"]), len(D["qids"]), Wc, onehot)[0]
        sdF = D["Fr"].std()
        F126 = D["Fr"] + J.W * sdF * term
        C, cov = comm_term(e, An, Wc, len(D["cids"]), len(D["qids"]))
        cache = {}
        base, _, tb = J.run_pipeline(D, F126, cache)
        print(f"== {split}: B126 " + " ".join(f"p={p} {J.val_of(base[p]):.4f}" for p in J.PS) + f"；題目可認對手 {cov:.3f}（{time.time()-t0:.0f}s）", flush=True)
        for w in ws:
            cand, _, tc = J.run_pipeline(D, F126 + w * sdF * C, cache)
            parts = []
            for p in J.PS:
                d = J.val_of(cand[p]) - J.val_of(base[p]); sd = J.paired_sd(base[p], cand[p], D["truth"], B=500)
                parts.append(f"p={p} {d:+.4f}(sd {sd:.4f})")
            by = " ".join(f"{k}盤 {J.val_of(cand[0.08], D['nq']==k)-J.val_of(base[0.08], D['nq']==k):+.4f}" for k in (1,2,3,5))
            print(f"   w={w}: " + "  ".join(parts) + f" | p=0.08 {by}（{time.time()-t0:.0f}s）", flush=True)

if __name__ == "__main__":
    main()
