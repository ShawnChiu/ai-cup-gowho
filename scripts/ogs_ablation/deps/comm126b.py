"""探索（val）：兩個身分頭（B63c＋B80raw）平均認對手，用在社群分數，或連段位項一起換。"""
import sys, time
import numpy as np, pandas as pd, scipy.sparse as sp, torch
sys.path.insert(0, "D:/Project/ai-cup-gowho/runs/b116_rerank_enroll")
import j126local as J
from comm126 import build_graph

def heads():
    W1 = J.make_head()
    ck = torch.load(J.REPO + "runs/moveseq_nextmove_hd1/final.pt", map_location="cpu", weights_only=False)
    W2 = ck["state"]["identity_head.weight"].float().numpy()[:6807]; W2 /= np.linalg.norm(W2, axis=1, keepdims=True)
    return W1, W2

def post(opp, W):
    x = opp / np.linalg.norm(opp, axis=1, keepdims=True); out = np.zeros((len(x), W.shape[0]), np.float32)
    for s in range(0, len(x), 2048):
        lg = 32 * (x[s:s + 2048] @ W.T); lg -= lg.max(1, keepdims=True); p = np.exp(lg); p /= p.sum(1, keepdims=True); out[s:s + 2048] = p
    return out

def comm_from_post(Pg, Pq, owner, qq, An, n_c, n_q, th=0.5):
    T = An.shape[0]
    mg, ag = Pg.max(1), Pg.argmax(1); mq, aq = Pq.max(1), Pq.argmax(1); tg, tq = mg >= th, mq >= th
    Og = sp.coo_matrix((mg[tg], (owner[tg], ag[tg])), shape=(n_c, T)).tocsr()
    Oq = sp.coo_matrix((mq[tq], (qq[tq], aq[tq])), shape=(n_q, T)).tocsr()
    Cg = (Og @ An).toarray(); Cq = (Oq @ An).toarray()
    Cg /= np.maximum(np.linalg.norm(Cg, axis=1, keepdims=True), 1e-9); Cq /= np.maximum(np.linalg.norm(Cq, axis=1, keepdims=True), 1e-9)
    C = Cq @ Cg.T; hq = np.asarray(Oq.sum(1)).ravel() > 0
    C = C - C.mean(1, keepdims=True); C[~hq] = 0
    return C / C.std(), hq.mean()

def rank_term_post(Pg, Pq, e, K, n_c, n_q, onehot, alpha=J.ALPHA):
    g = Pg @ onehot; q = Pq @ onehot
    Pc = J.posterior(J.game_lik(g, e["gal_hd1"], e["gal_black"], K), e["gal_owner"], n_c, alpha)
    Pqq = J.posterior(J.game_lik(q, e["q_hd1"], e["q_black"], K), e["q_question"], n_q, alpha)
    pi = Pc.mean(0)
    return np.log(Pqq @ Pc.T + 1e-12) - np.log(Pqq @ pi + 1e-12)[:, None]

def main():
    t0 = time.time()
    meta = pd.read_parquet(J.REPO + "data/processed/train/meta.parquet")
    train = J.train_classes(meta); onehot = np.eye(J.R)[train["rank_idx"].to_numpy()]
    K, _ = J.kernel_from_heads(meta, train); An = build_graph(meta, train); W1, W2 = heads()
    split = "val"
    D = J.load(split); e = D["emb"]; n_c, n_q = len(D["cids"]), len(D["qids"])
    e2 = np.load(J.REPO + "runs/b71_pool/emb/eval_b80raw_val.npz", allow_pickle=True)
    assert (e2["gal_owner"] == e["gal_owner"]).all() and (e2["q_question"] == e["q_question"]).all()
    P1g, P1q = post(e["opp_gal"], W1), post(e["opp_q"], W1)
    P2g, P2q = post(e2["opp_gal"], W2), post(e2["opp_q"], W2)
    Pg, Pq = (P1g + P2g) / 2, (P1q + P2q) / 2
    sdF = D["Fr"].std()
    term1 = J.rank_term(e, K, n_c, n_q, J.make_head(), onehot)[0]
    term1b = rank_term_post(P1g, P1q, e, K, n_c, n_q, onehot)
    print(f"自我檢查：段位項重寫版最大差 {np.abs(term1 - term1b).max():.2e}", flush=True)
    term2 = rank_term_post(Pg, Pq, e, K, n_c, n_q, onehot)
    C1, c1 = comm_from_post(P1g, P1q, e["gal_owner"], e["q_question"], An, n_c, n_q)
    C2, c2 = comm_from_post(Pg, Pq, e["gal_owner"], e["q_question"], An, n_c, n_q)
    print(f"題目可認對手：單頭 {c1:.3f}、雙頭 {c2:.3f}", flush=True)
    F126 = D["Fr"] + J.W * sdF * term1
    cache = {}
    base = J.run_pipeline(D, F126, cache)[0]
    print("B126 " + " ".join(f"p={p} {J.val_of(base[p]):.4f}" for p in J.PS), flush=True)
    ws = [float(x) for x in sys.argv[1].split(",")]
    cands = [("段位項換雙頭", D["Fr"] + J.W * sdF * term2)]
    for w in ws:
        cands += [(f"單頭社群 w={w}", F126 + w * sdF * C1), (f"雙頭社群 w={w}", F126 + w * sdF * C2),
                  (f"段位項雙頭＋雙頭社群 w={w}", D["Fr"] + J.W * sdF * term2 + w * sdF * C2)]
    for name, S in cands:
        cand = J.run_pipeline(D, S, cache)[0]
        parts = [f"p={p} {J.val_of(cand[p]) - J.val_of(base[p]):+.4f}(sd {J.paired_sd(base[p], cand[p], D['truth'], B=500):.4f})" for p in J.PS]
        print(f"   {name}: " + "  ".join(parts) + f"（{time.time() - t0:.0f}s）", flush=True)

if __name__ == "__main__":
    main()
