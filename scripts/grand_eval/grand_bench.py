"""Shared leak-free Grand_v1_Full evaluation harness for Issues #196, #197, #198.

Implements the exact 6,807-player leak-free Grand Final baseline:
  1. ens_c = mix_ens_preserve_scale(ens135, PlanC_v1_enr, w_c=0.65)
  2. F = mix(ens_c, rr10, 0.25) -> mix_rerank(F, PlanB_25k, a_b=0.04)
  3. S0 = F + 0.5 * sd(F) * r3 + 0.2 * sd(F) * c3   (3-head: B63c + B80 + PlanC_v1)
  4. S1 = S0 + 0.14 * sd(S0) * z(PlanA1_GlobalLDA_Gal4V)
  5. S_final = mix(S1, PSDA_3mem(1:1:2), b_psda=0.04)
  6. Post: #176 B1 Cross-Bucket Two-Slot Sinkhorn (t=0.03, lam=5.0, use_slack=True)
           + Top-5 Local LR (C=0.03, a=0.5, features=[B63c, B80_enr, colour, PlanC_v1, PlanA1_LDA])

Supports three sampling schemes (40 subsets x 400 questions, seed=1):
  - orig:        standard duplicate sampler (p = 0.0, 0.08, 0.10)
  - xb:          cross-bucket duplicate sampler (p = 0.08, 0.10)
  - xb_disjoint: #178 leak-free cross-bucket sampler with ZERO shared games between same-player questions (p = 0.08, 0.10)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import multiprocessing as mp
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GOWHO_ROOT", "/home/shawn/Projects/ai_cup_gowho"))
_SCRIPTS = Path(__file__).resolve().parents[1]
for _p in (
    ROOT / "src",
    _SCRIPTS / "grand_eval",
    _SCRIPTS / "humansl",
    _SCRIPTS / "mfa_conformer",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common152 as C
import lib146 as L
import partA_psda as PA
import partB_xtrans as PB
from eval_plan_a_sup import get_humansl_scores
from eval_plan_c_and_grand import (
    compute_rank_comm_3head,
    load_mfa_head,
    mix_ens_preserve_scale,
)
from gowho.ensemble import RANK_POINTS, mix_rerank

BENCH_DIR = ROOT / "runs/grand_eval_v1"
LR_CACHE_DIR = BENCH_DIR / "lr_cache"
LR_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def zmat(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / max(float(x.std()), 1e-12)


def xb_disjoint_samples(sizes: np.ndarray, truth: np.ndarray, games: list[set[int]], p: float, n_samples: int = 40, per_size: int = 100, seed: int = 1) -> list[np.ndarray]:
    """Exact #178 B153 disjoint cross-bucket duplicate sampler (zero shared games per player)."""
    rng = np.random.default_rng(seed)
    buckets = sorted(set(sizes.tolist()))
    pools = {k: np.flatnonzero(sizes == k) for k in buckets}
    by_bp = {k: {} for k in buckets}
    for k in buckets:
        for i in pools[k]:
            by_bp[k].setdefault(int(truth[i]), []).append(int(i))
    out = []
    for _ in range(n_samples):
        picked, used_global, pset = [], set(), set()
        used_bucket = {k: set() for k in buckets}
        pl_games: dict[int, set[int]] = {}
        for k in rng.permutation(buckets * per_size):
            k = int(k)
            cross = used_global - used_bucket[k]
            want = bool(cross) and (rng.random() < p)
            chosen = None
            if want:
                avail = [pl for pl in cross if pl in by_bp[k]]
                if avail:
                    pl = int(rng.choice(avail))
                    qs = [q for q in by_bp[k][pl] if q not in pset and not (games[q] & pl_games.get(pl, set()))]
                    if qs:
                        chosen = int(rng.choice(qs))
            if chosen is None:
                for _t in range(10000):
                    i = int(rng.choice(pools[k]))
                    if i not in pset and int(truth[i]) not in used_global:
                        chosen = i
                        break
            picked.append(chosen)
            pset.add(chosen)
            pl = int(truth[chosen])
            used_global.add(pl)
            used_bucket[k].add(pl)
            pl_games.setdefault(pl, set()).update(games[chosen])
        out.append(np.array(picked, dtype=np.int64))
    return out


_W: dict = {}


def _init_lr_worker(G, Q, owner, qq, nq_rows, c_val):
    _W.update(G=G, Q=Q, C=c_val)
    _W["by_owner"] = [np.flatnonzero(owner == k) for k in range(int(owner.max()) + 1)]
    _W["by_q"] = [np.flatnonzero(qq == i) for i in range(nq_rows)]


def _lr_worker(items):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    warnings.simplefilter("ignore", ConvergenceWarning)
    G, Q, c_val = _W["G"], _W["Q"], _W["C"]
    out = np.zeros((len(items), 5))
    for j, (i, cs) in enumerate(items):
        rows = [_W["by_owner"][k] for k in cs]
        X = G[np.concatenate(rows)]
        y = np.repeat(np.arange(5), [len(r) for r in rows])
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-8] = 1.0
        clf = LogisticRegression(C=c_val, max_iter=300, solver="lbfgs").fit((X - mu) / sd, y)
        out[j] = clf.predict_log_proba((Q[_W["by_q"][i]] - mu) / sd).sum(0)
    return out


class GrandSplit:
    """Self-contained Grand_v1_Full split state for either 'val' or 'test'."""

    def __init__(self, split: str, graph=None, mfa_head=None):
        assert split in ("val", "test")
        self.name = split
        if graph is None:
            graph = C.build_opponent_graph()
        if mfa_head is None:
            mfa_head = load_mfa_head(ROOT / "runs/c1_mfaconformer/out_v1/arcface/arcface_final.pkl", 6807)
        self.graph = graph
        self.mfa_head = mfa_head
        self.sp152 = C.Split152(split, graph=graph)
        self.qids = self.sp152.qids
        self.cids = self.sp152.cids
        self.truth = self.sp152.truth
        self.nq = self.sp152.nq
        self.owner = self.sp152.owner
        self.qq = self.sp152.qq

        # Question game hashes for #178 xb_disjoint
        keys = [hash(r.tobytes()) for r in self.sp152.emb_b63["q_moves"]]
        q_games: list[set[int]] = [set() for _ in self.qids]
        for gi, q in enumerate(self.sp152.emb_b63["q_question"]):
            q_games[q].add(keys[gi])
        self.subs_orig = self.sp152.subs_orig
        self.subs_xb = self.sp152.subs_xb
        self.subs_xbd = {
            0.08: xb_disjoint_samples(self.nq, self.truth, q_games, 0.08, n_samples=40, per_size=100, seed=1),
            0.10: xb_disjoint_samples(self.nq, self.truth, q_games, 0.10, n_samples=40, per_size=100, seed=1),
        }

        out_c = ROOT / "runs/c1_mfaconformer/out_v1/arcface"
        self.mfa_raw = L.aligned(out_c / f"scores_{split}.npz", self.qids, self.cids)
        self.mfa_enr = L.aligned(out_c / f"enrolled/scores_{split}_enr.npz", self.qids, self.cids)
        self.emb_c_enr = dict(np.load(out_c / f"enrolled/eval_mfa_{split}_enr.npz"))
        self.emb_c_raw = dict(np.load(out_c / f"eval_mfa_{split}.npz"))
        self.r3, self.c3, self.cov3 = compute_rank_comm_3head(
            split, self.qids, self.cids, graph, mfa_head, out_c / f"eval_mfa_{split}.npz"
        )
        self.sc_a1 = zmat(get_humansl_scores(split, self.sp152)["GlobalLDA+Gal4V"])
        self.emb_a1 = dict(np.load(ROOT / f"runs/a1_humansl/scores_humansl_sup_tr_{split}.npz"))
        self.rr_b25k = L.aligned(ROOT / f"runs/b160_dualrerank_25k/dualrr_{split}.npz", self.qids, self.cids)

        # 3-member PSDA (1:1:2 on B63c + B80_enr + PlanC_v1_enr)
        nc = len(self.cids)
        s1 = PA.psda_scores(self.sp152.emb_b63["fwd_gal"], self.sp152.emb_b63["gal_owner"], self.sp152.emb_b63["gal_black"], self.sp152.emb_b63["fwd_q"], self.sp152.emb_b63["q_question"], self.sp152.emb_b63["q_black"], nc, mode="col_shrunk", use_em=True, shrink=10.0, hub_weight=0.5, len_norm="none")[0]
        s2 = PA.psda_scores(self.sp152.emb_b80["fwd_gal"], self.sp152.emb_b80["gal_owner"], self.sp152.emb_b80["gal_black"], self.sp152.emb_b80["fwd_q"], self.sp152.emb_b80["q_question"], self.sp152.emb_b80["q_black"], nc, mode="col_shrunk", use_em=True, shrink=10.0, hub_weight=0.5, len_norm="none")[0]
        s3 = PA.psda_scores(self.emb_c_enr["fwd_gal"].astype(np.float32), self.emb_c_enr["gal_owner"], self.emb_c_enr["gal_black"], self.emb_c_enr["fwd_q"].astype(np.float32), self.emb_c_enr["q_question"], self.emb_c_enr["q_black"], nc, mode="col_shrunk", use_em=True, shrink=10.0, hub_weight=0.5, len_norm="none")[0]
        self.psda_3mem = (s1 / s1.std() + s2 / s2.std() + 2.0 * s3 / s3.std()) / 4.0

        # Default LR+CA features: [B63c, B80_enr, colour, PlanC_v1_enr, PlanA1_gal_lda]
        self.G_lrca = np.hstack([self.sp152.sp.G, L.l2(self.emb_c_enr["fwd_gal"]), L.l2(self.emb_a1["gal_lda"])])
        self.Q_lrca = np.hstack([self.sp152.sp.Q, L.l2(self.emb_c_enr["fwd_q"]), L.l2(self.emb_a1["q_lda"])])

        # Exact Grand_v1_Full score matrix
        self.S_grand = self.build_S()

    def build_S(
        self,
        *,
        mfa_score: np.ndarray | None = None,
        w_c: float = 0.65,
        rr_b_score: np.ndarray | None = None,
        a_b: float = 0.04,
        extra_rr: tuple[np.ndarray, float] | None = None,
        rank_term: np.ndarray | None = None,
        comm_term: np.ndarray | None = None,
        w_rank: float = 0.5,
        w_comm: float = 0.2,
        a2d_score: np.ndarray | None = None,
        w_a: float = 0.14,
        psda_score: np.ndarray | None = None,
        b_psda: float = 0.04,
    ) -> np.ndarray:
        sc_c = self.mfa_enr if mfa_score is None else mfa_score
        ens_c = mix_ens_preserve_scale(self.sp152.ens135, sc_c, w_c)
        F = L.mix(ens_c, self.sp152.rr10, L.A_RR)
        rrb = self.rr_b25k if rr_b_score is None else rr_b_score
        if a_b > 0:
            F = mix_rerank(F, rrb, a_b)
        if extra_rr is not None and extra_rr[1] > 0:
            F = mix_rerank(F, extra_rr[0], extra_rr[1])
        rk = self.r3 if rank_term is None else rank_term
        cm = self.c3 if comm_term is None else comm_term
        S0 = F + w_rank * F.std() * rk + w_comm * F.std() * cm
        sca = self.sc_a1 if a2d_score is None else zmat(a2d_score)
        S1 = S0 + w_a * S0.std() * sca if w_a > 0 else S0
        psda = self.psda_3mem if psda_score is None else psda_score
        return L.mix(S1, psda, b_psda) if b_psda > 0 else S1

    def eval_S(
        self,
        S: np.ndarray,
        *,
        schemes: tuple[str, ...] = ("orig", "xbd"),
        orig_ps: tuple[float, ...] = (0.0, 0.08, 0.10),
        xb_ps: tuple[float, ...] = (0.08, 0.10),
        G_feat: np.ndarray | None = None,
        Q_feat: np.ndarray | None = None,
        lr_tag: str = "plusCA",
        c_lr: float = 0.03,
        a_lr: float = 0.5,
        procs: int = 4,
    ) -> dict[str, dict[float, tuple[np.ndarray, np.ndarray]]]:
        Gf = self.G_lrca if G_feat is None else G_feat
        Qf = self.Q_lrca if Q_feat is None else Q_feat
        # Reuse existing c1_mfaconformer/lr_cache_plus if lr_tag == 'plusCA' to save time!
        if lr_tag == "plusCA":
            cache_path = LR_CACHE_DIR / f"gd_{self.name}_plusCA.pkl"
            seed_cache = ROOT / f"runs/c1_mfaconformer/lr_cache_plus/gd_{self.name}_plusCA.pkl"
            if not cache_path.exists() and seed_cache.exists():
                gd = dict(pickle.load(open(seed_cache, "rb")))
            elif cache_path.exists():
                gd = pickle.load(open(cache_path, "rb"))
            else:
                gd = {}
        else:
            cache_path = LR_CACHE_DIR / f"gd_{self.name}_{lr_tag}.pkl"
            gd = pickle.load(open(cache_path, "rb")) if cache_path.exists() else {}

        scheme_map = {
            "orig": (self.subs_orig, orig_ps),
            "xb": (self.subs_xb, xb_ps),
            "xbd": (self.subs_xbd, xb_ps),
        }
        post_fn = lambda S_sub, s: PB.sinkhorn_bucket_two_slot(S_sub, self.nq[s], t=0.03, lam=5.0, use_slack=True)

        # First run Sinkhorn across all requested schemes/ps (plain single-threaded loop -> safe before fork!)
        staged = {}
        all_keys = set()
        for sch in schemes:
            subs_d, ps = scheme_map[sch]
            staged[sch] = {}
            for p in ps:
                subs = subs_d[p]
                pl = []
                for s in subs:
                    P = post_fn(S[s], s)
                    t5 = np.argsort(-P, 1, kind="stable")[:, :5]
                    pl.append((t5, np.take_along_axis(P, t5, 1)))
                staged[sch][p] = (subs, pl)
                for s, (t5, _) in zip(subs, pl):
                    for i, c in zip(s, t5):
                        all_keys.add((int(i), tuple(sorted(int(x) for x in c))))

        todo = sorted(k for k in all_keys if k not in gd)
        if todo:
            t0 = time.time()
            chunks = [ch for ch in np.array_split(np.arange(len(todo)), max(procs * 4, 8)) if len(ch)]
            ctx = mp.get_context("fork")
            with ctx.Pool(procs, initializer=_init_lr_worker, initargs=(Gf, Qf, self.owner, self.qq, len(self.qids), c_lr)) as pool:
                out = pool.map(_lr_worker, [[todo[k] for k in ch] for ch in chunks])
            gmat = np.vstack(out)
            for idx_k, k in enumerate(todo):
                gd[k] = dict(zip(k[1], gmat[idx_k]))
            tmp_path = cache_path.with_suffix(f".tmp.{os.getpid()}")
            with open(tmp_path, "wb") as f:
                pickle.dump(gd, f)
            os.replace(tmp_path, cache_path)
            print(f"  [LR-{lr_tag} {self.name}] fitted {len(todo)} new top-5 sets in {time.time()-t0:.1f}s", flush=True)

        results: dict[str, dict[float, tuple[np.ndarray, np.ndarray]]] = {}
        for sch in schemes:
            results[sch] = {}
            for p, (subs, pl) in staged[sch].items():
                tot = np.zeros(len(self.truth))
                cnt = np.zeros(len(self.truth))
                for s, (t5, P5) in zip(subs, pl):
                    g = np.array([[gd[(int(i), tuple(sorted(int(x) for x in c)))][int(k)] for k in c] for i, c in zip(s, t5)])
                    key = L.z5(P5) + a_lr * L.z5(g)
                    order = np.take_along_axis(t5, np.argsort(-key, 1, kind="stable"), 1)
                    tr = self.truth[s]
                    np.add.at(tot, s, ((order == tr[:, None]) * RANK_POINTS).sum(1))
                    np.add.at(cnt, s, 1)
                results[sch][p] = (tot, cnt)
        return results


def compare_eval(gs: GrandSplit, base_res: dict, cand_res: dict, label: str = "") -> dict:
    summary = {}
    for sch in cand_res:
        summary[sch] = {}
        for p in cand_res[sch]:
            vb = float(L.val_of(base_res[sch][p]))
            vc = float(L.val_of(cand_res[sch][p]))
            d = vc - vb
            sd = float(L.paired_sd(base_res[sch][p], cand_res[sch][p], gs.truth))
            z = d / max(sd, 1e-12)
            summary[sch][p] = dict(base=vb, cand=vc, diff=d, sd=sd, z=z)
            print(
                f"  [{gs.name:4s} {sch:4s} p={p:.2f}] {label}: {vb:.4f} -> {vc:.4f}  "
                f"diff={d:+.4f} (sd={sd:.4f}, z={z:+.2f}s, +-2sd=[{d-2*sd:+.4f}, {d+2*sd:+.4f}])",
                flush=True,
            )
            if p == 0.08 and sch in ("orig", "xbd"):
                print("   " + C.format_breakdown(gs.sp152, base_res[sch], cand_res[sch], p=0.08), flush=True)
    return summary


if __name__ == "__main__":
    t0 = time.time()
    print("=== Self-Checking GrandSplit('val') ONLY (Blind Test Untouched!) ===", flush=True)
    gv = GrandSplit("val")
    res_v = gv.eval_S(gv.S_grand, schemes=("orig", "xb", "xbd"))
    for sch in ("orig", "xb", "xbd"):
        for p, tc in res_v[sch].items():
            print(f"  Grand_v1_Full [val {sch:4s} p={p:.2f}] = {L.val_of(tc):.4f}", flush=True)
    # Self-check w=0 reproduction
    res_v2 = gv.eval_S(gv.build_S(), schemes=("orig", "xbd"))
    max_diff = max(
        abs(float(L.val_of(res_v[sch][p])) - float(L.val_of(res_v2[sch][p])))
        for sch in ("orig", "xbd") for p in res_v2[sch]
    )
    assert max_diff < 1e-12, max_diff
    print(f"Self-check PASSED (max_diff={max_diff:.2e}) in {time.time()-t0:.1f}s!", flush=True)
