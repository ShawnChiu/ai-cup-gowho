"""Shared utilities for Experiment B152 (PSDA + Cross-Bucket Sinkhorn & Soft Diffusion).

Strictly local CPU, isolated LR cache under runs/b152_psda_xtrans/lr_cache, procs=2.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path

ROOT = Path(os.environ.get("GOWHO_ROOT", "/home/shawn/Projects/ai_cup_gowho"))
RUN_DIR = ROOT / "runs/b152_psda_xtrans"
CACHE_DIR = RUN_DIR / "lr_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["GOWHO_CACHE"] = str(CACHE_DIR)

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import math
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import gammaln, ive
from concurrent.futures import ThreadPoolExecutor

import lib146 as L
from gowho.ensemble import RANK_POINTS, sinkhorn_capped
from gowho.matching import l2_normalize
from gowho.rankprior import (
    RankPriorModel,
    community_term,
    game_likelihood,
    load_head,
    opponent_class_probs,
    opponent_graph,
    rank_posteriors,
    rank_prior_term,
)

PROCS = 2
TPOOL = ThreadPoolExecutor(2)


def build_opponent_graph():
    """Build the 6807x6807 row-normalized opponent graph identically to loo140 / cli."""
    meta = pd.read_parquet(ROOT / "runs/b140_offloo/desk/meta.parquet")
    held = set()
    for s in ("val", "test"):
        held |= set(pd.read_csv(ROOT / f"data/interim/v2/eval_v2_big/{s}/candidates.csv")["player_id"])
    players = meta.groupby("player_idx").agg(pid=("player_id", "first"), rank_idx=("rank_idx", "first"))
    train = players[~players["pid"].isin(held)].sort_index()
    T = len(train)
    assert T == 6807, T
    cls = np.full(int(meta.player_idx.max()) + 1, -1, dtype=np.int64)
    cls[train.index.to_numpy()] = np.arange(T)
    h = np.load(ROOT / "runs/b120_opplabel/heads.npz")
    a, rows = h["a_opp"], h["a_opp_rows"]
    own = cls[meta.player_idx.to_numpy()[rows]]
    return opponent_graph(own, a[1].astype(np.int64), a[0], T, min_confidence=0.9)


def compute_rank_and_comm(split_name: str, qids: np.ndarray, cids: np.ndarray, graph):
    """Compute (rank_term, comm_term, P_q, P_c, comm_cov) for val/test using B63c + B80 heads."""
    model = RankPriorModel.load(ROOT / "runs/b126_opprank/rank_prior.npz")
    emb_b63 = dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b63c_{split_name}.npz"))
    b80_tag = "b80val" if split_name == "val" else "b80test"
    emb_b80 = dict(np.load(ROOT / f"runs/b71_pool/emb/eval_{b80_tag}_{split_name}.npz"))
    head_b80 = load_head(ROOT / "runs/moveseq_nextmove_hd1/final.pt", len(model.class_rank))

    assert np.array_equal(emb_b63["qids"].astype(str), qids)
    assert np.array_equal(emb_b63["cids"].astype(str), cids)
    assert np.array_equal(emb_b80["qids"].astype(str), qids)
    assert np.array_equal(emb_b80["cids"].astype(str), cids)
    for k in ("gal_owner", "gal_black", "gal_hd1", "q_question", "q_black", "q_hd1"):
        assert np.array_equal(emb_b63[k], emb_b80[k]), k

    n_q, n_c = len(qids), len(cids)
    p_gal = 0.5 * (
        opponent_class_probs(emb_b63["opp_gal"], model.head, scale=model.scale)
        + opponent_class_probs(emb_b80["opp_gal"], head_b80, scale=model.scale)
    )
    p_q = 0.5 * (
        opponent_class_probs(emb_b63["opp_q"], model.head, scale=model.scale)
        + opponent_class_probs(emb_b80["opp_q"], head_b80, scale=model.scale)
    )
    onehot = np.eye(model.n_ranks)[np.asarray(model.class_rank)]
    lik_gal = game_likelihood(p_gal @ onehot, emb_b63["gal_hd1"], emb_b63["gal_black"], model.kernel)
    lik_q = game_likelihood(p_q @ onehot, emb_b63["q_hd1"], emb_b63["q_black"], model.kernel)
    P_c = rank_posteriors(lik_gal, emb_b63["gal_owner"], n_c, alpha=0.5)
    P_q = rank_posteriors(lik_q, emb_b63["q_question"], n_q, alpha=0.5)
    rank = rank_prior_term(P_q, P_c)
    comm, cov = community_term(
        p_gal, p_q, emb_b63["gal_owner"], emb_b63["q_question"], graph, n_c, n_q, threshold=0.5
    )
    return rank, comm, P_q, P_c, cov


def cross_bucket_dup_samples(sizes, truth, p, n_samples=40, per_size=100, seed=1):
    """Scheme 2: Each size bucket {1,2,3,5} has 100 distinct answers (0 within-bucket dups).
    Duplicates occur ONLY across different size buckets at rate p.
    """
    sizes = np.asarray(sizes)
    truth = np.asarray(truth)
    rng = np.random.default_rng(seed)
    buckets = sorted(set(sizes.tolist()))
    pools = {k: np.flatnonzero(sizes == k) for k in buckets}
    # Pre-index questions by (bucket, player) for fast, exact sampling without timeouts
    by_bp = {}
    for k in buckets:
        d = {}
        for i in pools[k]:
            d.setdefault(int(truth[i]), []).append(int(i))
        by_bp[k] = d

    out = []
    for _ in range(n_samples):
        picked = []
        used_global = set()
        used_bucket = {k: set() for k in buckets}
        pset = set()
        for k in rng.permutation(buckets * per_size):
            k = int(k)
            cross_players = used_global - used_bucket[k]
            want_dup = bool(cross_players) and (rng.random() < p)
            chosen = None
            if want_dup:
                # Candidate players in other buckets who also have at least one question in bucket k
                avail_players = [pl for pl in cross_players if pl in by_bp[k]]
                if avail_players:
                    pl = int(rng.choice(avail_players))
                    qs = [q for q in by_bp[k][pl] if q not in pset]
                    if qs:
                        chosen = int(rng.choice(qs))
            if chosen is None:
                # Fresh player not in used_global
                pool = pools[k]
                for _try in range(10000):
                    i = int(rng.choice(pool))
                    if i not in pset and int(truth[i]) not in used_global:
                        chosen = i
                        break
                if chosen is None:
                    raise RuntimeError("Failed to draw fresh player in cross_bucket_dup_samples")
            picked.append(chosen)
            pset.add(chosen)
            pl = int(truth[chosen])
            used_global.add(pl)
            used_bucket[k].add(pl)
        out.append(np.array(picked, dtype=np.int64))
    return out


class Split152:
    """Wrapper around lib146.Split adding ens135, S_base, rank/comm, cross-bucket samples, procs=2."""

    def __init__(self, name: str, graph=None):
        self.sp = L.Split(name)
        self.name = name
        self.qids = self.sp.qids
        self.cids = self.sp.cids
        self.truth = self.sp.truth
        self.nq = self.sp.nq
        self.owner = self.sp.owner
        self.qq = self.sp.qq
        self.qcolour = self.sp.qcolour
        self.layout = self.sp.layout

        # Raw member embeddings (b63c, b80enr)
        b80_tag = "b80val" if name == "val" else "b80test"
        self.emb_b63 = dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b63c_{name}.npz"))
        self.emb_b80 = dict(np.load(ROOT / f"runs/b71_pool/emb/eval_{b80_tag}_{name}.npz"))

        # ens135 and rr10
        self.ens135 = L.aligned(ROOT / f"runs/b135_bundle/ens135_{name}.npz", self.qids, self.cids)
        self.rr10 = L.aligned(ROOT / f"runs/b94_seqonly/rr10_{name}.npz", self.qids, self.cids)
        self.F135 = L.mix(self.ens135, self.rr10, L.A_RR)

        if graph is None:
            graph = build_opponent_graph()
        self.rank, self.comm, self.P_q, self.P_c, self.comm_cov = compute_rank_and_comm(
            name, self.qids, self.cids, graph
        )
        sd = self.F135.std()
        self.S_base = self.F135 + 0.5 * sd * self.rank + 0.2 * sd * self.comm

        # Sampling schemes
        self.subs_orig = self.sp.subs  # {0.0, 0.08, 0.1}
        self.subs_xb = {
            0.0: self.sp.subs[0.0],
            0.08: cross_bucket_dup_samples(self.nq, self.truth, 0.08, n_samples=40, per_size=100, seed=1),
            0.1: cross_bucket_dup_samples(self.nq, self.truth, 0.10, n_samples=40, per_size=100, seed=1),
        }

    def evaluate_custom(self, S, post_fn, subs_dict, ps=(0.08,), use_lr=True):
        """Evaluate arbitrary score matrix S + post_fn(S_sub, s_idx) -> P_sub on given subs_dict.
        If S is None, post_fn(None, s_idx) is expected to construct and return P_sub directly.
        """
        res, hit = {}, {}
        for p in ps:
            subs = subs_dict[p]

            def one(s):
                P = post_fn(None if S is None else S[s], s)
                t5 = np.argsort(-P, 1, kind="stable")[:, :5]
                return t5, np.take_along_axis(P, t5, 1)

            pl = list(TPOOL.map(one, subs))
            if use_lr:
                keys = {(int(i), tuple(sorted(int(x) for x in c))) for s, (t5, _) in zip(subs, pl) for i, c in zip(s, t5)}
                # Note: lib146 cache keys may use np.int64; unify via int or check both!
                self._ensure_lr_safe(keys)

            tot = np.zeros(len(self.truth))
            cnt = np.zeros(len(self.truth))
            h1 = np.zeros(len(self.truth))
            for s, (t5, P5) in zip(subs, pl):
                if use_lr:
                    g = np.array([[self.sp.gd[(int(i), tuple(sorted(int(x) for x in c)))][int(k)] for k in c] for i, c in zip(s, t5)])
                    key = L.z5(P5) + L.A_LR * L.z5(g)
                    order = np.take_along_axis(t5, np.argsort(-key, 1, kind="stable"), 1)
                else:
                    order = t5
                tr = self.truth[s]
                np.add.at(tot, s, ((order == tr[:, None]) * RANK_POINTS).sum(1))
                np.add.at(cnt, s, 1)
                np.add.at(h1, s, (order[:, 0] == tr).astype(float))
            res[p] = (tot, cnt)
            hit[p] = h1
        return res, hit

    def _ensure_lr_safe(self, keys):
        # lib146 uses np.int64 tuples which hash equal to python int tuples in Python!
        # Call lib146.Split.ensure_lr with procs=PROCS (2) so we never overload the laptop.
        return self.sp.ensure_lr(keys, procs=PROCS)

    def evaluate_std(self, S, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True):
        subs_dict = self.subs_orig if scheme == "orig" else self.subs_xb
        return self.evaluate_custom(S, lambda S_sub, s: L.post(S_sub, *L.TWO), subs_dict, ps=ps, use_lr=use_lr)


def log_vmf_norm_const_inv(kappa, d=256):
    """Compute phi(kappa) = log I_nu(kappa) - nu * log(kappa) = -log C_d(kappa) - (d/2)*log(2*pi)
    stably for all kappa >= 0, with nu = d/2 - 1.
    phi(kappa) is strictly increasing and convex in kappa >= 0.
    """
    nu = 0.5 * d - 1.0
    k = np.asarray(kappa, dtype=np.float64)
    out = np.empty_like(k, dtype=np.float64)
    # Threshold where ive(127, k) starts losing precision/underflowing:
    # At nu=127, k=20: I_127(20) ~ (10)^127 / 127! ~ 1e127 / 3e213 ~ 3e-87 -> still fine in float64!
    # At k=1.0: (0.5)^127 / 127! ~ 1e-252 -> fine; at k=0.1 -> underflows float64 (< 1e-308).
    # For k <= 20, the series sum_{m=0}^M (k^2/4)^m / (m! * prod_{j=1}^m (nu+j)) converges in <= 25 terms to 1e-16!
    small = k <= 20.0
    if np.any(small):
        ks = k[small]
        z = 0.25 * ks * ks
        term = np.ones_like(z)
        s = np.ones_like(z)
        for m in range(1, 40):
            term = term * z / (m * (nu + m))
            s = s + term
            if np.max(term) < 1e-16:
                break
        out[small] = -nu * math.log(2.0) - gammaln(nu + 1.0) + np.log(s)
    if np.any(~small):
        kl = k[~small]
        iv = ive(nu, kl)
        out[~small] = np.log(iv) + kl - nu * np.log(kl)
    return out


def format_diff(sp152, base, cand, ps, label=""):
    lines = []
    out = {}
    for p in ps:
        vb = L.val_of(base[p])
        vc = L.val_of(cand[p])
        d = vc - vb
        sd = L.paired_sd(base[p], cand[p], sp152.truth)
        out[p] = (vb, vc, d, sd)
        lines.append(
            f"   {label}{sp152.name} p={p}: {vb:.4f} -> {vc:.4f}  diff {d:+.4f}  paired_sd {sd:.4f}  +-2sd [{d - 2*sd:+.4f}, {d + 2*sd:+.4f}]"
        )
    return lines, out


def format_breakdown(sp152, base, cand, p=0.08):
    parts = [
        f"{k}g: {L.val_of(cand[p], sp152.nq == k):.4f} ({L.val_of(cand[p], sp152.nq == k) - L.val_of(base[p], sp152.nq == k):+.4f})"
        for k in sorted(set(sp152.nq))
    ]
    return "   [1/2/3/5g breakdown p=" + str(p) + "] " + "  ".join(parts)
