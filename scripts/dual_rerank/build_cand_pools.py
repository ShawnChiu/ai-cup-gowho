"""Build post-RankPrior+Community S_base score matrices for val, test, pub2, priv2.

Used by Plan B (DualStreamReranker) so score_pool() scores the UNION of:
  - S_base Top-30 (after ens135 + old rerankers + rank_prior + community)
  - ens135 Top-30 (raw sequence ensemble)
eliminating the B135 reranker blind spot where rank/community-promoted candidates
had NaN reranker scores.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/shawn/Projects/ai_cup_gowho")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runs/b152_psda_xtrans"))

from common152 import Split152, build_opponent_graph
from gowho.ensemble import mix_rerank
from gowho.rankprior import (
    RankPriorModel,
    community_term,
    game_likelihood,
    load_head,
    opponent_class_probs,
    rank_posteriors,
    rank_prior_term,
)


def align_npz(path: Path, qids: np.ndarray, cids: np.ndarray) -> np.ndarray:
    d = np.load(path)
    qpos = {q: i for i, q in enumerate(d["question_ids"].astype(str))}
    cpos = {c: i for i, c in enumerate(d["candidate_ids"].astype(str))}
    return d["scores"][np.ix_([qpos[q] for q in qids], [cpos[c] for c in cids])].astype(np.float64)


def z_row(x: np.ndarray) -> np.ndarray:
    m = np.nanmean(x, axis=1, keepdims=True)
    s = np.nanstd(x, axis=1, keepdims=True)
    return (x - m) / np.where(s > 1e-12, s, 1.0)


def build_official_sbase(pool: str, graph) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ens_d = np.load(ROOT / f"runs/b135_bundle/ens135_{pool}.npz")
    qids = ens_d["question_ids"].astype(str)
    cids = ens_d["candidate_ids"].astype(str)
    ens = ens_d["scores"].astype(np.float64)

    rr_b78 = align_npz(ROOT / f"runs/b104_pipeline/rerank_{pool}.npz", qids, cids)
    rr_b110 = align_npz(ROOT / f"runs/rerank_b80/rr_B104_{pool}.npz", qids, cids)
    rr_b131 = align_npz(ROOT / f"runs/b131_ogsrr/rr131_{pool}.npz", qids, cids)

    rr_avg = 0.5 * (z_row(rr_b78) + z_row(rr_b110))
    f135 = mix_rerank(ens, rr_avg, 0.25)
    f135 = mix_rerank(f135, rr_b131, 0.125)

    model = RankPriorModel.load(ROOT / "runs/b126_opprank/rank_prior.npz")
    emb_b63 = dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b63c_{pool}.npz"))
    emb_b80 = dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b80raw_{pool}.npz"))
    head_b80 = load_head(ROOT / "runs/moveseq_nextmove_hd1/final.pt", len(model.class_rank))

    assert np.array_equal(emb_b63["qids"].astype(str), qids)
    assert np.array_equal(emb_b63["cids"].astype(str), cids)
    assert np.array_equal(emb_b80["qids"].astype(str), qids)
    assert np.array_equal(emb_b80["cids"].astype(str), cids)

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
    sd = f135.std()
    sbase = f135 + 0.5 * sd * rank + 0.2 * sd * comm
    print(f"{pool}: shape={sbase.shape}, comm_cov={cov:.3f}, std={sbase.std():.4f}")
    return sbase.astype(np.float32), qids, cids


def main():
    out_dir = ROOT / "runs/b135_bundle"
    out_dir.mkdir(parents=True, exist_ok=True)
    graph = build_opponent_graph()

    for name in ("val", "test"):
        sp = Split152(name, graph=graph)
        np.savez(out_dir / f"sbase_{name}.npz", scores=sp.S_base.astype(np.float32), question_ids=sp.qids, candidate_ids=sp.cids)
        # Measure how many S_base top-30 were outside ens135 top-20!
        top20_ens = np.argsort(-sp.ens135, axis=1)[:, :20]
        top30_sb = np.argsort(-sp.S_base, axis=1)[:, :30]
        union_sizes = [len(set(a.tolist()) | set(b.tolist())) for a, b in zip(top20_ens, top30_sb)]
        truth_in_ens20 = np.mean([t in a for t, a in zip(sp.truth, top20_ens)])
        truth_in_union = np.mean([t in (set(a.tolist()) | set(b.tolist())) for t, a, b in zip(sp.truth, top20_ens, top30_sb)])
        print(
            f"{name}: truth in ens135@20={truth_in_ens20:.4f}, truth in union={truth_in_union:.4f} "
            f"(mean union size={np.mean(union_sizes):.1f}, max={np.max(union_sizes)})"
        )

    for pool in ("pub2", "priv2"):
        sbase, qids, cids = build_official_sbase(pool, graph)
        np.savez(out_dir / f"sbase_{pool}.npz", scores=sbase, question_ids=qids, candidate_ids=cids)


if __name__ == "__main__":
    main()
