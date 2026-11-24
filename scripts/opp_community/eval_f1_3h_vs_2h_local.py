"""Leak-free check on v2 big val & test:
How much does adding MFA-Conformer to `community_term` (3-head vs `tier2_final`'s 2-head `ncls==6807` filter)
affect Gallery LOO AUC and Grand_v1_Full?
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GOWHO_ROOT", "/home/shawn/Projects/ai_cup_gowho"))
for _p in (ROOT / "src", Path(__file__).resolve().parents[1] / "grand_eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from grand_bench import GrandSplit, compare_eval
from gowho.rankprior import RankPriorModel, community_term, load_head, opponent_class_probs


def compute_2head_comm(split: str, graph, qids: np.ndarray, cids: np.ndarray):
    model = RankPriorModel.load(ROOT / "runs/b126_opprank/rank_prior.npz")
    emb_b63 = dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b63c_{split}.npz"))
    b80_tag = "b80val" if split == "val" else "b80test"
    emb_b80 = dict(np.load(ROOT / f"runs/b71_pool/emb/eval_{b80_tag}_{split}.npz"))
    head_b80 = load_head(ROOT / "runs/moveseq_nextmove_hd1/final.pt", len(model.class_rank))
    p_gal = (
        opponent_class_probs(emb_b63["opp_gal"], model.head, scale=model.scale)
        + opponent_class_probs(emb_b80["opp_gal"], head_b80, scale=model.scale)
    ) / 2.0
    p_q = (
        opponent_class_probs(emb_b63["opp_q"], model.head, scale=model.scale)
        + opponent_class_probs(emb_b80["opp_q"], head_b80, scale=model.scale)
    ) / 2.0
    cm, cov = community_term(
        p_gal, p_q, emb_b63["gal_owner"], emb_b63["q_question"],
        graph, len(emb_b63["cids"]), len(emb_b63["qids"]), threshold=0.5,
    )
    eq, ec = emb_b63["qids"].astype(str), emb_b63["cids"].astype(str)
    qp = {q: i for i, q in enumerate(eq)}
    cp = {c: i for i, c in enumerate(ec)}
    return cm[np.ix_([qp[q] for q in qids], [cp[c] for c in cids])], float(cov)


def main():
    out = {}
    gv = GrandSplit("val")
    cm2_v, cov2_v = compute_2head_comm("val", gv.graph, gv.qids, gv.cids)
    base2_v = gv.eval_S(gv.build_S(comm_term=cm2_v), schemes=("orig", "xbd"))
    res3_v = gv.eval_S(gv.S_grand, schemes=("orig", "xbd"))
    print(f"=== VAL: 2-head (cov={cov2_v:.3f}) -> 3-head +MFA (cov={gv.cov3:.3f}) ===", flush=True)
    out["val"] = compare_eval(gv, base2_v, res3_v, label="Comm 2h->3h(+MFA)")

    gt = GrandSplit("test", graph=gv.graph, mfa_head=gv.mfa_head)
    cm2_t, cov2_t = compute_2head_comm("test", gt.graph, gt.qids, gt.cids)
    base2_t = gt.eval_S(gt.build_S(comm_term=cm2_t), schemes=("orig", "xbd"))
    res3_t = gt.eval_S(gt.S_grand, schemes=("orig", "xbd"))
    print(f"\n=== TEST: 2-head (cov={cov2_t:.3f}) -> 3-head +MFA (cov={gt.cov3:.3f}) ===", flush=True)
    out["test"] = compare_eval(gt, base2_t, res3_t, label="Comm 2h->3h(+MFA)")

    (ROOT / "runs/f1_ppr_comm/f1_2h_vs_3h_local.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
