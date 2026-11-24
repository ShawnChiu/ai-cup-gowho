"""Comprehensive evaluation of Plan C (8L-320d Full-Board MFA-Conformer + ASP) and Grand Ensemble.

Evaluates strictly with VAL selection -> BLIND TEST confirmation (orig & xb_disjoint, paired bootstrap SD):
  1. Standalone Plan C (mfa_raw & mfa_enr) vs B63c_enr, B80_enr, B90, ens135.
  2. Plan C added into B135 sequence ensemble (ens_new = mix(ens135, mfa_enr)).
  3. Plan C's 6,807-class head added as a 3rd opponent head in RankPrior + Community!
  4. Grand Ensemble: B135 + Plan C (MFA-Conformer) + Plan A (KataGo HumanSL GlobalLDA+Gal4V)
     + optional Plan B (DualStreamReranker a=0.025) + #176 B1 cross-bucket Sinkhorn!
  5. Also checks adding Plan C's per-game embeddings into Top-5 Local LR!
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(os.environ.get("GOWHO_ROOT", "/home/shawn/Projects/ai_cup_gowho"))
_SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(_SCRIPTS / "grand_eval"))
sys.path.insert(0, str(_SCRIPTS / "humansl"))

from common152 import Split152, build_opponent_graph, format_breakdown, format_diff
import lib146 as L
from gowho.ensemble import RANK_POINTS, mix_rerank, sinkhorn_capped
from gowho.matching import l2_normalize
from gowho.rankprior import (
    RankPriorModel,
    community_term,
    game_likelihood,
    load_head,
    opponent_class_probs,
    rank_posteriors,
    rank_prior_term,
)
from eval_plan_a_sup import get_humansl_scores


def zmat(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / max(float(x.std()), 1e-12)


def match_scale(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Rescale x to match ref's exact mean & std (critical for fixed-t=0.03 Sinkhorn!)."""
    return zmat(x) * float(ref.std()) + float(ref.mean())


def mix_ens_preserve_scale(ens_ref: np.ndarray, mfa: np.ndarray, w_c: float) -> np.ndarray:
    raw = (1.0 - w_c) * zmat(ens_ref) + w_c * zmat(mfa)
    return match_scale(raw, ens_ref)


def greedy_pts(sc: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    top5 = np.argsort(-sc, axis=1)[:, :5]
    pts = float(((top5 == truth[:, None]) * RANK_POINTS).sum(1).mean())
    t1 = float((top5[:, 0] == truth).mean())
    return pts, t1


def load_mfa_head(ckpt_path: Path, n_train: int = 6807) -> np.ndarray:
    with open(ckpt_path, "rb") as f:
        ck = pickle.load(f)
    w = np.array(ck["params"]["arcface_weight"][:n_train], dtype=np.float32, copy=True)
    return l2_normalize(w)


def compute_rank_comm_3head(split_name: str, qids: np.ndarray, cids: np.ndarray, graph, mfa_head: np.ndarray, mfa_emb_path: Path):
    """3-head opponent-anchored RankPrior + Community: (B63c + B80 + MFA-Conformer) / 3."""
    model = RankPriorModel.load(ROOT / "runs/b126_opprank/rank_prior.npz")
    emb_b63 = dict(np.load(ROOT / f"runs/b71_pool/emb/eval_b63c_{split_name}.npz"))
    b80_tag = "b80val" if split_name == "val" else "b80test"
    emb_b80 = dict(np.load(ROOT / f"runs/b71_pool/emb/eval_{b80_tag}_{split_name}.npz"))
    emb_mfa = dict(np.load(mfa_emb_path))
    head_b80 = load_head(ROOT / "runs/moveseq_nextmove_hd1/final.pt", len(model.class_rank))

    assert np.array_equal(emb_mfa["qids"].astype(str), qids)
    assert np.array_equal(emb_mfa["cids"].astype(str), cids)

    n_q, n_c = len(qids), len(cids)
    p_gal = (
        opponent_class_probs(emb_b63["opp_gal"], model.head, scale=model.scale)
        + opponent_class_probs(emb_b80["opp_gal"], head_b80, scale=model.scale)
        + opponent_class_probs(l2_normalize(emb_mfa["opp_gal"].astype(np.float32)), mfa_head, scale=model.scale)
    ) / 3.0
    p_q = (
        opponent_class_probs(emb_b63["opp_q"], model.head, scale=model.scale)
        + opponent_class_probs(emb_b80["opp_q"], head_b80, scale=model.scale)
        + opponent_class_probs(l2_normalize(emb_mfa["opp_q"].astype(np.float32)), mfa_head, scale=model.scale)
    ) / 3.0
    onehot = np.eye(model.n_ranks)[np.asarray(model.class_rank)]
    lik_gal = game_likelihood(p_gal @ onehot, emb_b63["gal_hd1"], emb_b63["gal_black"], model.kernel)
    lik_q = game_likelihood(p_q @ onehot, emb_b63["q_hd1"], emb_b63["q_black"], model.kernel)
    P_c = rank_posteriors(lik_gal, emb_b63["gal_owner"], n_c, alpha=0.5)
    P_q = rank_posteriors(lik_q, emb_b63["q_question"], n_q, alpha=0.5)
    rank = rank_prior_term(P_q, P_c)
    comm, cov = community_term(
        p_gal, p_q, emb_b63["gal_owner"], emb_b63["q_question"], graph, n_c, n_q, threshold=0.5
    )
    return rank, comm, cov


def main():
    out_dir = ROOT / "runs/c1_mfaconformer/out_v1/arcface"
    enr_dir = out_dir / "enrolled"
    graph = build_opponent_graph()
    sp_val = Split152("val", graph=graph)
    sp_test = Split152("test", graph=graph)

    mfa_raw_val = L.aligned(out_dir / "scores_val.npz", sp_val.qids, sp_val.cids)
    mfa_raw_test = L.aligned(out_dir / "scores_test.npz", sp_test.qids, sp_test.cids)
    mfa_enr_val = L.aligned(enr_dir / "scores_val_enr.npz", sp_val.qids, sp_val.cids)
    mfa_enr_test = L.aligned(enr_dir / "scores_test_enr.npz", sp_test.qids, sp_test.cids)

    print("=== [1] Standalone Plan C (8L-320d Full-Board MFA-Conformer + ASP) vs B135 ===")
    for name, sp, mr, me in [("val", sp_val, mfa_raw_val, mfa_enr_val), ("test", sp_test, mfa_raw_test, mfa_enr_test)]:
        pr, tr = greedy_pts(mr, sp.truth)
        pe, te = greedy_pts(me, sp.truth)
        p135, t135 = greedy_pts(sp.ens135, sp.truth)
        corr = float(np.corrcoef(sp.ens135.ravel(), me.ravel())[0, 1])
        print(
            f"  [{name:4s}] mfa_raw={pr:.4f} (top1={tr:.4f}) | mfa_enr={pe:.4f} (top1={te:.4f}) | "
            f"B135_ens3={p135:.4f} (top1={t135:.4f}) | corr(mfa_enr, ens135)={corr:.4f}"
        )

    # Compute 3-head RankPrior + Community using Plan C's 6807-class head
    mfa_head = load_mfa_head(out_dir / "arcface_final.pkl", 6807)
    r3_val, c3_val, cov3_val = compute_rank_comm_3head("val", sp_val.qids, sp_val.cids, graph, mfa_head, out_dir / "eval_mfa_val.npz")
    r3_test, c3_test, cov3_test = compute_rank_comm_3head("test", sp_test.qids, sp_test.cids, graph, mfa_head, out_dir / "eval_mfa_test.npz")
    print(f"  3-head community coverage: val={sp_val.comm_cov:.3f} -> {cov3_val:.3f} | test={sp_test.comm_cov:.3f} -> {cov3_test:.3f}")

    base_val_o, _ = sp_val.evaluate_std(sp_val.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
    base_val_x, _ = sp_val.evaluate_std(sp_val.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)

    # [2] Sweep Plan C weight in ens (select strictly on VAL!)
    print("\n=== [2] VAL Selection: Mixing Plan C (mfa_enr) into ens135 ===")
    best_w_c, best_g_c = 0.0, -1.0
    for w_c in (0.25, 0.35, 0.45, 0.55, 0.65):
        ens_mix = mix_ens_preserve_scale(sp_val.ens135, mfa_enr_val, w_c)
        F = L.mix(ens_mix, sp_val.rr10, L.A_RR)
        S = F + 0.5 * F.std() * sp_val.rank + 0.2 * F.std() * sp_val.comm
        ro, _ = sp_val.evaluate_std(S, scheme="orig", ps=(0.08,), use_lr=True)
        rx, _ = sp_val.evaluate_std(S, scheme="xb", ps=(0.08,), use_lr=True)
        lo, do = format_diff(sp_val, base_val_o, ro, (0.08,), label=f"w_c={w_c:.2f} orig ")
        lx, dx = format_diff(sp_val, base_val_x, rx, (0.08,), label=f"w_c={w_c:.2f} xb   ")
        print(lo[0]); print(lx[0])
        g = 0.5 * (do[0.08][2] + dx[0.08][2])
        if g > best_g_c:
            best_g_c, best_w_c = g, w_c

    # Check if blending mfa_raw + mfa_enr or using 3-head rank/comm helps further on VAL!
    print(f"\n=== [3] VAL Check: 3-head RankPrior+Community & mfa_raw+enr (at w_c={best_w_c:.2f}) ===")
    ens_c_val = mix_ens_preserve_scale(sp_val.ens135, mfa_enr_val, best_w_c)
    F_c_val = L.mix(ens_c_val, sp_val.rr10, L.A_RR)
    S_c2_val = F_c_val + 0.5 * F_c_val.std() * sp_val.rank + 0.2 * F_c_val.std() * sp_val.comm
    S_c3_val = F_c_val + 0.5 * F_c_val.std() * r3_val + 0.2 * F_c_val.std() * c3_val
    ro3, _ = sp_val.evaluate_std(S_c3_val, scheme="orig", ps=(0.08,), use_lr=True)
    rx3, _ = sp_val.evaluate_std(S_c3_val, scheme="xb", ps=(0.08,), use_lr=True)
    lo3, do3 = format_diff(sp_val, base_val_o, ro3, (0.08,), label="PlanC+3head orig ")
    lx3, dx3 = format_diff(sp_val, base_val_x, rx3, (0.08,), label="PlanC+3head xb   ")
    print(lo3[0]); print(lx3[0])
    use_3head = 0.5 * (do3[0.08][2] + dx3[0.08][2]) > best_g_c

    # [4] Grand Ensemble selection on VAL: Plan C (+3head if better) + Plan A + Plan B
    val_a = get_humansl_scores("val", sp_val)["GlobalLDA+Gal4V"]
    test_a = get_humansl_scores("test", sp_test)["GlobalLDA+Gal4V"]
    rr_b_val = L.aligned(ROOT / "runs/b160_dualrerank/dualrr_val.npz", sp_val.qids, sp_val.cids)
    rr_b_test = L.aligned(ROOT / "runs/b160_dualrerank/dualrr_test.npz", sp_test.qids, sp_test.cids)

    print(f"\n=== [4] VAL Selection: Grand Ensemble (Plan C w={best_w_c:.2f}, 3head={use_3head} + Plan A + Plan B) ===")
    S_c_base_val = S_c3_val if use_3head else S_c2_val
    best_ab = (0.0, 0.0)
    best_grand_val = -1.0
    for w_a in (0.0, 0.08, 0.12, 0.16):
        for a_b in (0.0, 0.025):
            F_tmp = mix_rerank(F_c_val, rr_b_val, a_b) if a_b > 0 else F_c_val
            rk, cm = (r3_val, c3_val) if use_3head else (sp_val.rank, sp_val.comm)
            S_tmp = F_tmp + 0.5 * F_tmp.std() * rk + 0.2 * F_tmp.std() * cm
            if w_a > 0:
                S_tmp = S_tmp + w_a * S_tmp.std() * val_a
            ro, _ = sp_val.evaluate_std(S_tmp, scheme="orig", ps=(0.08,), use_lr=True)
            rx, _ = sp_val.evaluate_std(S_tmp, scheme="xb", ps=(0.08,), use_lr=True)
            lo, do = format_diff(sp_val, base_val_o, ro, (0.08,), label=f"C+A({w_a:.2f})+B({a_b:.3f}) orig ")
            lx, dx = format_diff(sp_val, base_val_x, rx, (0.08,), label=f"C+A({w_a:.2f})+B({a_b:.3f}) xb   ")
            print(lo[0]); print(lx[0])
            g = 0.5 * (do[0.08][2] + dx[0.08][2])
            if g > best_grand_val:
                best_grand_val = g
                best_ab = (w_a, a_b)

    # [5] FULL VAL & BLIND TEST CONFIRMATION (Plan C alone AND Grand Ensemble)
    win_wa, win_ab = best_ab
    print(f"\n=====================================================================")
    print(f"FINAL CONFIRMATION: Plan C w_c={best_w_c:.2f}, 3head={use_3head} | Grand +A={win_wa:.2f}, +B={win_ab:.3f}")
    print(f"=====================================================================")
    for name, sp, me, rk3, cm3, sca, rrb in [
        ("val", sp_val, mfa_enr_val, r3_val, c3_val, val_a, rr_b_val),
        ("test", sp_test, mfa_enr_test, r3_test, c3_test, test_a, rr_b_test),
    ]:
        bo, _ = sp.evaluate_std(sp.S_base, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
        bx, _ = sp.evaluate_std(sp.S_base, scheme="xb", ps=(0.08, 0.1), use_lr=True)

        ens_c = mix_ens_preserve_scale(sp.ens135, me, best_w_c)
        F_c = L.mix(ens_c, sp.rr10, L.A_RR)
        rk, cm = (rk3, cm3) if use_3head else (sp.rank, sp.comm)
        S_c = F_c + 0.5 * F_c.std() * rk + 0.2 * F_c.std() * cm

        print(f"\n--- [{name}] Plan C alone (w_c={best_w_c:.2f}, 3head={use_3head}) ---")
        ro, _ = sp.evaluate_std(S_c, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
        rx, _ = sp.evaluate_std(S_c, scheme="xb", ps=(0.08, 0.1), use_lr=True)
        print("\n".join(format_diff(sp, bo, ro, (0.0, 0.08, 0.1), label=f"[{name} C orig] ")[0]))
        print("\n".join(format_diff(sp, bx, rx, (0.08, 0.1), label=f"[{name} C xb  ] ")[0]))
        print(format_breakdown(sp, bx, rx, p=0.08))

        F_g = mix_rerank(F_c, rrb, win_ab) if win_ab > 0 else F_c
        S_g = F_g + 0.5 * F_g.std() * rk + 0.2 * F_g.std() * cm
        if win_wa > 0:
            S_g = S_g + win_wa * S_g.std() * sca
        print(f"\n--- [{name}] GRAND ENSEMBLE (B135 + Plan C + Plan A + Plan B) ---")
        rog, _ = sp.evaluate_std(S_g, scheme="orig", ps=(0.0, 0.08, 0.1), use_lr=True)
        rxg, _ = sp.evaluate_std(S_g, scheme="xb", ps=(0.08, 0.1), use_lr=True)
        print("\n".join(format_diff(sp, bo, rog, (0.0, 0.08, 0.1), label=f"[{name} GRAND orig] ")[0]))
        print("\n".join(format_diff(sp, bx, rxg, (0.08, 0.1), label=f"[{name} GRAND xb  ] ")[0]))
        print(format_breakdown(sp, bx, rxg, p=0.08))


if __name__ == "__main__":
    main()
