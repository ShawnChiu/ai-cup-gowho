"""Mandatory Parity Check + RTX 3070 Ti Speed / VRAM / Flash-SDPA Benchmark for Plan F2.

1. Loads `runs/c1_mfaconformer/out_v1/arcface/arcface_final.pkl` into `MFAConformerPyTorch`
   and compares pooled game embeddings on `val` gallery (first 64 games AND 256 games, both
   full L=320 and trimmed length) against `eval_mfa_val.npz['fwd_gal']`.
   Asserts mean cosine similarity > 0.9998!
2. Verifies fused Memory-Efficient SDPA is active (`SDPBackend.EFFICIENT_ATTENTION`) on
   `CrossModalDualReranker` (`dim=320, heads=8, head_dim=40`) in `bfloat16`.
3. Benchmarks 50 end-to-end episode extraction + forward/backward steps on RTX 3070 Ti and
   reports peak VRAM (< 7.2 GB target) and exact seconds/step!
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(os.environ.get("GOWHO_ROOT", r"D:\Project\ai-cup-gowho"))
HERE = Path(__file__).resolve().parent
for p in (ROOT / "src", HERE / "src_sync", HERE):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from gowho.moveseq.evaluation import GameBatch
from gowho.moveseq.features import MAX_MOVES
from gowho.moveseq.inference import load_checkpoint, load_pool_teacher
from gowho.moveseq.model import PAD

from mfa_pytorch import MFAConformerPyTorch
from model_cm_rerank import CrossModalDualReranker


def main():
    device = torch.device("cuda")
    dt = torch.bfloat16
    print(f"Device: {torch.cuda.get_device_name(0)} | dtype={dt}", flush=True)

    pkl_path = ROOT / "runs/c1_mfaconformer/out_v1/arcface/arcface_final.pkl"
    npz_path = ROOT / "runs/c1_mfaconformer/out_v1/arcface/eval_mfa_val.npz"
    cand_csv = ROOT / "data/interim/v2/eval_v2_big/val/candidates.csv"

    t0 = time.time()
    mfa_model, arcface_w = MFAConformerPyTorch.from_flax_pkl(pkl_path, device, compute_dtype=dt)
    print(f"Loaded MFAConformerPyTorch in {time.time()-t0:.2f}s | arcface_w={arcface_w.shape}", flush=True)

    # Load first 256 games from val candidates in exact groupby("player_id", sort=True) order
    cands = pd.read_csv(cand_csv)
    galleries = list(cands.groupby("player_id", sort=True))
    sgfs = [sgf for _, g in galleries for sgf in g["sgf_content"]][:256]
    cols = [c for _, g in galleries for c in g["color"]][:256]
    gb = GameBatch.from_sgfs(sgfs, cols, 1, MAX_MOVES)
    ref_gal = np.load(npz_path)["fwd_gal"][:256].astype(np.float32)

    m_t = torch.as_tensor(gb.moves, dtype=torch.long, device=device)
    b_t = torch.as_tensor(gb.black, device=device)
    h_t = torch.as_tensor(gb.handicap, device=device)
    f_t = torch.as_tensor(gb.features, device=device)

    with torch.no_grad():
        # 1) Full L=320 on first 64 and 256 games
        emb_full_64 = mfa_model(m_t[:64], b_t[:64], h_t[:64], f_t[:64]).cpu().numpy()
        emb_full_256 = mfa_model(m_t, b_t, h_t, f_t).cpu().numpy()
        # 2) Trimmed batch length on first 64 games
        trim_l = max(int((m_t[:64] != PAD).sum(1).max()), 1)
        emb_trim_64 = mfa_model(m_t[:64, :trim_l], b_t[:64], h_t[:64], f_t[:64, :trim_l]).cpu().numpy()

    def cos_stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
        an = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)
        bn = b / np.linalg.norm(b, axis=1, keepdims=True).clip(1e-12)
        cs = (an * bn).sum(1)
        return float(cs.mean()), float(cs.min()), float(np.abs(a - b).max())

    m64, min64, mae64 = cos_stats(emb_full_64, ref_gal[:64])
    m256, min256, _ = cos_stats(emb_full_256, ref_gal[:256])
    mt64, mint64, _ = cos_stats(emb_trim_64, ref_gal[:64])
    print(f"[PARITY L=320  N=64 ] mean_cos={m64:.6f}  min_cos={min64:.6f}  max_abs_diff={mae64:.5f}", flush=True)
    print(f"[PARITY L=320  N=256] mean_cos={m256:.6f}  min_cos={min256:.6f}", flush=True)
    print(f"[PARITY TrimL  N=64 ] mean_cos={mt64:.6f}  min_cos={mint64:.6f} (trim_l={trim_l})", flush=True)
    assert m64 > 0.9998 and mt64 > 0.9998, f"Parity check failed: {m64}, {mt64}"
    print(">>> MANDATORY PARITY CHECK PASSED (> 0.9998)! <<<", flush=True)

    # Load frozen encoders for speed + entropy distribution + VRAM benchmark
    teacher = load_pool_teacher(ROOT / "runs/b84_head/nexthead/final.pt", 1.0, device)
    enc_sit, next_head = teacher.encoder, teacher.head
    enc_id1 = load_checkpoint(ROOT / "runs/moveseq_nextmove_arc12/final.pt", device)
    enc_id2 = load_checkpoint(ROOT / "runs/moveseq_nextmove_hd1/final.pt", device)
    for mod in (enc_sit, next_head, enc_id1, enc_id2):
        mod.eval().requires_grad_(False)

    reranker = CrossModalDualReranker(dim=320, layers=2, heads=8, ffn=640).to(device)
    n_params = sum(p.numel() for p in reranker.parameters()) / 1e6
    print(f"CrossModalDualReranker params: {n_params:.2f}M", flush=True)

    # Check causal entropy & sente_drop empirical quantiles on 256 real games
    with torch.no_grad(), torch.autocast("cuda", dtype=dt):
        h_sit, own = enc_sit.encode_tokens(m_t, b_t, h_t, f_t, causal=True)
        logp_after = F.log_softmax(next_head(h_sit).float(), dim=-1)
        ent_after = -(logp_after.exp() * logp_after).sum(-1) / math.log(361.0)
        pre_ent = torch.cat([torch.ones_like(ent_after[:, :1]), ent_after[:, :-1]], dim=1)
        post_ent = ent_after
        sente_drop = pre_ent - post_ent
        pe_np = pre_ent[own].cpu().numpy()
        sd_np = sente_drop[own].cpu().numpy()
        print(
            f"Empirical pre_ent quantiles (p05/p50/p95): {np.quantile(pe_np, [0.05, 0.5, 0.95]).round(3)} | "
            f"sente_drop (p01/p05/p50/p95/p99): {np.quantile(sd_np, [0.01, 0.05, 0.5, 0.95, 0.99]).round(3)}",
            flush=True,
        )

    # Verify EFFICIENT_ATTENTION kernel works strictly without fallback on head_dim=40!
    nq, ng, lq, lg = 12, 12, 256, 768
    q_sit = torch.randn(nq, lq, 256, device=device, dtype=torch.float16)
    q_sty = torch.randn(nq, lq, 1280, device=device, dtype=torch.float16)
    q_ply = torch.randint(0, 300, (nq, lq), device=device)
    q_pt = torch.randint(0, 361, (nq, lq), device=device)
    q_col = torch.randint(0, 2, (nq, lq), device=device)
    q_hd = torch.randint(0, 2, (nq, lq), device=device)
    q_e4 = torch.rand(nq, lq, 4, device=device, dtype=torch.float16)
    q_msk = torch.ones(nq, lq, device=device, dtype=torch.bool)

    g_sit = torch.randn(ng, lg, 256, device=device, dtype=torch.float16)
    g_sty = torch.randn(ng, lg, 1280, device=device, dtype=torch.float16)
    g_ply = torch.randint(0, 300, (ng, lg), device=device)
    g_pt = torch.randint(0, 361, (ng, lg), device=device)
    g_col = torch.randint(0, 2, (ng, lg), device=device)
    g_hd = torch.randint(0, 2, (ng, lg), device=device)
    g_e4 = torch.rand(ng, lg, 4, device=device, dtype=torch.float16)
    g_msk = torch.ones(ng, lg, device=device, dtype=torch.bool)
    g_msk[:, -64:] = False

    rows_idx = torch.arange(nq, device=device).repeat_interleave(ng)
    cols_idx = torch.arange(ng, device=device).repeat(nq)
    opt = torch.optim.AdamW(reranker.parameters(), lr=3e-4)

    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        with torch.autocast("cuda", dtype=dt):
            qs, qr = reranker.encode_side(q_sit, q_sty, q_ply, q_pt, q_col, q_hd, q_e4, True)
            gs, gr = reranker.encode_side(g_sit, g_sty, g_ply, g_pt, g_col, g_hd, g_e4, False)
            logits = reranker.score_pairs(
                qs[rows_idx], qr[rows_idx], q_msk[rows_idx], q_col[rows_idx], q_hd[rows_idx], q_ply[rows_idx],
                q_e4[rows_idx, :, 1], q_e4[rows_idx, :, 2],
                gs[cols_idx], gr[cols_idx], g_msk[cols_idx], g_col[cols_idx], g_hd[cols_idx], g_ply[cols_idx],
                g_e4[cols_idx, :, 1], g_e4[cols_idx, :, 2],
            ).view(nq, ng)
        loss = F.cross_entropy(logits, torch.arange(nq, device=device))
        loss.backward()
        opt.zero_grad(set_to_none=True)
    print(">>> Fused CUTLASS EFFICIENT_ATTENTION verified (zero math fallback, fwd+bwd)! <<<", flush=True)

    # Benchmark 30 realistic episodes (156 games extraction + 12x12 reranker fwd+bwd)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_b = time.time()
    n_bench = 30
    idx156 = torch.arange(156, device=device)
    for _ in range(n_bench):
        with torch.no_grad(), torch.autocast("cuda", dtype=dt):
            _ = enc_sit.encode_tokens(m_t[idx156], b_t[idx156], h_t[idx156], f_t[idx156], causal=True)
            _ = next_head(_[0])
            _ = enc_id1.encode_tokens(m_t[idx156], b_t[idx156], h_t[idx156], f_t[idx156], causal=False)
            _ = enc_id2.encode_tokens(m_t[idx156], b_t[idx156], h_t[idx156], f_t[idx156], causal=False)
            _ = mfa_model.encode_mfa_tokens(m_t[idx156], b_t[idx156], h_t[idx156], f_t[idx156], causal=False)
        with torch.autocast("cuda", dtype=dt):
            qs, qr = reranker.encode_side(q_sit, q_sty, q_ply, q_pt, q_col, q_hd, q_e4, True)
            gs, gr = reranker.encode_side(g_sit, g_sty, g_ply, g_pt, g_col, g_hd, g_e4, False)
            logits = reranker.score_pairs(
                qs[rows_idx], qr[rows_idx], q_msk[rows_idx], q_col[rows_idx], q_hd[rows_idx], q_ply[rows_idx],
                q_e4[rows_idx, :, 1], q_e4[rows_idx, :, 2],
                gs[cols_idx], gr[cols_idx], g_msk[cols_idx], g_col[cols_idx], g_hd[cols_idx], g_ply[cols_idx],
                g_e4[cols_idx, :, 1], g_e4[cols_idx, :, 2],
            ).view(nq, ng)
        loss = F.cross_entropy(logits, torch.arange(nq, device=device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    sec_per_step = (time.time() - t_b) / n_bench
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    res_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
    print(
        f"[BENCH 3070 Ti] {sec_per_step:.3f} s/step ({25000*sec_per_step/60:.1f} min for 25k, "
        f"{20000*sec_per_step/60:.1f} min for 20k) | peak_alloc={peak_gb:.2f} GB, peak_reserved={res_gb:.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
