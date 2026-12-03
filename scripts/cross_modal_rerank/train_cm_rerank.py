"""Train & score Cross-Modal Disentangled Dual-Stream Bidirectional Reranker (Plan F2 / Issue #198).

Upgrades Plan B (`scripts/dual_rerank/train_dual_rerank.py`):
1. Cross-modal 1280d per-move style representation combining THREE distinct families:
   - B63c (256d Transformer) + B80 (256d Surprise-Pooled Transformer)
   - Plan C v1 (512d 8L-320d Full-Board Exact-Feature MFA-Conformer via `MFAConformerPyTorch`)
   - Causal post-move situational token h_sit[t] (256d)
2. 4D Causal Policy-Entropy & Sente-Forcing Dynamics (`ent4 = [surp, pre_ent, sente_drop, opp_surp]`):
   - Feeds non-linear route/style MLPs AND 12D fused Flash/Efficient-SDPA Q/K routing channels
     (matching wide-open strategic turns to wide-open strategic turns, and forcing sente moves to forcing sente moves).
3. Cross-modal hard-negative episode mining using concatenated `[L2(B63c), L2(PlanC_MFA)]` prototypes.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
for _cand in [Path("/content/gowho/src"), Path.cwd() / "src", HERE / "src_sync", HERE]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from gowho.data import GameStore
from gowho.localeval import load_questions
from gowho.models.training import lr_factor
from gowho.moveseq.evaluation import GameBatch
from gowho.moveseq.features import MAX_MOVES, store_features
from gowho.moveseq.inference import embed_games, load_checkpoint, load_pool_teacher
from gowho.moveseq.model import PAD, pad_games
from gowho.rerank.training import EpisodeSampler, nearest_players, select_rows
from gowho.splits import load_splits

from mfa_pytorch import MFAConformerPyTorch
from model_cm_rerank import CrossModalDualReranker

LOG_361 = math.log(361.0)


def resolve_dev() -> tuple[torch.device, str, torch.dtype]:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        dt = torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        return torch.device("cuda"), "cuda", dt
    return torch.device("cpu"), "cpu", torch.float32


@torch.no_grad()
def extract_cm_tokens(
    enc_sit,
    next_head,
    enc_id1,
    enc_id2,
    mfa_model: MFAConformerPyTorch,
    moves: np.ndarray,
    black: np.ndarray,
    hd1: np.ndarray,
    feats: np.ndarray,
    device: torch.device,
    amp_dev: str,
    amp_dtype: torch.dtype,
    batch_size: int = 156,
) -> list[dict[str, torch.Tensor]]:
    """Extract per-own-move cross-modal dual-stream features for each game in batch.

    Returns a list (one dict per game) with CPU float16/int16/uint8 tensors:
      sit:   (L_own, 256)  pre-move causal situation h_sit[t-1] (0 at ply 0)
      style: (L_own, 1280) cat([id1[t](256), id2[t](256), mfa[t](512), post_sit[t](256)])
      ply:   (L_own,) int16
      pt:    (L_own,) int16
      col:   (L_own,) uint8
      hd:    (L_own,) uint8
      ent4:  (L_own, 4) float16 [surp, pre_ent, sente_drop, opp_surp]
    """
    use_amp = amp_dev == "cuda"
    out = []
    n = len(moves)
    for s0 in range(0, n, batch_size):
        s1 = min(s0 + batch_size, n)
        real_b = s1 - s0
        m = torch.as_tensor(np.asarray(moves[s0:s1]), dtype=torch.long, device=device)
        length = max(int((m != PAD).sum(1).max()), 1)
        m = m[:, :length]
        b = torch.as_tensor(np.asarray(black[s0:s1]), device=device)
        h = torch.as_tensor(np.asarray(hd1[s0:s1]), device=device)
        f = torch.as_tensor(np.asarray(feats[s0:s1, :length]), device=device)

        with torch.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
            h_sit_causal, own = enc_sit.encode_tokens(m, b, h, f, causal=True)
            h_id1, _ = enc_id1.encode_tokens(m, b, h, f, causal=False)
            h_id2, _ = enc_id2.encode_tokens(m, b, h, f, causal=False)
            pre_sit = torch.cat([torch.zeros_like(h_sit_causal[:, :1]), h_sit_causal[:, :-1]], dim=1)

            logp_after = F.log_softmax(next_head(h_sit_causal).float(), dim=-1)
            ent_after = -(logp_after.exp() * logp_after).sum(-1) / LOG_361
            pre_ent = torch.cat([torch.ones_like(ent_after[:, :1]), ent_after[:, :-1]], dim=1)
            sente_drop = pre_ent - ent_after

            tgt = m[:, 1:].clamp_max(PAD - 1)
            pt_prob = logp_after[:, :-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).exp() * (m[:, 1:] != PAD)
            surp_all = 1.0 - torch.cat([pt_prob.new_zeros(len(m), 1), pt_prob], dim=1)
            opp_surp = torch.cat([torch.full_like(surp_all[:, :1], 0.5), surp_all[:, :-1]], dim=1)
            ent4_all = torch.stack([surp_all, pre_ent, sente_drop, opp_surp], dim=-1)

        h_mfa, _ = mfa_model.encode_mfa_tokens(m, b, h, f, causal=False)

        pre_sit_c = pre_sit[:real_b].to(torch.float16).cpu()
        style_c = torch.cat([h_id1[:real_b], h_id2[:real_b], h_mfa[:real_b], h_sit_causal[:real_b]], dim=-1).to(torch.float16).cpu()
        ent4_c = ent4_all[:real_b].to(torch.float16).cpu()
        own_c = own[:real_b].cpu()
        m_c = m[:real_b].cpu()
        b_c = b[:real_b].cpu()
        h_c = h[:real_b].cpu()
        ply_all = torch.arange(length, dtype=torch.int16)

        for i in range(real_b):
            idx = own_c[i]
            l_own = int(idx.sum())
            if l_own == 0:
                idx = torch.zeros(length, dtype=torch.bool)
                idx[0] = True
                l_own = 1
            out.append(
                {
                    "sit": pre_sit_c[i][idx],
                    "style": style_c[i][idx],
                    "ply": ply_all[idx],
                    "pt": m_c[i][idx].to(torch.int16),
                    "col": torch.full((l_own,), int(b_c[i]), dtype=torch.uint8),
                    "hd": torch.full((l_own,), int(h_c[i]), dtype=torch.uint8),
                    "ent4": ent4_c[i][idx],
                }
            )
    return out


def merge_and_pad(
    token_sets: list[list[dict[str, torch.Tensor]]],
    limit: int,
    device: torch.device,
    rng: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    merged = []
    for games in token_sets:
        d = {k: torch.cat([g[k] for g in games], dim=0) for k in games[0]}
        n_tok = len(d["ply"])
        if limit is not None and n_tok > limit:
            if rng is not None:
                sel = torch.randperm(n_tok, generator=rng)[:limit]
            else:
                sel = torch.linspace(0, n_tok - 1, limit).long()
            d = {k: v[sel] for k, v in d.items()}
        merged.append(d)

    L = max(max(len(d["ply"]) for d in merged), 1)
    N = len(merged)
    sit = torch.zeros(N, L, merged[0]["sit"].shape[-1], dtype=torch.float16)
    style = torch.zeros(N, L, merged[0]["style"].shape[-1], dtype=torch.float16)
    ply = torch.zeros(N, L, dtype=torch.long)
    pt = torch.full((N, L), PAD, dtype=torch.long)
    col = torch.zeros(N, L, dtype=torch.long)
    hd = torch.zeros(N, L, dtype=torch.long)
    ent4 = torch.zeros(N, L, 4, dtype=torch.float16)
    mask = torch.zeros(N, L, dtype=torch.bool)

    for i, d in enumerate(merged):
        k = len(d["ply"])
        sit[i, :k] = d["sit"]
        style[i, :k] = d["style"]
        ply[i, :k] = d["ply"].long()
        pt[i, :k] = d["pt"].long()
        col[i, :k] = d["col"].long()
        hd[i, :k] = d["hd"].long()
        ent4[i, :k] = d["ent4"]
        mask[i, :k] = True

    return {
        "sit": sit.to(device),
        "style": style.to(device),
        "ply": ply.to(device),
        "pt": pt.to(device),
        "col": col.to(device),
        "hd": hd.to(device),
        "ent4": ent4.to(device),
        "mask": mask.to(device),
    }


def extract_pool_token_sets(
    enc_sit,
    next_head,
    enc_id1,
    enc_id2,
    mfa_model: MFAConformerPyTorch,
    cand_csv: Path,
    q_csv: Path,
    device: torch.device,
    amp_dev: str,
    amp_dtype: torch.dtype,
):
    cands = pd.read_csv(cand_csv)
    galleries = list(cands.groupby("player_id", sort=True))
    cids = np.array([pid for pid, _ in galleries]).astype(str)
    sizes = [len(g) for _, g in galleries]
    gal_b = GameBatch.from_sgfs(
        [sgf for _, g in galleries for sgf in g["sgf_content"]],
        [c for _, g in galleries for c in g["color"]],
        1,
        MAX_MOVES,
    )
    meta, q_sgfs, q_colors = load_questions(q_csv)
    qids = meta["question_id"].to_numpy().astype(str)
    q_counts = [len(gs) for gs in q_sgfs]
    q_b = GameBatch.from_sgfs(
        [sgf for gs in q_sgfs for sgf in gs],
        [c for cs in q_colors for c in cs],
        1,
        MAX_MOVES,
    )
    t0 = time.time()
    g_toks = extract_cm_tokens(enc_sit, next_head, enc_id1, enc_id2, mfa_model, gal_b.moves, gal_b.black, gal_b.handicap, gal_b.features, device, amp_dev, amp_dtype, batch_size=256)
    q_toks = extract_cm_tokens(enc_sit, next_head, enc_id1, enc_id2, mfa_model, q_b.moves, q_b.black, q_b.handicap, q_b.features, device, amp_dev, amp_dtype, batch_size=256)
    g_sets, at = [], 0
    for sz in sizes:
        g_sets.append(g_toks[at : at + sz])
        at += sz
    q_sets, at = [], 0
    for sz in q_counts:
        q_sets.append(q_toks[at : at + sz])
        at += sz
    print(f"Extracted CM tokens for {len(qids)}Q x {len(cids)}C in {time.time()-t0:.1f}s", flush=True)
    return qids, cids, q_sets, g_sets


def score_extracted_pool(
    reranker: CrossModalDualReranker,
    qids: np.ndarray,
    cids: np.ndarray,
    q_sets: list,
    g_sets: list,
    base_scores_npz: Path,
    out_npz: Path,
    device: torch.device,
    amp_dev: str,
    amp_dtype: torch.dtype,
    top_k: int = 30,
    q_limit: int = 256,
    g_limit: int = 1024,
    sbase_scores_npz: Path | None = None,
) -> None:
    bs_data = dict(np.load(base_scores_npz))
    bq = bs_data["question_ids"].astype(str)
    bc = bs_data["candidate_ids"].astype(str)
    qpos = {q: i for i, q in enumerate(bq)}
    cpos = {c: i for i, c in enumerate(bc)}
    base_s = bs_data["scores"][np.ix_([qpos[q] for q in qids], [cpos[c] for c in cids])]

    sbase_s = None
    if sbase_scores_npz is not None and sbase_scores_npz.exists():
        sd = dict(np.load(sbase_scores_npz))
        sq = {q: i for i, q in enumerate(sd["question_ids"].astype(str))}
        sc = {c: i for i, c in enumerate(sd["candidate_ids"].astype(str))}
        sbase_s = sd["scores"][np.ix_([sq[q] for q in qids], [sc[c] for c in cids])]

    reranker.eval()
    use_amp = amp_dev == "cuda"
    g_pad_all = merge_and_pad(g_sets, g_limit, torch.device("cpu"), rng=None)
    with torch.no_grad():
        g_st_list, g_rt_list = [], []
        for s0 in range(0, len(cids), 64):
            s1 = min(s0 + 64, len(cids))
            with torch.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                gs, gr = reranker.encode_side(
                    g_pad_all["sit"][s0:s1].to(device),
                    g_pad_all["style"][s0:s1].to(device),
                    g_pad_all["ply"][s0:s1].to(device),
                    g_pad_all["pt"][s0:s1].to(device),
                    g_pad_all["col"][s0:s1].to(device),
                    g_pad_all["hd"][s0:s1].to(device),
                    g_pad_all["ent4"][s0:s1].to(device),
                    False,
                )
            g_st_list.append(gs.to(torch.float16).cpu())
            g_rt_list.append(gr.to(torch.float16).cpu())
        g_st_cpu = torch.cat(g_st_list, dim=0)
        g_rt_cpu = torch.cat(g_rt_list, dim=0)

    out_scores = np.full((len(qids), len(cids)), np.nan, dtype=np.float32)
    top_ens = np.argsort(-base_s, axis=1)[:, :top_k]
    if sbase_s is not None:
        top_sb = np.argsort(-sbase_s, axis=1)[:, :top_k]
        cand_lists = [np.array(sorted(set(a.tolist()) | set(b.tolist())), dtype=np.int64) for a, b in zip(top_ens, top_sb)]
        print(f"Union candidate pool: mean={np.mean([len(x) for x in cand_lists]):.1f}, max={max(len(x) for x in cand_lists)}", flush=True)
    else:
        cand_lists = [row for row in top_ens]

    t1 = time.time()
    with torch.no_grad():
        for qi in range(len(qids)):
            c_idx = cand_lists[qi]
            k_n = len(c_idx)
            qb = merge_and_pad([q_sets[qi]], q_limit, device, rng=None)
            with torch.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                qs, qr = reranker.encode_side(
                    qb["sit"], qb["style"], qb["ply"], qb["pt"], qb["col"], qb["hd"], qb["ent4"], True
                )
                g_e4 = g_pad_all["ent4"][c_idx].to(device)
                sc = reranker.score_pairs(
                    qs.expand(k_n, -1, -1), qr.expand(k_n, -1, -1),
                    qb["mask"].expand(k_n, -1), qb["col"].expand(k_n, -1),
                    qb["hd"].expand(k_n, -1), qb["ply"].expand(k_n, -1),
                    qb["ent4"][:, :, 1].expand(k_n, -1), qb["ent4"][:, :, 2].expand(k_n, -1),
                    g_st_cpu[c_idx].to(device), g_rt_cpu[c_idx].to(device),
                    g_pad_all["mask"][c_idx].to(device), g_pad_all["col"][c_idx].to(device),
                    g_pad_all["hd"][c_idx].to(device), g_pad_all["ply"][c_idx].to(device),
                    g_e4[:, :, 1], g_e4[:, :, 2],
                )
            out_scores[qi, c_idx] = sc.cpu().numpy()
            if (qi + 1) % 200 == 0 or (qi + 1) == len(qids):
                print(f"  scored {qi+1}/{len(qids)} ({time.time()-t1:.1f}s)", flush=True)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, scores=out_scores, question_ids=qids, candidate_ids=cids)
    print(f"Saved {out_npz}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/content/gowho/data"))
    ap.add_argument("--runs-root", type=Path, default=Path("/content/gowho/runs"))
    ap.add_argument("--mfa-ckpt", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/mfa_cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/gowho/runs/f2_cm_rerank"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--max-minutes", type=float, default=65.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--q-limit", type=int, default=256)
    ap.add_argument("--g-limit", type=int, default=768)
    ap.add_argument("--eval-g-limit", type=int, default=1024)
    ap.add_argument("--players-per-episode", type=int, default=12)
    ap.add_argument("--seed", type=int, default=198)
    ap.add_argument("--use-ogs", action="store_true")
    ap.add_argument("--player-splits", nargs="+", default=["train"])
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--score-only", type=Path, default=None)
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--score-pools", nargs="*", default=["val", "test", "pub2", "priv2"])
    ap.add_argument("--base-scores-dir", type=Path, default=Path("/content/gowho/runs/b135_bundle"))
    ap.add_argument("--tier2-scores-dir", type=Path, default=None)
    args = ap.parse_args()

    device, amp_dev, amp_dtype = resolve_dev()
    use_amp = amp_dev == "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mfa_ckpt = args.mfa_ckpt or (args.runs_root / "c1_mfaconformer/out_v1/arcface/arcface_final.pkl")
    print(f"Plan F2 CM-DualRerank device={device}, amp_dtype={amp_dtype}, mfa_ckpt={mfa_ckpt}", flush=True)

    teacher = load_pool_teacher(args.runs_root / "b84_head/nexthead/final.pt", 1.0, device)
    enc_sit, next_head = teacher.encoder, teacher.head
    enc_id1 = load_checkpoint(args.runs_root / "moveseq_nextmove_arc12/final.pt", device)
    enc_id2 = load_checkpoint(args.runs_root / "moveseq_nextmove_hd1/final.pt", device)
    for m in (enc_sit, next_head, enc_id1, enc_id2):
        m.eval().requires_grad_(False)
    mfa_model, _ = MFAConformerPyTorch.from_flax_pkl(mfa_ckpt, device, compute_dtype=torch.bfloat16)

    reranker = CrossModalDualReranker(dim=320, layers=2, heads=8, ffn=640).to(device)
    print(f"CrossModalDualReranker params: {sum(p.numel() for p in reranker.parameters())/1e6:.2f}M", flush=True)

    if args.score_only is None:
        if args.resume is not None and args.resume.exists():
            ck = torch.load(args.resume, map_location="cpu", weights_only=False)
            reranker.load_state_dict(ck["state"])
            print(f"Resumed weights from {args.resume} (prev_step={ck.get('step')})", flush=True)

        store = GameStore.open(args.data_root / "processed/train")
        splits = load_splits(args.data_root / "interim/splits_v2.csv")
        train_players = np.sort(splits.loc[splits["split"].isin(args.player_splits), "player_idx"].to_numpy())
        print(f"Selected {len(train_players)} players from splits={args.player_splits}", flush=True)
        by_p = select_rows(store.meta, max_handicap=1, seed=args.seed)
        need = 15
        players = [p for p in train_players if len(by_p.get(int(p), ())) >= need]
        player_rows = [by_p[int(p)] for p in players]
        rows = np.sort(np.concatenate(player_rows))
        feats_main = store_features(store, rows, 1, MAX_MOVES, args.cache_dir / "train_v1.npy")

        sources = [(
            np.asarray(store._moves), store.offsets,
            (store.meta["color"] == "B").to_numpy(), (store.meta["hd"] == 1).to_numpy(),
            rows, feats_main,
        )]
        n_main = len(store.meta)
        if args.use_ogs and (args.data_root / "processed/ogs/meta.parquet").exists():
            estore = GameStore.open(args.data_root / "processed/ogs")
            eby = select_rows(estore.meta, max_handicap=1, max_games=60, seed=args.seed)
            eplayers = sorted(p for p, r in eby.items() if len(r) >= need)
            erows_list = [eby[p] for p in eplayers]
            erows_all = np.sort(np.concatenate(erows_list))
            efeats = store_features(estore, erows_all, 1, MAX_MOVES, args.cache_dir / "ogs_rr_v1.npy")
            players = list(players) + [-1 - int(p) for p in eplayers]
            player_rows = player_rows + [n_main + r for r in erows_list]
            sources.append((
                np.asarray(estore._moves), estore.offsets,
                (estore.meta["color"] == "B").to_numpy(), (estore.meta["hd"] == 1).to_numpy(),
                erows_all, efeats,
            ))
            print(f"Added {len(eplayers)} OGS players to CM-reranker training.", flush=True)

        def fetch_batch(game_rows: np.ndarray):
            games, bl, hd, fs = [], [], [], []
            for g in game_rows:
                k = int(g >= n_main)
                i = int(g - n_main) if k else int(g)
                am, off, isb, ish, rarr, fmap = sources[k]
                games.append(am[off[i] : off[i + 1]])
                bl.append(isb[i])
                hd.append(ish[i])
                fs.append(np.asarray(fmap[np.searchsorted(rarr, i)]))
            return pad_games(games, MAX_MOVES), np.array(bl), np.array(hd), np.stack(fs)

        # Cross-modal hard negatives via concatenated [L2(B63c), L2(PlanC_MFA)] prototypes!
        nb_cache = args.cache_dir / f"cm_neighbours_n{len(players)}_ogs{int(args.use_ogs)}_s{args.seed}.npy"
        if nb_cache.exists():
            neighbours = np.load(nb_cache)
            assert len(neighbours) == len(players)
            print(f"Loaded cached CM neighbours {neighbours.shape} from {nb_cache}", flush=True)
        else:
            t_nb = time.time()
            rng = np.random.default_rng(args.seed)
            proto_rows = [rng.choice(r, min(10, len(r)), replace=False) for r in player_rows]
            flat = np.concatenate(proto_rows)
            mv_all, bl_all, hd_all, ft_all = fetch_batch(flat)
            emb1 = embed_games(enc_id1, mv_all, bl_all, hd_all, ft_all, batch_size=256, amp=use_amp)
            emb1 /= np.linalg.norm(emb1, axis=1, keepdims=True).clip(1e-12)
            emb_mfa_list = []
            with torch.no_grad():
                for s0 in range(0, len(mv_all), 256):
                    s1 = min(s0 + 256, len(mv_all))
                    mt = torch.as_tensor(mv_all[s0:s1], dtype=torch.long, device=device)
                    bt = torch.as_tensor(bl_all[s0:s1], device=device)
                    ht = torch.as_tensor(hd_all[s0:s1], device=device)
                    ft = torch.as_tensor(ft_all[s0:s1], device=device)
                    emb_mfa_list.append(mfa_model(mt, bt, ht, ft).cpu().numpy())
            emb2 = np.concatenate(emb_mfa_list, axis=0)
            emb2 /= np.linalg.norm(emb2, axis=1, keepdims=True).clip(1e-12)
            emb_cm = np.concatenate([emb1, emb2], axis=1)
            owner = np.repeat(np.arange(len(players)), [len(r) for r in proto_rows])
            protos = np.zeros((len(players), emb_cm.shape[1]), np.float32)
            np.add.at(protos, owner, emb_cm)
            neighbours = nearest_players(protos, 50, device if amp_dev == "cuda" else torch.device("cpu"))
            nb_cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(nb_cache, neighbours)
            print(f"Built & cached CM neighbours {neighbours.shape} in {time.time()-t_nb:.1f}s", flush=True)

        sampler = EpisodeSampler(
            player_rows, neighbours,
            players_per_episode=args.players_per_episode,
            gallery_size=10, query_sizes=(1, 2, 3, 5), seed=args.seed,
        )

        # Measure 5 warmup steps to dynamically adapt total cosine schedule if needed so LR reaches min_factor cleanly!
        opt = torch.optim.AdamW(reranker.parameters(), lr=args.lr, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dev == "cuda" and amp_dtype == torch.float16))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: lr_factor(s, warmup=400, total=args.steps, schedule="cosine", min_factor=0.02)
        )
        gen = torch.Generator().manual_seed(args.seed)
        t0 = time.time()
        rloss = racc = 0.0
        adapted_sched = False

        for step in range(1, args.steps + 1):
            ep = sampler.sample()
            n_gal = ep.gallery_rows.size
            grows = np.concatenate([ep.gallery_rows.ravel(), *ep.query_rows])
            toks = extract_cm_tokens(enc_sit, next_head, enc_id1, enc_id2, mfa_model, *fetch_batch(grows), device, amp_dev, amp_dtype)
            per = sampler.gallery_size
            g_sets = [toks[i * per : (i + 1) * per] for i in range(len(ep.players))]
            q_sets, at = [], n_gal
            for q in ep.query_rows:
                q_sets.append(toks[at : at + len(q)])
                at += len(q)
            q_b = merge_and_pad(q_sets, args.q_limit, device, gen)
            g_b = merge_and_pad(g_sets, args.g_limit, device, gen)

            reranker.train()
            nq, ng = len(ep.players), len(ep.players)
            rows_idx = torch.arange(nq, device=device).repeat_interleave(ng)
            cols_idx = torch.arange(ng, device=device).repeat(nq)
            with torch.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                q_st, q_rt = reranker.encode_side(q_b["sit"], q_b["style"], q_b["ply"], q_b["pt"], q_b["col"], q_b["hd"], q_b["ent4"], True)
                g_st, g_rt = reranker.encode_side(g_b["sit"], g_b["style"], g_b["ply"], g_b["pt"], g_b["col"], g_b["hd"], g_b["ent4"], False)
                logits = reranker.score_pairs(
                    q_st[rows_idx], q_rt[rows_idx], q_b["mask"][rows_idx], q_b["col"][rows_idx], q_b["hd"][rows_idx], q_b["ply"][rows_idx],
                    q_b["ent4"][rows_idx, :, 1], q_b["ent4"][rows_idx, :, 2],
                    g_st[cols_idx], g_rt[cols_idx], g_b["mask"][cols_idx], g_b["col"][cols_idx], g_b["hd"][cols_idx], g_b["ply"][cols_idx],
                    g_b["ent4"][cols_idx, :, 1], g_b["ent4"][cols_idx, :, 2],
                ).view(nq, ng)
            target = torch.arange(nq, device=device)
            loss = F.cross_entropy(logits, target)
            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(reranker.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(reranker.parameters(), 1.0)
                opt.step()
            sched.step()

            acc = float((logits.argmax(1) == target).float().mean())
            rloss = loss.item() if step == 1 else 0.98 * rloss + 0.02 * loss.item()
            racc = acc if step == 1 else 0.98 * racc + 0.02 * acc
            elapsed = (time.time() - t0) / 60.0

            # Dynamically calibrate total steps at step 25 so cosine decay finishes cleanly within max_minutes!
            if step == 25 and not adapted_sched:
                adapted_sched = True
                sec_per_step = (time.time() - t0) / 25.0
                affordable = int((args.max_minutes * 60.0 * 0.95) / max(sec_per_step, 1e-3))
                if affordable < args.steps:
                    new_total = max(4000, (affordable // 500) * 500)
                    print(f"[Auto-Calibrate] {sec_per_step:.3f}s/step -> adapting total steps {args.steps} -> {new_total} to complete full cosine schedule in {args.max_minutes:.0f}m!", flush=True)
                    args.steps = new_total
                    sched = torch.optim.lr_scheduler.LambdaLR(
                        opt,
                        lambda s, tot=new_total: lr_factor(s, warmup=min(400, tot // 10), total=tot, schedule="cosine", min_factor=0.02),
                        last_epoch=step,
                    )

            if step % 100 == 0 or step == args.steps or step == 5:
                print(f"step {step}/{args.steps} loss={rloss:.3f} ep_top1={racc:.3f} lr={sched.get_last_lr()[0]:.2e} {elapsed:.1f}m", flush=True)
            if step % 4000 == 0:
                torch.save({"model": reranker.kwargs, "state": reranker.state_dict(), "step": step}, args.out_dir / "latest.pt")
            if elapsed >= args.max_minutes or step >= args.steps:
                if elapsed >= args.max_minutes:
                    print(f"Stopped at step {step}: max_minutes={args.max_minutes}", flush=True)
                break
        ckpt_path = args.out_dir / "final.pt"
        torch.save({"model": reranker.kwargs, "state": reranker.state_dict(), "step": step}, ckpt_path)
        print(f"Saved {ckpt_path}", flush=True)
    else:
        ckpt_path = args.score_only
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        reranker.load_state_dict(ck["state"])
        print(f"Loaded CM reranker {ckpt_path} (step={ck.get('step')})", flush=True)

    pool_csvs = {
        "val": (args.data_root / "interim/v2/eval_v2_big/val/candidates.csv", args.data_root / "interim/v2/eval_v2_big/val/questions.csv"),
        "test": (args.data_root / "interim/v2/eval_v2_big/test/candidates.csv", args.data_root / "interim/v2/eval_v2_big/test/questions.csv"),
        "pub2": (args.data_root / "interim/official2/pub2/candidates.csv", args.data_root / "interim/official2/pub2/questions.csv"),
        "priv2": (args.data_root / "interim/official2/priv2/candidates.csv", args.data_root / "interim/official2/priv2/questions.csv"),
    }
    for ptag in args.score_pools:
        cc, qc = pool_csvs[ptag]
        bnpz = args.base_scores_dir / f"ens135_{ptag}.npz"
        sbnpz = args.base_scores_dir / f"sbase_{ptag}.npz"
        if not (cc.exists() and qc.exists() and bnpz.exists()):
            print(f"Skipping {ptag}: missing inputs ({cc}, {bnpz})", flush=True)
            continue
        print(f"\n=== Extracting & Scoring CrossModalDualReranker on {ptag} (top_k={args.top_k}) ===", flush=True)
        qids, cids, q_sets, g_sets = extract_pool_token_sets(
            enc_sit, next_head, enc_id1, enc_id2, mfa_model, cc, qc, device, amp_dev, amp_dtype
        )
        score_extracted_pool(
            reranker, qids, cids, q_sets, g_sets, bnpz,
            args.out_dir / f"dualrr_cm_{ptag}.npz",
            device, amp_dev, amp_dtype,
            top_k=args.top_k, q_limit=args.q_limit, g_limit=args.eval_g_limit,
            sbase_scores_npz=sbnpz if sbnpz.exists() else None,
        )
        if args.tier2_scores_dir is not None and ptag in ("pub2", "priv2"):
            t2_b = args.tier2_scores_dir / f"ens135_{ptag}.npz"
            t2_sb = args.tier2_scores_dir / f"sbase_{ptag}.npz"
            if t2_b.exists():
                print(f"=== Also scoring Tier-2 candidate union on {ptag} ===", flush=True)
                score_extracted_pool(
                    reranker, qids, cids, q_sets, g_sets, t2_b,
                    args.out_dir / f"dualrr_cm_tier2_{ptag}.npz",
                    device, amp_dev, amp_dtype,
                    top_k=args.top_k, q_limit=args.q_limit, g_limit=args.eval_g_limit,
                    sbase_scores_npz=t2_sb if t2_sb.exists() else None,
                )


if __name__ == "__main__":
    main()
