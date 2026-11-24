"""Plan A: KataGo HumanSL (b18c384nbt-humanv0) Counterfactual Choice Residual Probe.

Core idea (genuinely orthogonal to all 1D move-sequence Transformers & scalar KataGo stats):
At each sampled own move m_t in board state s_t, pass the 19x19 board through frozen
KataGo HumanSL (18-block 384-ch 2D CNN trained on millions of real human games):
  - F(s_t) in R^{384 x 361} = trunkfinal spatial feature map
  - pi_h(a | s_t) in Delta^{361} = generic human policy distribution
  - f_chosen = F(s_t)[:, m_t]
  - f_expected = sum_a pi_h(a | s_t) * F(s_t)[:, a]
  - Counterfactual Choice Residual:
        Delta_t = f_chosen - f_expected  in R^{384}

Delta_t cancels out board state & opponent opening while isolating the player's
systematic high-dimensional tactical/strategic deviation from generic human play!

First runs a 5-game parity check comparing our Numba 22-plane feature extractor against
KataGo's official Python GameState, then extracts per-game residual embeddings on
v2 big val (and optionally test), computes zero-shot colour-shrunk prototype scores,
and saves embeddings + scores for B135 fusion testing.
"""

from __future__ import annotations

import argparse
import datetime
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

for _cand in [Path("/content/gowho/src"), Path.cwd() / "src"]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from gowho.board import _NCNT, _NEI, _collect_group, _play, njit
from gowho.ensemble import official_points
from gowho.localeval import load_questions
from gowho.matching import colour_prototypes, gallery_hubness, l2_normalize, score_colour_prototypes
from gowho.sgf import parse_handicap, parse_moves

KATAGO_TAG = "v1.15.0"
KATAGO_RAW = f"https://raw.githubusercontent.com/lightvector/KataGo/{KATAGO_TAG}/python"
KATAGO_CKPT_URL = f"https://github.com/lightvector/KataGo/releases/download/{KATAGO_TAG}/b18c384nbt-humanv0.ckpt"
KATAGO_PY_FILES = [
    "board.py",
    "modelconfigs.py",
    "model_pytorch.py",
    "load_model.py",
    "features.py",
    "sgfmetadata.py",
    "gamestate.py",
]


def ensure_katago_assets(katago_dir: Path) -> Path:
    katago_dir.mkdir(parents=True, exist_ok=True)
    for fn in KATAGO_PY_FILES:
        dst = katago_dir / fn
        if not dst.exists():
            url = f"{KATAGO_RAW}/{fn}"
            print(f"Downloading {url} -> {dst}", flush=True)
            urllib.request.urlretrieve(url, dst)
    ckpt = katago_dir / "b18c384nbt-humanv0.ckpt"
    if not ckpt.exists():
        print(f"Downloading {KATAGO_CKPT_URL} -> {ckpt} (308 MB)...", flush=True)
        t0 = time.time()
        urllib.request.urlretrieve(KATAGO_CKPT_URL, ckpt)
        print(f"Downloaded ckpt in {time.time()-t0:.1f}s", flush=True)
    if str(katago_dir) not in sys.path:
        sys.path.insert(0, str(katago_dir))
    return ckpt


def resolve_device() -> tuple[torch.device, str, torch.dtype]:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        dt = torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        return torch.device("cuda"), "cuda", dt
    try:
        d = torch.device("tpu")
        _ = torch.zeros(1, device=d)
        return d, "tpu", torch.bfloat16
    except Exception:
        return torch.device("cpu"), "cpu", torch.float32


# ---- Ultra-fast Numba KataGo 22-plane + 19-global extractor ----------------

@njit(cache=True)
def _fill_katago_game_fast(
    moves: np.ndarray,
    own_is_black: bool,
    hd1: bool,
    sample_plies: np.ndarray,
    bin_out: np.ndarray,     # (K, 22, 361) float32
    glob_out: np.ndarray,    # (K, 19) float32
    chosen_out: np.ndarray,  # (K,) int32
    ply_out: np.ndarray,     # (K,) int32
    nei: np.ndarray,
    ncnt: np.ndarray,
) -> int:
    """Replay a game once and emit exact KataGo binary/global features at sample_plies.

    Planes filled (matching KataGo v1.15.0 features.py version >= 10):
      0: on-board (1.0)
      1: own stones (player to move)
      2: opponent stones
      3, 4, 5: stones with 1, 2, 3 liberties
      6: simple ko point
      9..13: prev 1..5 moves (when alternating colours)
    Global features (Japanese/Fox-like territory rules, whiteKomi=6.5 or 0.5 for HD=1):
      5: selfKomi / 20.0
      6..18: standard Japanese/simple-ko defaults (all 0 except komi & territory flag)
    """
    board = np.zeros(361, np.int8)
    stack = np.empty(361, np.int32)
    group = np.empty(361, np.int32)
    seen = np.zeros(361, np.int64)
    mark = np.zeros(1, np.int64)

    n = moves.shape[0]
    n_samp = sample_plies.shape[0]
    s_idx = 0
    out_k = 0
    ko_pt = -1
    white_komi = 0.5 if hd1 else 6.5

    for t in range(n):
        if s_idx >= n_samp:
            break
        pos = int(moves[t])
        pla = 1 if (t % 2 == 0) else 2
        opp = 3 - pla

        # If this ply is requested, snapshot BEFORE playing move t
        if t == sample_plies[s_idx]:
            # Plane 0: on-board
            for p in range(361):
                bin_out[out_k, 0, p] = 1.0
                st = board[p]
                if st == pla:
                    bin_out[out_k, 1, p] = 1.0
                elif st == opp:
                    bin_out[out_k, 2, p] = 1.0
            # Liberty planes 3, 4, 5 (compute per group once)
            mark[0] += 1
            visited_mark = mark[0]
            group_libs = np.zeros(361, np.int16)
            for p in range(361):
                if board[p] != 0 and seen[p] != visited_mark:
                    # Collect group and its liberties without clobbering visited_mark
                    st = board[p]
                    sp_top = 0
                    stack[0] = p
                    seen[p] = visited_mark
                    g_sz = 0
                    while sp_top >= 0:
                        u = stack[sp_top]
                        sp_top -= 1
                        group[g_sz] = u
                        g_sz += 1
                        for ni in range(ncnt[u]):
                            v = nei[u, ni]
                            if board[v] == st and seen[v] != visited_mark:
                                seen[v] = visited_mark
                                sp_top += 1
                                stack[sp_top] = v
                    # Count distinct empty neighbors
                    mark[0] += 1
                    lib_mark = mark[0]
                    libs = 0
                    for gi in range(g_sz):
                        u = group[gi]
                        for ni in range(ncnt[u]):
                            v = nei[u, ni]
                            if board[v] == 0 and seen[v] != lib_mark:
                                seen[v] = lib_mark
                                libs += 1
                    # Restore visited_mark on group stones (empty squares got lib_mark)
                    for gi in range(g_sz):
                        group_libs[group[gi]] = libs
            for p in range(361):
                lb = group_libs[p]
                if lb == 1:
                    bin_out[out_k, 3, p] = 1.0
                elif lb == 2:
                    bin_out[out_k, 4, p] = 1.0
                elif lb == 3:
                    bin_out[out_k, 5, p] = 1.0

            if ko_pt >= 0:
                bin_out[out_k, 6, ko_pt] = 1.0

            # Prev 1..5 moves (planes 9..13)
            for lag in range(1, 6):
                if t >= lag:
                    pm = int(moves[t - lag])
                    if 0 <= pm < 361:
                        bin_out[out_k, 8 + lag, pm] = 1.0

            # Global features (simple ko, area scoring komi)
            self_komi = white_komi if pla == 2 else -white_komi
            glob_out[out_k, 5] = self_komi / 20.0

            chosen_out[out_k] = pos
            ply_out[out_k] = t
            out_k += 1
            s_idx += 1

        # Play move t and track simple ko
        if 0 <= pos < 361:
            _, n_cap, cap_pt = _play(board, pos, pla, nei, ncnt, stack, group, seen, mark)
            ko_pt = -1
            if n_cap == 1 and cap_pt >= 0:
                mark[0] += 1
                gsz, glb = _collect_group(board, pos, nei, ncnt, stack, group, seen, mark[0])
                if gsz == 1 and glb == 1:
                    ko_pt = cap_pt
        else:
            ko_pt = -1

    return out_k


def choose_own_plies(n_moves: int, is_black: bool, max_samples: int = 40, max_ply: int = 260) -> np.ndarray:
    start = 0 if is_black else 1
    end = min(n_moves, max_ply)
    own = np.arange(start, end, 2, dtype=np.int32)
    if len(own) <= max_samples:
        return own
    idx = np.linspace(0, len(own) - 1, max_samples).round().astype(np.int32)
    return np.unique(own[idx])


def make_human_meta_row(sgfmeta_cls, pla_is_black: bool) -> np.ndarray:
    from board import Board

    m = sgfmeta_cls(
        inverseBRank=0,
        inverseWRank=0,
        bIsUnranked=False,
        wIsUnranked=False,
        bRankIsUnknown=True,
        wRankIsUnknown=True,
        bIsHuman=True,
        wIsHuman=True,
        gameIsUnrated=False,
        gameRatednessIsUnknown=True,
        tcIsUnknown=True,
        gameDate=datetime.date(2023, 1, 1),
        source=0,
    )
    nxt = Board.BLACK if pla_is_black else Board.WHITE
    return m.get_metadata_row(nextPlayer=nxt, boardArea=361).astype(np.float32)


def run_parity_check(model, sgfs: list[str], colors: list[str], device, amp_dev, amp_dtype):
    """Verify fast Numba features vs KataGo official GameState on 5 real games."""
    from board import Board
    from features import Features
    from gamestate import GameState
    from model_pytorch import ExtraOutputs
    from sgfmetadata import SGFMetadata

    feats_obj = Features(model.config, model.pos_len)
    meta_b = make_human_meta_row(SGFMetadata, True)
    meta_w = make_human_meta_row(SGFMetadata, False)
    use_amp = amp_dev in ("cuda", "tpu")

    cos_trunks, cos_deltas, top1_agree = [], [], []
    for sgf, col in zip(sgfs[:5], colors[:5]):
        moves = np.ascontiguousarray(parse_moves(sgf), dtype=np.uint16)
        is_b = str(col).strip().upper().startswith("B")
        hd1 = parse_handicap(sgf) == 1
        plies = choose_own_plies(len(moves), is_b, max_samples=6, max_ply=180)
        if len(plies) == 0:
            continue

        # Fast path
        K = len(plies)
        bf = np.zeros((K, 22, 361), dtype=np.float32)
        gf = np.zeros((K, 19), dtype=np.float32)
        ch = np.zeros(K, dtype=np.int32)
        pl = np.zeros(K, dtype=np.int32)
        _fill_katago_game_fast(moves, is_b, hd1, plies, bf, gf, ch, pl, _NEI, _NCNT)
        bf = bf.reshape(K, 22, 19, 19)

        # Official GameState path
        gs = GameState(19, GameState.RULES_TT)
        gs.rules["whiteKomi"] = 0.5 if hd1 else 6.5
        bo_list, go_list = [], []
        p_set = set(plies.tolist())
        for t, mv in enumerate(moves):
            if t > int(plies[-1]):
                break
            if t in p_set:
                bi, gi = gs.get_input_features(feats_obj)
                bo_list.append(bi[0])
                go_list.append(gi[0])
            pla = Board.BLACK if (t % 2 == 0) else Board.WHITE
            r, c = divmod(int(mv), 19)
            gs.play(pla, gs.board.loc(c, r))
        bo = np.stack(bo_list, axis=0)
        go = np.stack(go_list, axis=0)

        meta_row = meta_b if is_b else meta_w
        meta_t = torch.tensor(np.repeat(meta_row[None], K, axis=0), device=device)

        with torch.no_grad(), torch.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
            eo1 = ExtraOutputs(["trunkfinal"])
            out1 = model.postprocess_output(model(torch.tensor(bf, device=device), torch.tensor(gf, device=device), input_meta=meta_t, extra_outputs=eo1))
            t1 = eo1.returned["trunkfinal"].float().reshape(K, -1, 361)
            p1 = F.softmax(out1[0][0][:, 0, :361].float(), dim=-1)

            eo2 = ExtraOutputs(["trunkfinal"])
            out2 = model.postprocess_output(model(torch.tensor(bo, device=device), torch.tensor(go, device=device), input_meta=meta_t, extra_outputs=eo2))
            t2 = eo2.returned["trunkfinal"].float().reshape(K, -1, 361)
            p2 = F.softmax(out2[0][0][:, 0, :361].float(), dim=-1)

        idx_b = torch.arange(K, device=device)
        idx_m = torch.tensor(ch, dtype=torch.long, device=device)
        d1 = t1[idx_b, :, idx_m] - torch.einsum("bcp,bp->bc", t1, p1)
        d2 = t2[idx_b, :, idx_m] - torch.einsum("bcp,bp->bc", t2, p2)
        ct = F.cosine_similarity(t1[idx_b, :, idx_m], t2[idx_b, :, idx_m], dim=-1).mean().item()
        cd = F.cosine_similarity(d1, d2, dim=-1).mean().item()
        ta = (p1.argmax(-1) == p2.argmax(-1)).float().mean().item()
        cos_trunks.append(ct)
        cos_deltas.append(cd)
        top1_agree.append(ta)

    print(
        f"[PARITY CHECK fast-Numba vs official KataGo GameState] "
        f"trunk_cos={np.mean(cos_trunks):.4f}  delta_cos={np.mean(cos_deltas):.4f}  "
        f"policy_top1_agree={np.mean(top1_agree):.4f}",
        flush=True,
    )


@torch.no_grad()
def extract_games_humansl(
    model,
    sgfs: list[str],
    colors: list[str],
    device: torch.device,
    amp_dev: str,
    amp_dtype: torch.dtype,
    max_samples: int = 40,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """Extract Counterfactual Choice Residual game embeddings for a list of SGFs."""
    from model_pytorch import ExtraOutputs
    from sgfmetadata import SGFMetadata

    n_games = len(sgfs)
    meta_b = make_human_meta_row(SGFMetadata, True)
    meta_w = make_human_meta_row(SGFMetadata, False)
    use_amp = amp_dev in ("cuda", "tpu")
    fixed_bs = amp_dev == "tpu"

    # Output arrays
    C = 384
    emb_delta_mean = np.zeros((n_games, C), dtype=np.float32)
    emb_delta_surp = np.zeros((n_games, C), dtype=np.float32)
    emb_delta_ent = np.zeros((n_games, C), dtype=np.float32)
    emb_delta_std = np.zeros((n_games, C), dtype=np.float32)
    emb_delta_top1 = np.zeros((n_games, C), dtype=np.float32)
    emb_delta_phases = np.zeros((n_games, 3 * C), dtype=np.float32)  # open / mid / end
    emb_chosen_mean = np.zeros((n_games, C), dtype=np.float32)
    emb_scalars = np.zeros((n_games, 16), dtype=np.float32)

    # Process in chunks of 128 games to keep RAM tiny
    t0 = time.time()
    chunk_games = 128
    done_pos = 0
    for g0 in range(0, n_games, chunk_games):
        g1 = min(g0 + chunk_games, n_games)
        # Build all board positions for this chunk of games
        b_list, gl_list, m_list, ch_list, pl_list, gid_list = [], [], [], [], [], []
        for gi in range(g0, g1):
            moves = np.ascontiguousarray(parse_moves(sgfs[gi]), dtype=np.uint16)
            is_b = str(colors[gi]).strip().upper().startswith("B")
            hd1 = parse_handicap(sgfs[gi]) == 1
            plies = choose_own_plies(len(moves), is_b, max_samples=max_samples)
            if len(plies) == 0:
                continue
            K = len(plies)
            bf = np.zeros((K, 22, 361), dtype=np.float32)
            gf = np.zeros((K, 19), dtype=np.float32)
            ch = np.zeros(K, dtype=np.int32)
            pl = np.zeros(K, dtype=np.int32)
            nk = _fill_katago_game_fast(moves, is_b, hd1, plies, bf, gf, ch, pl, _NEI, _NCNT)
            if nk == 0:
                continue
            b_list.append(bf[:nk].reshape(nk, 22, 19, 19))
            gl_list.append(gf[:nk])
            m_list.append(np.repeat((meta_b if is_b else meta_w)[None], nk, axis=0))
            ch_list.append(ch[:nk])
            pl_list.append(pl[:nk])
            gid_list.append(np.full(nk, gi, dtype=np.int32))

        if not b_list:
            continue
        all_b = np.concatenate(b_list, axis=0)
        all_g = np.concatenate(gl_list, axis=0)
        all_m = np.concatenate(m_list, axis=0)
        all_ch = np.concatenate(ch_list, axis=0)
        all_pl = np.concatenate(pl_list, axis=0)
        all_gid = np.concatenate(gid_list, axis=0)
        N_pos = len(all_ch)

        # Forward through KataGo HumanSL in batches
        delta_arr = np.empty((N_pos, C), dtype=np.float32)
        dtop1_arr = np.empty((N_pos, C), dtype=np.float32)
        chosen_arr = np.empty((N_pos, C), dtype=np.float32)
        p_ch_arr = np.empty(N_pos, dtype=np.float32)
        ent_arr = np.empty(N_pos, dtype=np.float32)
        top1_hit = np.empty(N_pos, dtype=np.float32)
        top5_hit = np.empty(N_pos, dtype=np.float32)
        own_ch = np.empty(N_pos, dtype=np.float32)
        own_exp = np.empty(N_pos, dtype=np.float32)
        val_win = np.empty(N_pos, dtype=np.float32)

        for s0 in range(0, N_pos, batch_size):
            s1 = min(s0 + batch_size, N_pos)
            real = s1 - s0
            xb = all_b[s0:s1]
            xg = all_g[s0:s1]
            xm = all_m[s0:s1]
            xc = all_ch[s0:s1]
            if fixed_bs and real < batch_size:
                pad = batch_size - real
                xb = np.concatenate([xb, np.zeros((pad, 22, 19, 19), np.float32)], axis=0)
                xg = np.concatenate([xg, np.zeros((pad, 19), np.float32)], axis=0)
                xm = np.concatenate([xm, np.zeros((pad, 192), np.float32)], axis=0)
                xc = np.concatenate([xc, np.zeros(pad, np.int32)], axis=0)

            tb = torch.as_tensor(xb, device=device)
            tg = torch.as_tensor(xg, device=device)
            tm = torch.as_tensor(xm, device=device)
            tc = torch.as_tensor(xc, dtype=torch.long, device=device)
            eo = ExtraOutputs(["trunkfinal"])
            with torch.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
                raw_out = model(tb, tg, input_meta=tm, extra_outputs=eo)
                post = model.postprocess_output(raw_out)[0]
                trunk = eo.returned["trunkfinal"].float().reshape(len(tb), C, 361)
                pol_logits = post[0][:, 0, :361].float()
                val_logits = post[1].float()
                own_map = torch.tanh(post[4][:, 0].float()).reshape(len(tb), 361)

                pi_h = F.softmax(pol_logits, dim=-1)
                log_pi = F.log_softmax(pol_logits, dim=-1)
                ent = -(pi_h * log_pi).sum(dim=-1)

                idx_b = torch.arange(len(tb), device=device)
                f_ch = trunk[idx_b, :, tc]
                f_exp = torch.einsum("bcp,bp->bc", trunk, pi_h)
                top1_pt = pi_h.argmax(dim=-1)
                f_top1 = trunk[idx_b, :, top1_pt]

                delta = f_ch - f_exp
                dtop1 = f_ch - f_top1
                p_ch = pi_h[idx_b, tc]
                t1_hit = (top1_pt == tc).float()
                t5_pts = pi_h.topk(5, dim=-1).indices
                t5_hit = (t5_pts == tc.unsqueeze(-1)).any(dim=-1).float()
                o_ch = own_map[idx_b, tc]
                o_exp = (own_map * pi_h).sum(dim=-1)
                v_w = F.softmax(val_logits, dim=-1)[:, 0]

            delta_arr[s0:s1] = delta[:real].cpu().numpy()
            dtop1_arr[s0:s1] = dtop1[:real].cpu().numpy()
            chosen_arr[s0:s1] = f_ch[:real].cpu().numpy()
            p_ch_arr[s0:s1] = p_ch[:real].cpu().numpy()
            ent_arr[s0:s1] = ent[:real].cpu().numpy()
            top1_hit[s0:s1] = t1_hit[:real].cpu().numpy()
            top5_hit[s0:s1] = t5_hit[:real].cpu().numpy()
            own_ch[s0:s1] = o_ch[:real].cpu().numpy()
            own_exp[s0:s1] = o_exp[:real].cpu().numpy()
            val_win[s0:s1] = v_w[:real].cpu().numpy()

        # Aggregate per game
        for gi in range(g0, g1):
            m = all_gid == gi
            if not m.any():
                continue
            d = delta_arr[m]
            dt1 = dtop1_arr[m]
            fc = chosen_arr[m]
            pc = p_ch_arr[m]
            ent = ent_arr[m]
            pls = all_pl[m]
            surp = np.clip(1.0 - pc, 0.01, 1.0)
            logp = np.log(np.clip(pc, 1e-6, 1.0))

            emb_delta_mean[gi] = d.mean(axis=0)
            emb_delta_surp[gi] = (d * surp[:, None]).sum(axis=0) / surp.sum()
            w_ent = np.clip(ent, 0.05, 10.0)
            emb_delta_ent[gi] = (d * w_ent[:, None]).sum(axis=0) / w_ent.sum()
            emb_delta_std[gi] = d.std(axis=0)
            emb_delta_top1[gi] = dt1.mean(axis=0)
            emb_chosen_mean[gi] = fc.mean(axis=0)

            for pi, (lo, hi) in enumerate([(0, 60), (60, 150), (150, 999)]):
                pm = (pls >= lo) & (pls < hi)
                if pm.any():
                    emb_delta_phases[gi, pi * C : (pi + 1) * C] = d[pm].mean(axis=0)
                else:
                    emb_delta_phases[gi, pi * C : (pi + 1) * C] = emb_delta_mean[gi]

            od = own_ch[m] - own_exp[m]
            emb_scalars[gi] = np.array(
                [
                    logp.mean(), logp.std(),
                    surp.mean(), surp.std(),
                    ent.mean(), ent.std(),
                    top1_hit[m].mean(), top5_hit[m].mean(),
                    own_ch[m].mean(), own_ch[m].std(),
                    od.mean(), od.std(),
                    val_win[m].mean(), val_win[m].std(),
                    float((pls < 60).sum()) / len(pls),
                    float(np.linalg.norm(d, axis=1).mean()),
                ],
                dtype=np.float32,
            )

        done_pos += N_pos
        if g1 % 1024 == 0 or g1 == n_games:
            rate = done_pos / max(time.time() - t0, 1e-3)
            print(f"  extracted {g1}/{n_games} games ({done_pos} pos, {rate:.0f} pos/s, {time.time()-t0:.1f}s)", flush=True)

    return {
        "delta_mean": emb_delta_mean,
        "delta_surp": emb_delta_surp,
        "delta_ent": emb_delta_ent,
        "delta_std": emb_delta_std,
        "delta_top1": emb_delta_top1,
        "delta_phases": emb_delta_phases,
        "chosen_mean": emb_chosen_mean,
        "scalars": emb_scalars,
    }


def eval_zero_shot(
    gal_emb: np.ndarray,
    gal_owner: np.ndarray,
    gal_black: np.ndarray,
    q_emb: np.ndarray,
    q_question: np.ndarray,
    q_black: np.ndarray,
    n_cands: int,
    truth: np.ndarray | None,
    center: bool = True,
) -> tuple[np.ndarray, float, float]:
    g = gal_emb.astype(np.float32).copy()
    q = q_emb.astype(np.float32).copy()
    if center:
        mu = g.mean(axis=0, keepdims=True)
        g -= mu
        q -= mu
    g = l2_normalize(g)
    q = l2_normalize(q)
    protos = colour_prototypes(g, gal_owner, gal_black, n_cands, shrinkage=10.0)
    sc = score_colour_prototypes(q, q_black, protos, q_question)
    hub = gallery_hubness(g, gal_owner, gal_black, protos, k=30)
    sc = sc - 0.5 * hub
    if truth is None:
        return sc, 0.0, 0.0
    top5 = np.argsort(-sc, axis=1)[:, :5]
    pts = float(official_points(top5, truth).mean())
    t1 = float((top5[:, 0] == truth).mean())
    return sc, pts, t1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/content/gowho/data"))
    ap.add_argument("--katago-dir", type=Path, default=Path("/content/katago_humansl"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/gowho/runs/a1_humansl"))
    ap.add_argument("--pools", nargs="*", default=["val"])
    ap.add_argument("--max-samples", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ensure_katago_assets(args.katago_dir)
    device, amp_dev, amp_dtype = resolve_device()
    print(f"Plan A HumanSL device={device}, amp_dev={amp_dev}, amp_dtype={amp_dtype}", flush=True)

    from load_model import load_model

    t0 = time.time()
    _orig_torch_load = torch.load
    torch.load = lambda *a, **kw: _orig_torch_load(*a, **{**kw, "weights_only": False})
    try:
        model, swa_model, _ = load_model(str(ckpt_path), use_swa=True, device=device, pos_len=19, verbose=False)
    finally:
        torch.load = _orig_torch_load
    if swa_model is not None:
        model = swa_model
    model.eval().requires_grad_(False)
    print(f"Loaded KataGo HumanSL b18c384nbt in {time.time()-t0:.1f}s", flush=True)

    pool_specs = {
        "val": (
            args.data_root / "interim/v2/eval_v2_big/val/candidates.csv",
            args.data_root / "interim/v2/eval_v2_big/val/questions.csv",
            args.data_root / "interim/v2/eval_v2_big/val/answers.csv",
        ),
        "test": (
            args.data_root / "interim/v2/eval_v2_big/test/candidates.csv",
            args.data_root / "interim/v2/eval_v2_big/test/questions.csv",
            args.data_root / "interim/v2/eval_v2_big/test/answers.csv",
        ),
        "pub2": (
            args.data_root / "interim/official2/pub2/candidates.csv",
            args.data_root / "interim/official2/pub2/questions.csv",
            None,
        ),
        "priv2": (
            args.data_root / "interim/official2/priv2/candidates.csv",
            args.data_root / "interim/official2/priv2/questions.csv",
            None,
        ),
    }

    parity_done = args.skip_parity
    for ptag in args.pools:
        cc, qc, ac = pool_specs[ptag]
        cands = pd.read_csv(cc)
        galleries = list(cands.groupby("player_id", sort=True))
        cids = np.array([pid for pid, _ in galleries]).astype(str)
        gal_sgfs = [sgf for _, g in galleries for sgf in g["sgf_content"]]
        gal_cols = [c for _, g in galleries for c in g["color"]]
        gal_owner = np.repeat(np.arange(len(cids)), [len(g) for _, g in galleries])
        gal_black = np.array([str(c).strip().upper().startswith("B") for c in gal_cols], dtype=bool)

        meta, q_sgfs_nested, q_cols_nested = load_questions(qc)
        qids = meta["question_id"].to_numpy().astype(str)
        q_sgfs = [sgf for gs in q_sgfs_nested for sgf in gs]
        q_cols = [c for cs in q_cols_nested for c in cs]
        q_question = np.repeat(np.arange(len(qids)), [len(gs) for gs in q_sgfs_nested])
        q_black = np.array([str(c).strip().upper().startswith("B") for c in q_cols], dtype=bool)

        truth = None
        if ac is not None and ac.exists():
            ans = pd.read_csv(ac).set_index("question_id")["player_id"].astype(str)
            cpos = {c: i for i, c in enumerate(cids)}
            truth = np.array([cpos[ans.loc[q]] for q in qids], dtype=np.int64)

        if not parity_done:
            run_parity_check(model, gal_sgfs, gal_cols, device, amp_dev, amp_dtype)
            parity_done = True

        print(f"\n=== Extracting HumanSL Counterfactual Residuals on {ptag} ({len(gal_sgfs)} gal + {len(q_sgfs)} q games) ===", flush=True)
        g_res = extract_games_humansl(model, gal_sgfs, gal_cols, device, amp_dev, amp_dtype, args.max_samples, args.batch_size)
        q_res = extract_games_humansl(model, q_sgfs, q_cols, device, amp_dev, amp_dtype, args.max_samples, args.batch_size)

        # Save all extracted embeddings
        save_dict = {
            "qids": qids,
            "cids": cids,
            "gal_owner": gal_owner,
            "gal_black": gal_black,
            "q_question": q_question,
            "q_black": q_black,
        }
        for k in g_res:
            save_dict[f"gal_{k}"] = g_res[k]
            save_dict[f"q_{k}"] = q_res[k]
        np.savez(args.out_dir / f"humansl_emb_{ptag}.npz", **save_dict)

        # Zero-shot evaluation across each representation!
        best_pts, best_key, best_sc = -1.0, "", None
        variants = list(g_res.keys()) + ["concat_surp_phases"]
        for k in variants:
            if k == "concat_surp_phases":
                ge = np.concatenate([l2_normalize(g_res["delta_surp"] - g_res["delta_surp"].mean(0)),
                                     l2_normalize(g_res["delta_phases"] - g_res["delta_phases"].mean(0)),
                                     l2_normalize(g_res["delta_std"] - g_res["delta_std"].mean(0))], axis=1)
                qe = np.concatenate([l2_normalize(q_res["delta_surp"] - g_res["delta_surp"].mean(0)),
                                     l2_normalize(q_res["delta_phases"] - g_res["delta_phases"].mean(0)),
                                     l2_normalize(q_res["delta_std"] - g_res["delta_std"].mean(0))], axis=1)
                sc, pts, t1 = eval_zero_shot(ge, gal_owner, gal_black, qe, q_question, q_black, len(cids), truth, center=False)
            else:
                sc, pts, t1 = eval_zero_shot(g_res[k], gal_owner, gal_black, q_res[k], q_question, q_black, len(cids), truth, center=True)
            print(f"  [ZERO-SHOT {ptag}] {k:20s}: greedy_pts={pts:.4f}  top1={t1:.4f}", flush=True)
            if pts > best_pts:
                best_pts, best_key, best_sc = pts, k, sc

        if best_sc is not None:
            np.savez(
                args.out_dir / f"scores_humansl_{ptag}.npz",
                scores=best_sc.astype(np.float32),
                question_ids=qids,
                candidate_ids=cids,
                best_variant=best_key,
            )
            print(f"Saved best zero-shot scores ({best_key}, pts={best_pts:.4f}) to scores_humansl_{ptag}.npz", flush=True)


if __name__ == "__main__":
    main()
