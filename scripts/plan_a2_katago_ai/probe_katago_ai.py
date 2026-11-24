"""Plan A2: Superhuman KataGo (kata1-b18c384nbt) 2D Whole-Board Counterfactual Choice Residual.

Complementary to Plan A1 (KataGo HumanSL b18c384nbt-humanv0):
  - Plan A1 measures systematic deviation from generic HUMAN play:
        Delta_t^human = F_human(s_t)[:, m_t] - sum_a pi_human(a|s_t) F_human(s_t)[:, a]
  - Plan A2 measures systematic deviation from SUPERHUMAN optimal play (kata1-b18c384nbt,
    4.3B self-play rows, >5000 Elo), capturing tactical reading, overplays/slackness,
    territory vs thickness bias, and ownership-conditioned move preferences:
        Delta_t^AI    = F_AI(s_t)[:, m_t] - sum_a pi_AI(a|s_t) F_AI(s_t)[:, a]

Uses the exact same fast Numba 22-plane + 19-global extractor verified against KataGo's
official Python GameState, and supports both eval-pool extraction (val/test/pub2/priv2)
and training-split GameStore extraction for Global SNR-WCCN/LDA.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

for _cand in [Path.cwd() / "src", Path(__file__).resolve().parents[2] / "src"]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from gowho.board import _NCNT, _NEI
from gowho.data import GameStore
from gowho.ensemble import RANK_POINTS
from gowho.localeval import load_questions
from gowho.matching import colour_prototypes, gallery_hubness, l2_normalize, score_colour_prototypes
from gowho.sgf import parse_handicap, parse_moves
from gowho.splits import load_splits

# Reuse the exact verified Numba 22-plane extractor from Plan A1
for _a1 in [
    Path(__file__).resolve().parents[1] / "plan_a_humansl",
    Path.cwd() / "scripts/plan_a_humansl",
    Path.cwd() / "runs/a1_humansl",
]:
    if (_a1 / "probe_humansl.py").exists() and str(_a1) not in sys.path:
        sys.path.insert(0, str(_a1))

from probe_humansl import _fill_katago_game_fast, choose_own_plies, resolve_device

KATAGO_TAG = "v1.15.0"
KATAGO_RAW = f"https://raw.githubusercontent.com/lightvector/KataGo/{KATAGO_TAG}/python"
KATAGO_AI_ZIP_URL = (
    "https://media.katagotraining.org/uploaded/networks/zips/kata1/"
    "kata1-b18c384nbt-s9996604416-d4316597426.zip"
)
KATAGO_PY_FILES = [
    "board.py",
    "modelconfigs.py",
    "model_pytorch.py",
    "load_model.py",
    "features.py",
    "sgfmetadata.py",
    "gamestate.py",
]


def ensure_katago_ai_assets(katago_dir: Path) -> Path:
    katago_dir.mkdir(parents=True, exist_ok=True)
    for fn in KATAGO_PY_FILES:
        dst = katago_dir / fn
        if not dst.exists():
            url = f"{KATAGO_RAW}/{fn}"
            print(f"Downloading {url} -> {dst}", flush=True)
            urllib.request.urlretrieve(url, dst)

    existing = list(katago_dir.rglob("*.ckpt"))
    if existing:
        ckpt = existing[0]
    else:
        zp = katago_dir / "kata1-b18c384nbt.zip"
        if not zp.exists():
            print(f"Downloading {KATAGO_AI_ZIP_URL} -> {zp}...", flush=True)
            t0 = time.time()
            req = urllib.request.Request(KATAGO_AI_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as r, open(zp, "wb") as f:
                while True:
                    ch = r.read(1 << 20)
                    if not ch:
                        break
                    f.write(ch)
            print(f"Downloaded zip in {time.time()-t0:.1f}s", flush=True)
        with zipfile.ZipFile(zp) as zf:
            ck_names = [n for n in zf.namelist() if n.endswith(".ckpt")]
            assert ck_names, f"No .ckpt found inside {zp}: {zf.namelist()}"
            zf.extract(ck_names[0], katago_dir)
            ckpt = katago_dir / ck_names[0]
    if str(katago_dir) not in sys.path:
        sys.path.insert(0, str(katago_dir))
    return ckpt


def run_parity_check_ai(model, sgfs: list[str], colors: list[str], device, amp_dev, amp_dtype):
    from board import Board
    from features import Features
    from gamestate import GameState
    from model_pytorch import ExtraOutputs

    feats_obj = Features(model.config, model.pos_len)
    use_amp = amp_dev in ("cuda", "tpu")
    cos_trunks, cos_deltas, top1_agree = [], [], []
    for sgf, col in zip(sgfs[:5], colors[:5]):
        moves = np.ascontiguousarray(parse_moves(sgf), dtype=np.uint16)
        is_b = str(col).strip().upper().startswith("B")
        hd1 = parse_handicap(sgf) == 1
        plies = choose_own_plies(len(moves), is_b, max_samples=6, max_ply=180)
        if len(plies) == 0:
            continue
        K = len(plies)
        bf = np.zeros((K, 22, 361), dtype=np.float32)
        gf = np.zeros((K, 19), dtype=np.float32)
        ch = np.zeros(K, dtype=np.int32)
        pl = np.zeros(K, dtype=np.int32)
        _fill_katago_game_fast(moves, is_b, hd1, plies, bf, gf, ch, pl, _NEI, _NCNT)
        bf = bf.reshape(K, 22, 19, 19)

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

        with torch.no_grad(), torch.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
            eo1 = ExtraOutputs(["trunkfinal"])
            out1 = model.postprocess_output(model(torch.tensor(bf, device=device), torch.tensor(gf, device=device), extra_outputs=eo1))
            t1 = eo1.returned["trunkfinal"].float().reshape(K, -1, 361)
            p1 = F.softmax(out1[0][0][:, 0, :361].float(), dim=-1)

            eo2 = ExtraOutputs(["trunkfinal"])
            out2 = model.postprocess_output(model(torch.tensor(bo, device=device), torch.tensor(go, device=device), extra_outputs=eo2))
            t2 = eo2.returned["trunkfinal"].float().reshape(K, -1, 361)
            p2 = F.softmax(out2[0][0][:, 0, :361].float(), dim=-1)

        idx_b = torch.arange(K, device=device)
        idx_m = torch.tensor(ch, dtype=torch.long, device=device)
        d1 = t1[idx_b, :, idx_m] - torch.einsum("bcp,bp->bc", t1, p1)
        d2 = t2[idx_b, :, idx_m] - torch.einsum("bcp,bp->bc", t2, p2)
        cos_trunks.append(F.cosine_similarity(t1[idx_b, :, idx_m], t2[idx_b, :, idx_m], dim=-1).mean().item())
        cos_deltas.append(F.cosine_similarity(d1, d2, dim=-1).mean().item())
        top1_agree.append((p1.argmax(-1) == p2.argmax(-1)).float().mean().item())

    print(
        f"[PARITY CHECK kata1-b18c384nbt fast-Numba vs official GameState] "
        f"trunk_cos={np.mean(cos_trunks):.4f}  delta_cos={np.mean(cos_deltas):.4f}  "
        f"policy_top1_agree={np.mean(top1_agree):.4f}",
        flush=True,
    )


@torch.no_grad()
def _forward_and_aggregate(
    model,
    all_b: np.ndarray,
    all_g: np.ndarray,
    all_ch: np.ndarray,
    all_pl: np.ndarray,
    all_gid: np.ndarray,
    g0: int,
    g1: int,
    C: int,
    device: torch.device,
    amp_dev: str,
    amp_dtype: torch.dtype,
    batch_size: int,
    out_arrays: dict[str, np.ndarray],
    store_phases: bool = True,
):
    from model_pytorch import ExtraOutputs

    use_amp = amp_dev in ("cuda", "tpu")
    N_pos = len(all_ch)
    delta_arr = np.empty((N_pos, C), dtype=np.float32)
    dtop1_arr = np.empty((N_pos, C), dtype=np.float32) if store_phases else None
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
        tb = torch.as_tensor(all_b[s0:s1], device=device)
        tg = torch.as_tensor(all_g[s0:s1], device=device)
        tc = torch.as_tensor(all_ch[s0:s1], dtype=torch.long, device=device)
        eo = ExtraOutputs(["trunkfinal"])
        with torch.autocast(amp_dev, dtype=amp_dtype, enabled=use_amp):
            raw_out = model(tb, tg, extra_outputs=eo)
            post = model.postprocess_output(raw_out)[0]
            trunk = eo.returned["trunkfinal"].float().reshape(len(tb), C, 361)
            pol_logits = post[0][:, 0, :361].float()
            val_logits = post[1].float()
            own_map = torch.tanh(post[4][:, 0].float()).reshape(len(tb), 361)

            pi = F.softmax(pol_logits, dim=-1)
            log_pi = F.log_softmax(pol_logits, dim=-1)
            ent = -(pi * log_pi).sum(dim=-1)

            idx_b = torch.arange(len(tb), device=device)
            f_ch = trunk[idx_b, :, tc]
            f_exp = torch.einsum("bcp,bp->bc", trunk, pi)
            top1_pt = pi.argmax(dim=-1)

            delta = f_ch - f_exp
            p_ch = pi[idx_b, tc]
            t1_hit = (top1_pt == tc).float()
            t5_pts = pi.topk(5, dim=-1).indices
            t5_hit = (t5_pts == tc.unsqueeze(-1)).any(dim=-1).float()
            o_ch = own_map[idx_b, tc]
            o_exp = (own_map * pi).sum(dim=-1)
            v_w = F.softmax(val_logits, dim=-1)[:, 0]

            if store_phases:
                f_top1 = trunk[idx_b, :, top1_pt]
                dtop1_arr[s0:s1] = (f_ch - f_top1).cpu().numpy()

        delta_arr[s0:s1] = delta.cpu().numpy()
        chosen_arr[s0:s1] = f_ch.cpu().numpy()
        p_ch_arr[s0:s1] = p_ch.cpu().numpy()
        ent_arr[s0:s1] = ent.cpu().numpy()
        top1_hit[s0:s1] = t1_hit.cpu().numpy()
        top5_hit[s0:s1] = t5_hit.cpu().numpy()
        own_ch[s0:s1] = o_ch.cpu().numpy()
        own_exp[s0:s1] = o_exp.cpu().numpy()
        val_win[s0:s1] = v_w.cpu().numpy()

    for gi in range(g0, g1):
        m = all_gid == gi
        if not m.any():
            continue
        d = delta_arr[m]
        fc = chosen_arr[m]
        pc = p_ch_arr[m]
        ent = ent_arr[m]
        pls = all_pl[m]
        surp = np.clip(1.0 - pc, 0.01, 1.0)
        logp = np.log(np.clip(pc, 1e-6, 1.0))

        dm = d.mean(axis=0)
        out_arrays["delta_mean"][gi] = dm
        out_arrays["delta_surp"][gi] = (d * surp[:, None]).sum(axis=0) / surp.sum()
        w_ent = np.clip(ent, 0.05, 10.0)
        out_arrays["delta_ent"][gi] = (d * w_ent[:, None]).sum(axis=0) / w_ent.sum()
        out_arrays["delta_std"][gi] = d.std(axis=0)
        out_arrays["chosen_mean"][gi] = fc.mean(axis=0)
        if store_phases:
            out_arrays["delta_top1"][gi] = dtop1_arr[m].mean(axis=0)
            for pi_i, (lo, hi) in enumerate([(0, 60), (60, 150), (150, 999)]):
                pm = (pls >= lo) & (pls < hi)
                out_arrays["delta_phases"][gi, pi_i * C : (pi_i + 1) * C] = d[pm].mean(axis=0) if pm.any() else dm

        od = own_ch[m] - own_exp[m]
        out_arrays["scalars"][gi] = np.array(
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


def extract_sgfs_ai(model, sgfs, colors, device, amp_dev, amp_dtype, max_samples=60, batch_size=256):
    n_games = len(sgfs)
    C = 384
    out = {
        "delta_mean": np.zeros((n_games, C), dtype=np.float32),
        "delta_surp": np.zeros((n_games, C), dtype=np.float32),
        "delta_ent": np.zeros((n_games, C), dtype=np.float32),
        "delta_std": np.zeros((n_games, C), dtype=np.float32),
        "delta_top1": np.zeros((n_games, C), dtype=np.float32),
        "delta_phases": np.zeros((n_games, 3 * C), dtype=np.float32),
        "chosen_mean": np.zeros((n_games, C), dtype=np.float32),
        "scalars": np.zeros((n_games, 16), dtype=np.float32),
    }
    t0 = time.time()
    done_pos = 0
    chunk_games = 128
    for g0 in range(0, n_games, chunk_games):
        g1 = min(g0 + chunk_games, n_games)
        b_list, gl_list, ch_list, pl_list, gid_list = [], [], [], [], []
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
            ch_list.append(ch[:nk])
            pl_list.append(pl[:nk])
            gid_list.append(np.full(nk, gi, dtype=np.int32))
        if not b_list:
            continue
        all_b = np.concatenate(b_list, axis=0)
        all_g = np.concatenate(gl_list, axis=0)
        all_ch = np.concatenate(ch_list, axis=0)
        all_pl = np.concatenate(pl_list, axis=0)
        all_gid = np.concatenate(gid_list, axis=0)
        _forward_and_aggregate(
            model, all_b, all_g, all_ch, all_pl, all_gid, g0, g1, C,
            device, amp_dev, amp_dtype, batch_size, out, store_phases=True,
        )
        done_pos += len(all_ch)
        if g1 % 1024 == 0 or g1 == n_games:
            rate = done_pos / max(time.time() - t0, 1e-3)
            print(f"  extracted {g1}/{n_games} games ({done_pos} pos, {rate:.0f} pos/s, {time.time()-t0:.1f}s)", flush=True)
    return out


def extract_train_ai(model, store: GameStore, rows: np.ndarray, device, amp_dev, amp_dtype, max_samples=24, batch_size=256):
    n_games = len(rows)
    C = 384
    all_moves = np.asarray(store._moves)
    offsets = store.offsets
    is_black_arr = (store.meta["color"] == "B").to_numpy()
    is_hd1_arr = (store.meta["hd"] == 1).to_numpy()

    out = {
        "delta_mean": np.zeros((n_games, C), dtype=np.float16),
        "delta_surp": np.zeros((n_games, C), dtype=np.float16),
        "delta_ent": np.zeros((n_games, C), dtype=np.float16),
        "delta_std": np.zeros((n_games, C), dtype=np.float16),
        "chosen_mean": np.zeros((n_games, C), dtype=np.float16),
        "scalars": np.zeros((n_games, 16), dtype=np.float32),
    }
    t0 = time.time()
    done_pos = 0
    chunk_games = 256
    for g0 in range(0, n_games, chunk_games):
        g1 = min(g0 + chunk_games, n_games)
        b_list, gl_list, ch_list, pl_list, gid_list = [], [], [], [], []
        for gi in range(g0, g1):
            r = int(rows[gi])
            moves = np.ascontiguousarray(all_moves[offsets[r] : offsets[r + 1]], dtype=np.uint16)
            is_b = bool(is_black_arr[r])
            hd1 = bool(is_hd1_arr[r])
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
            ch_list.append(ch[:nk])
            pl_list.append(pl[:nk])
            gid_list.append(np.full(nk, gi, dtype=np.int32))
        if not b_list:
            continue
        all_b = np.concatenate(b_list, axis=0)
        all_g = np.concatenate(gl_list, axis=0)
        all_ch = np.concatenate(ch_list, axis=0)
        all_pl = np.concatenate(pl_list, axis=0)
        all_gid = np.concatenate(gid_list, axis=0)
        _forward_and_aggregate(
            model, all_b, all_g, all_ch, all_pl, all_gid, g0, g1, C,
            device, amp_dev, amp_dtype, batch_size, out, store_phases=False,
        )
        done_pos += len(all_ch)
        if g1 % 4096 == 0 or g1 == n_games:
            rate = done_pos / max(time.time() - t0, 1e-3)
            print(f"  train extracted {g1}/{n_games} games ({done_pos} pos, {rate:.0f} pos/s, {(time.time()-t0)/60:.1f}m)", flush=True)
    return out


def gallery_snr_wccn(gal, q, owner, gal_black, qq, q_black, n_cands, reg=0.2):
    g = gal.astype(np.float64).copy()
    qe = q.astype(np.float64).copy()
    mu = g.mean(axis=0, keepdims=True)
    g -= mu
    qe -= mu
    cnt = np.bincount(owner, minlength=n_cands).astype(np.float64)[:, None]
    means = np.zeros((n_cands, g.shape[1]), dtype=np.float64)
    np.add.at(means, owner, g)
    means /= np.maximum(cnt, 1.0)
    diff = g - means[owner]
    S_W = (diff.T @ diff) / max(len(g), 1)
    S_W += reg * (np.trace(S_W) / S_W.shape[0]) * np.eye(S_W.shape[0])
    ew, vw = np.linalg.eigh(S_W)
    W = (vw * (1.0 / np.sqrt(np.maximum(ew, 1e-12)))[None, :]) @ vw.T
    m_w = means @ W
    S_B = (m_w.T @ m_w) / n_cands
    eb, vb = np.linalg.eigh(S_B)
    snr = np.maximum(eb - 0.08, 0.0)
    P = vb * np.sqrt(snr / (snr + 0.1 + 1e-12))[None, :]
    gt = l2_normalize(((g @ W) @ P).astype(np.float32))
    qt = l2_normalize(((qe @ W) @ P).astype(np.float32))
    protos = colour_prototypes(gt, owner, gal_black, n_cands, shrinkage=10.0)
    sc = score_colour_prototypes(qt, q_black, protos, qq)
    hub = gallery_hubness(gt, owner, gal_black, protos, k=30)
    return sc - 0.5 * hub


def zmat(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / max(float(x.std()), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--katago-dir", type=Path, default=Path("runs/a2_katago_ai/katago"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/a2_katago_ai"))
    ap.add_argument("--pools", nargs="*", default=["val"])
    ap.add_argument("--max-samples", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--extract-train", action="store_true")
    ap.add_argument("--train-games-per-player", type=int, default=12)
    ap.add_argument("--train-max-samples", type=int, default=24)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ensure_katago_ai_assets(args.katago_dir)
    device, amp_dev, amp_dtype = resolve_device()
    print(f"Plan A2 KataGo-AI device={device}, amp_dev={amp_dev}, amp_dtype={amp_dtype}", flush=True)

    from load_model import load_model

    t0 = time.time()
    _orig_torch_load = torch.load
    torch.load = lambda *a, **kw: _orig_torch_load(*a, **{**kw, "weights_only": False})
    try:
        model, swa_model, _ = load_model(str(ckpt_path), use_swa=True, device=device, pos_len=19, verbose=False)
    finally:
        torch.load = _orig_torch_load
    if swa_model is not None:
        model = swa_model.module if hasattr(swa_model, "module") else swa_model
    model.eval().requires_grad_(False)
    print(f"Loaded KataGo Superhuman kata1-b18c384nbt in {time.time()-t0:.1f}s", flush=True)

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
            run_parity_check_ai(model, gal_sgfs, gal_cols, device, amp_dev, amp_dtype)
            parity_done = True

        print(f"\n=== Extracting Superhuman KataGo-AI on {ptag} ({len(gal_sgfs)} gal + {len(q_sgfs)} q games, s={args.max_samples}) ===", flush=True)
        g_res = extract_sgfs_ai(model, gal_sgfs, gal_cols, device, amp_dev, amp_dtype, args.max_samples, args.batch_size)
        q_res = extract_sgfs_ai(model, q_sgfs, q_cols, device, amp_dev, amp_dtype, args.max_samples, args.batch_size)

        save_dict = {
            "qids": qids, "cids": cids,
            "gal_owner": gal_owner, "gal_black": gal_black,
            "q_question": q_question, "q_black": q_black,
        }
        for k in g_res:
            save_dict[f"gal_{k}"] = g_res[k]
            save_dict[f"q_{k}"] = q_res[k]
        out_emb = args.out_dir / f"katago_ai_emb_{ptag}.npz"
        np.savez(out_emb, **save_dict)
        print(f"Saved {out_emb}", flush=True)

        # Zero-shot Gallery 4-view SNR-WCCN
        nc = len(cids)
        sc_4v = (
            zmat(gallery_snr_wccn(g_res["delta_surp"], q_res["delta_surp"], gal_owner, gal_black, q_question, q_black, nc, reg=0.2))
            + zmat(gallery_snr_wccn(g_res["delta_phases"], q_res["delta_phases"], gal_owner, gal_black, q_question, q_black, nc, reg=0.2))
            + zmat(gallery_snr_wccn(g_res["delta_std"], q_res["delta_std"], gal_owner, gal_black, q_question, q_black, nc, reg=0.2))
            + zmat(gallery_snr_wccn(g_res["chosen_mean"], q_res["chosen_mean"], gal_owner, gal_black, q_question, q_black, nc, reg=0.2))
        ) / 4.0
        np.savez(args.out_dir / f"scores_katago_ai_gal4_{ptag}.npz", scores=sc_4v.astype(np.float32), question_ids=qids, candidate_ids=cids)
        if truth is not None:
            top5 = np.argsort(-sc_4v, axis=1)[:, :5]
            pts = float(((top5 == truth[:, None]) * RANK_POINTS).sum(1).mean())
            t1 = float((top5[:, 0] == truth).mean())
            print(f"  [ZERO-SHOT {ptag}] Gallery-4V SNR-WCCN: pts={pts:.4f}  top1={t1:.4f}", flush=True)

    if args.extract_train:
        store = GameStore.open(args.data_root / "processed/train")
        splits = load_splits(args.data_root / "interim/splits_v2.csv")
        tr_pids = np.sort(splits.loc[splits["split"] == "train", "player_idx"].to_numpy())
        pid_to_cls = {int(p): i for i, p in enumerate(tr_pids)}
        meta_df = store.meta
        rng = np.random.default_rng(158)
        valid = (meta_df["hd"].to_numpy() <= 1) & np.isin(meta_df["player_idx"].to_numpy(), tr_pids)
        valid_rows = np.flatnonzero(valid)
        p_arr = meta_df["player_idx"].to_numpy()[valid_rows]
        order = np.argsort(p_arr, kind="mergesort")
        s_rows = valid_rows[order]
        s_pids = p_arr[order]
        uniq, starts, counts = np.unique(s_pids, return_index=True, return_counts=True)
        sel_rows, sel_y = [], []
        for u, st, cnt in zip(uniq, starts, counts):
            r_u = s_rows[st : st + cnt]
            if len(r_u) > args.train_games_per_player:
                r_u = rng.choice(r_u, args.train_games_per_player, replace=False)
            sel_rows.append(r_u)
            sel_y.append(np.full(len(r_u), pid_to_cls[int(u)], dtype=np.int32))
        rows = np.concatenate(sel_rows)
        y = np.concatenate(sel_y)
        print(f"\n=== Extracting Superhuman KataGo-AI TRAIN ({len(rows)} games, {len(tr_pids)} players, s={args.train_max_samples}) ===", flush=True)
        tr_res = extract_train_ai(model, store, rows, device, amp_dev, amp_dtype, args.train_max_samples, args.batch_size)
        tr_out = args.out_dir / f"train_katago_ai_tr_g{args.train_games_per_player}_s{args.train_max_samples}.npz"
        np.savez(tr_out, y=y, n_classes=len(tr_pids), **tr_res)
        print(f"Saved {tr_out}", flush=True)


if __name__ == "__main__":
    main()
