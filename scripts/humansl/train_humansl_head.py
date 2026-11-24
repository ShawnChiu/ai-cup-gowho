"""Plan A Phase 2: Supervised 2D-CNN KataGo HumanSL Counterfactual Residual Encoder.

Pipeline (leak-free on train split -> val/test confirmation, plus optional --all-players):
1. Extract KataGo HumanSL (b18c384nbt-humanv0) per-game Counterfactual Choice Residual
   embeddings (delta_surp, delta_mean, delta_ent, delta_std, chosen_mean, scalars) for
   N_PER_PLAYER games per training player (default 10 games x 6,807 train players = 68,070 games,
   ~24 own moves/game -> ~1.6M positions -> ~55 min on L4 GPU!).
2. Train a supervised Residual MLP + ArcFace head (6,807 classes) with Mixup/Dropout/Cosine LR
   on the concatenated multi-view residuals (1936-d -> 320-d L2 embedding) — takes ~60s on GPU!
3. Compute Global Train-Split Regularized WCCN/LDA (68,070 games, ZERO pool overfitting!)
   for comparison & fusion with the ArcFace MLP.
4. Optional 300-step per-pool gallery fine-tuning (enroll) on val / test / pub2 / priv2.
5. Save scores_humansl_sup_{pool}.npz and eval_humansl_sup_{pool}.npz!
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

for _cand in [Path("/content/gowho/src"), Path.cwd() / "src", Path("/content/gowho/runs/a1_humansl"), Path.cwd() / "runs/a1_humansl"]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from gowho.board import _NCNT, _NEI
from gowho.data import GameStore
from gowho.ensemble import RANK_POINTS
from gowho.matching import colour_prototypes, gallery_hubness, l2_normalize, score_colour_prototypes
from gowho.splits import load_splits

from probe_humansl import (
    _fill_katago_game_fast,
    choose_own_plies,
    ensure_katago_assets,
    make_human_meta_row,
    resolve_device,
)


@torch.no_grad()
def extract_store_humansl(
    model,
    store: GameStore,
    rows: np.ndarray,
    device: torch.device,
    amp_dev: str,
    amp_dtype: torch.dtype,
    max_samples: int = 24,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """Extract compact multi-view Counterfactual Choice Residuals directly from GameStore."""
    from model_pytorch import ExtraOutputs
    from sgfmetadata import SGFMetadata

    n_games = len(rows)
    meta_b = make_human_meta_row(SGFMetadata, True)
    meta_w = make_human_meta_row(SGFMetadata, False)
    use_amp = amp_dev in ("cuda", "tpu")

    all_moves = np.asarray(store._moves)
    offsets = store.offsets
    is_black_arr = (store.meta["color"] == "B").to_numpy()
    is_hd1_arr = (store.meta["hd"] == 1).to_numpy()

    C = 384
    emb_delta_mean = np.zeros((n_games, C), dtype=np.float16)
    emb_delta_surp = np.zeros((n_games, C), dtype=np.float16)
    emb_delta_ent = np.zeros((n_games, C), dtype=np.float16)
    emb_delta_std = np.zeros((n_games, C), dtype=np.float16)
    emb_chosen_mean = np.zeros((n_games, C), dtype=np.float16)
    emb_scalars = np.zeros((n_games, 16), dtype=np.float32)

    t0 = time.time()
    chunk_games = 256
    done_pos = 0
    for g0 in range(0, n_games, chunk_games):
        g1 = min(g0 + chunk_games, n_games)
        b_list, gl_list, m_list, ch_list, pl_list, gid_list = [], [], [], [], [], []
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

        delta_arr = np.empty((N_pos, C), dtype=np.float32)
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
            tm = torch.as_tensor(all_m[s0:s1], device=device)
            tc = torch.as_tensor(all_ch[s0:s1], dtype=torch.long, device=device)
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

                delta = f_ch - f_exp
                p_ch = pi_h[idx_b, tc]
                t1_hit = (top1_pt == tc).float()
                t5_pts = pi_h.topk(5, dim=-1).indices
                t5_hit = (t5_pts == tc.unsqueeze(-1)).any(dim=-1).float()
                o_ch = own_map[idx_b, tc]
                o_exp = (own_map * pi_h).sum(dim=-1)
                v_w = F.softmax(val_logits, dim=-1)[:, 0]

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
            w_ent = np.clip(ent, 0.05, 10.0)
            od = own_ch[m] - own_exp[m]

            emb_delta_mean[gi] = d.mean(axis=0).astype(np.float16)
            emb_delta_surp[gi] = ((d * surp[:, None]).sum(axis=0) / surp.sum()).astype(np.float16)
            emb_delta_ent[gi] = ((d * w_ent[:, None]).sum(axis=0) / w_ent.sum()).astype(np.float16)
            emb_delta_std[gi] = d.std(axis=0).astype(np.float16)
            emb_chosen_mean[gi] = fc.mean(axis=0).astype(np.float16)
            emb_scalars[gi] = np.array(
                [
                    logp.mean(), logp.std(), surp.mean(), surp.std(),
                    ent.mean(), ent.std(), top1_hit[m].mean(), top5_hit[m].mean(),
                    own_ch[m].mean(), own_ch[m].std(), od.mean(), od.std(),
                    val_win[m].mean(), val_win[m].std(),
                    float((pls < 60).sum()) / len(pls), float(np.linalg.norm(d, axis=1).mean()),
                ],
                dtype=np.float32,
            )

        done_pos += N_pos
        if g1 % 4096 == 0 or g1 == n_games:
            rate = done_pos / max(time.time() - t0, 1e-3)
            print(f"  [train-extract] {g1}/{n_games} games ({done_pos} pos, {rate:.0f} pos/s, {(time.time()-t0)/60:.1f}m)", flush=True)

    return {
        "delta_mean": emb_delta_mean,
        "delta_surp": emb_delta_surp,
        "delta_ent": emb_delta_ent,
        "delta_std": emb_delta_std,
        "chosen_mean": emb_chosen_mean,
        "scalars": emb_scalars,
    }


class ResidualArcFaceMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 1024, emb_dim: int = 320, dropout: float = 0.25):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.proj = nn.Linear(hidden, emb_dim)
        self.bn_out = nn.BatchNorm1d(emb_dim)
        self.drop = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.empty(n_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.fc1(self.in_norm(x))))
        h = h + self.drop(F.gelu(self.bn2(self.fc2(self.drop(h)))))
        return self.bn_out(self.proj(h))

    def forward(self, x: torch.Tensor, targets: torch.Tensor | None = None, s: float = 30.0, m: float = 0.25):
        emb = self.embed(x)
        en = F.normalize(emb, dim=-1)
        wn = F.normalize(self.weight, dim=-1)
        cos = en @ wn.T
        if targets is None:
            return en, cos * s
        idx = torch.arange(len(targets), device=x.device)
        ct = cos[idx, targets].clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        phi = ct * float(np.cos(m)) - torch.sqrt((1.0 - ct * ct).clamp_min(1e-6)) * float(np.sin(m))
        cos_m = cos.clone()
        cos_m[idx, targets] = phi
        return en, cos_m * s


def stack_views(d: dict[str, np.ndarray], prefix: str = "") -> np.ndarray:
    parts = [
        d[f"{prefix}delta_surp"].astype(np.float32),
        d[f"{prefix}delta_mean"].astype(np.float32),
        d[f"{prefix}delta_ent"].astype(np.float32),
        d[f"{prefix}delta_std"].astype(np.float32),
        d[f"{prefix}chosen_mean"].astype(np.float32),
        d[f"{prefix}scalars"].astype(np.float32),
    ]
    return np.concatenate(parts, axis=1)


def greedy_pts(sc: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    top5 = np.argsort(-sc, axis=1)[:, :5]
    pts = float(((top5 == truth[:, None]) * RANK_POINTS).sum(1).mean())
    t1 = float((top5[:, 0] == truth).mean())
    return pts, t1


def proto_eval(gal_emb, q_emb, gal_owner, gal_black, q_question, q_black, n_cands):
    g = l2_normalize(gal_emb.astype(np.float32))
    q = l2_normalize(q_emb.astype(np.float32))
    protos = colour_prototypes(g, gal_owner, gal_black, n_cands, shrinkage=10.0)
    sc = score_colour_prototypes(q, q_black, protos, q_question)
    hub = gallery_hubness(g, gal_owner, gal_black, protos, k=30)
    return sc - 0.5 * hub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/content/gowho/data"))
    ap.add_argument("--katago-dir", type=Path, default=Path("/content/katago_humansl"))
    ap.add_argument("--emb-dir", type=Path, default=Path("/content/gowho/runs/a1_humansl"))
    ap.add_argument("--games-per-player", type=int, default=12)
    ap.add_argument("--max-samples", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--enroll-steps", type=int, default=300)
    ap.add_argument("--all-players", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pools", nargs="*", default=["val", "test", "pub2", "priv2"])
    args = ap.parse_args()

    args.emb_dir.mkdir(parents=True, exist_ok=True)
    device, amp_dev, amp_dtype = resolve_device()
    tag = "all" if args.all_players else "tr"
    cache_path = args.emb_dir / f"train_humansl_{tag}_g{args.games_per_player}_s{args.max_samples}.npz"

    if cache_path.exists():
        print(f"Loading cached train HumanSL features from {cache_path}", flush=True)
        tr_d = dict(np.load(cache_path))
    else:
        ckpt_path = ensure_katago_assets(args.katago_dir)
        from load_model import load_model

        _orig_load = torch.load
        torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
        try:
            model, swa_model, _ = load_model(str(ckpt_path), use_swa=True, device=device, pos_len=19, verbose=False)
        finally:
            torch.load = _orig_load
        if swa_model is not None:
            model = swa_model
        model.eval().requires_grad_(False)

        store = GameStore.open(args.data_root / "processed/train")
        splits = load_splits(args.data_root / "interim/splits_v2.csv")
        keep = ("train", "val", "test") if args.all_players else ("train",)
        train_players = np.sort(splits.loc[splits["split"].isin(keep), "player_idx"].to_numpy())
        p_idx = store.meta["player_idx"].to_numpy()
        hd_ok = store.meta["hd"].to_numpy() <= 1
        rng = np.random.default_rng(args.seed)

        classes = np.full(store.n_players, -1, dtype=np.int64)
        classes[train_players] = np.arange(len(train_players))

        chosen_rows, chosen_y = [], []
        by_p = store.meta.loc[hd_ok].groupby("player_idx", sort=True).indices
        kept_global = np.flatnonzero(hd_ok)
        for p in train_players:
            loc = by_p.get(int(p))
            if loc is None or len(loc) == 0:
                continue
            grows = kept_global[loc]
            if len(grows) > args.games_per_player:
                grows = np.sort(rng.choice(grows, args.games_per_player, replace=False))
            chosen_rows.append(grows)
            chosen_y.append(np.full(len(grows), classes[int(p)], dtype=np.int32))
        rows = np.concatenate(chosen_rows)
        y = np.concatenate(chosen_y)
        print(f"Extracting KataGo HumanSL on {len(rows)} train games ({len(train_players)} players)...", flush=True)
        feats = extract_store_humansl(model, store, rows, device, amp_dev, amp_dtype, args.max_samples, args.batch_size)
        tr_d = {**feats, "y": y, "rows": rows, "n_classes": np.int64(len(train_players))}
        np.savez(cache_path, **tr_d)
        print(f"Saved {cache_path}", flush=True)
        del model
        torch.cuda.empty_cache()

    X_tr = stack_views(tr_d)
    y_tr = tr_d["y"].astype(np.int64)
    n_classes = int(tr_d["n_classes"])
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    X_tr_n = (X_tr - mu) / sd

    # 1. Global Supervised 6807-player SNR-WCCN (closed form!)
    print(f"\nFitting Global Supervised SNR-WCCN on {len(X_tr)} games ({n_classes} classes)...", flush=True)
    cnt = np.bincount(y_tr, minlength=n_classes).astype(np.float64)[:, None]
    means = np.zeros((n_classes, X_tr_n.shape[1]), dtype=np.float64)
    np.add.at(means, y_tr, X_tr_n.astype(np.float64))
    means /= np.maximum(cnt, 1.0)
    diff = X_tr_n.astype(np.float64) - means[y_tr]
    S_W = (diff.T @ diff) / len(X_tr_n)
    S_W += 0.15 * (np.trace(S_W) / S_W.shape[0]) * np.eye(S_W.shape[0])
    ew, vw = np.linalg.eigh(S_W)
    W_wccn = (vw * (1.0 / np.sqrt(np.maximum(ew, 1e-12)))[None, :]) @ vw.T
    m_w = means @ W_wccn
    S_B = (m_w.T @ m_w) / n_classes
    eb, vb = np.linalg.eigh(S_B)
    snr = np.maximum(eb - 0.08, 0.0)
    P_lda = (W_wccn @ (vb * np.sqrt(snr / (snr + 0.1 + 1e-12))[None, :])).astype(np.float32)

    # 2. Supervised Residual ArcFace MLP
    print(f"Training ResidualArcFaceMLP ({X_tr.shape[1]} -> 320, {n_classes} classes, {args.epochs} epochs)...", flush=True)
    torch.manual_seed(args.seed)
    mlp = ResidualArcFaceMLP(X_tr.shape[1], n_classes, hidden=1024, emb_dim=320, dropout=0.30).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1.5e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=3e-5)

    X_t = torch.from_numpy(X_tr_n)
    y_t = torch.from_numpy(y_tr)
    bs = 512
    for ep in range(1, args.epochs + 1):
        mlp.train()
        perm = torch.randperm(len(X_t))
        tot_loss = 0.0
        n_b = 0
        for s0 in range(0, len(X_t), bs):
            idx = perm[s0 : s0 + bs]
            if len(idx) < 16:
                continue
            xb = X_t[idx].to(device)
            yb = y_t[idx].to(device)
            # Mild Gaussian feature noise augmentation to prevent overfitting to 12 games/player
            xb = xb + 0.15 * torch.randn_like(xb)
            _, logits = mlp(xb, yb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(mlp.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()
        if ep % 5 == 0 or ep == args.epochs:
            print(f"  ep {ep:2d}/{args.epochs} loss={tot_loss/max(n_b,1):.4f} lr={sched.get_last_lr()[0]:.2e}", flush=True)

    base_state = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}
    torch.save({"state": base_state, "mu": mu, "sd": sd, "P_lda": P_lda, "n_classes": n_classes}, args.emb_dir / f"humansl_sup_{tag}.pt")

    # Evaluate & optionally enroll on each pool!
    pool_ans = {
        "val": args.data_root / "interim/v2/eval_v2_big/val/answers.csv",
        "test": args.data_root / "interim/v2/eval_v2_big/test/answers.csv",
    }
    for ptag in args.pools:
        epath = args.emb_dir / f"humansl_emb_{ptag}.npz"
        if not epath.exists():
            print(f"Skipping {ptag}: {epath} not found", flush=True)
            continue
        pd_d = dict(np.load(epath))
        Xg = ((stack_views(pd_d, "gal_") - mu) / sd).astype(np.float32)
        Xq = ((stack_views(pd_d, "q_") - mu) / sd).astype(np.float32)
        qids, cids = pd_d["qids"].astype(str), pd_d["cids"].astype(str)
        gal_owner, gal_black = pd_d["gal_owner"], pd_d["gal_black"]
        q_question, q_black = pd_d["q_question"], pd_d["q_black"]

        truth = None
        if ptag in pool_ans and pool_ans[ptag].exists():
            ans = pd.read_csv(pool_ans[ptag]).set_index("question_id")["player_id"].astype(str)
            cpos = {c: i for i, c in enumerate(cids)}
            truth = np.array([cpos[ans.loc[q]] for q in qids], dtype=np.int64)

        # (a) Global Supervised LDA
        g_lda, q_lda = Xg @ P_lda, Xq @ P_lda
        sc_lda = proto_eval(g_lda, q_lda, gal_owner, gal_black, q_question, q_black, len(cids))

        # (b) Supervised ArcFace MLP (raw)
        mlp.load_state_dict({k: v.to(device) for k, v in base_state.items()})
        mlp.eval()
        with torch.no_grad():
            g_mlp = mlp.embed(torch.from_numpy(Xg).to(device)).cpu().numpy()
            q_mlp = mlp.embed(torch.from_numpy(Xq).to(device)).cpu().numpy()
        sc_mlp = proto_eval(g_mlp, q_mlp, gal_owner, gal_black, q_question, q_black, len(cids))

        # (c) 300-step gallery enrollment of ArcFace MLP
        n_cand = len(cids)
        enr = ResidualArcFaceMLP(X_tr.shape[1], n_classes + n_cand, hidden=1024, emb_dim=320, dropout=0.30).to(device)
        st_enr = {k: v.to(device) for k, v in base_state.items() if k != "weight"}
        g_norm = l2_normalize(g_mlp)
        c_means = np.zeros((n_cand, g_norm.shape[1]), dtype=np.float32)
        np.add.at(c_means, gal_owner, g_norm)
        c_means = l2_normalize(c_means)
        old_w = base_state["weight"].numpy()
        med_n = float(np.median(np.linalg.norm(old_w, axis=1)))
        st_enr["weight"] = torch.from_numpy(np.concatenate([old_w, c_means * med_n], axis=0)).to(device)
        enr.load_state_dict(st_enr)
        eopt = torch.optim.AdamW(enr.parameters(), lr=3e-4, weight_decay=0.02)
        by_owner = [np.flatnonzero(gal_owner == i) for i in range(n_cand)]
        erng = np.random.default_rng(args.seed + 7)
        Xg_t = torch.from_numpy(Xg)
        enr.train()
        for step in range(1, args.enroll_steps + 1):
            c_pick = erng.integers(0, n_cand, size=128)
            g_idx = np.array([erng.choice(by_owner[ci]) for ci in c_pick])
            t_idx = erng.integers(0, len(X_t), size=128)
            xb = torch.cat([Xg_t[g_idx], X_t[t_idx]], dim=0).to(device)
            xb = xb + 0.15 * torch.randn_like(xb)
            yb = torch.cat([torch.from_numpy(n_classes + c_pick), y_t[t_idx]], dim=0).to(device)
            _, logits = enr(xb, yb)
            loss = F.cross_entropy(logits, yb)
            eopt.zero_grad(set_to_none=True)
            loss.backward()
            eopt.step()
        enr.eval()
        with torch.no_grad():
            g_enr = enr.embed(Xg_t.to(device)).cpu().numpy()
            q_enr = enr.embed(torch.from_numpy(Xq).to(device)).cpu().numpy()
        sc_enr = proto_eval(g_enr, q_enr, gal_owner, gal_black, q_question, q_black, len(cids))

        if truth is not None:
            for lbl, sc in [("Global-LDA", sc_lda), ("ArcFace-MLP", sc_mlp), ("ArcFace-Enr", sc_enr)]:
                pts, t1 = greedy_pts(sc, truth)
                print(f"  [SUP {ptag}] {lbl:14s}: greedy_pts={pts:.4f}  top1={t1:.4f}", flush=True)

        np.savez(
            args.emb_dir / f"scores_humansl_sup_{tag}_{ptag}.npz",
            scores_lda=sc_lda.astype(np.float32),
            scores_mlp=sc_mlp.astype(np.float32),
            scores_enr=sc_enr.astype(np.float32),
            scores=(0.5 * (sc_enr / max(sc_enr.std(), 1e-6)) + 0.5 * (sc_lda / max(sc_lda.std(), 1e-6))).astype(np.float32),
            question_ids=qids,
            candidate_ids=cids,
            gal_enr=g_enr.astype(np.float32),
            q_enr=q_enr.astype(np.float32),
            gal_lda=g_lda.astype(np.float32),
            q_lda=q_lda.astype(np.float32),
        )
        print(f"Saved scores_humansl_sup_{tag}_{ptag}.npz", flush=True)


if __name__ == "__main__":
    main()
