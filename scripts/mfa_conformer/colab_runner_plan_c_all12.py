"""Foreground Colab kernel runner for Plan C ALL-8007-Player 12-Epoch Monster Edition."""
import os
import subprocess
import sys
import threading
import time

os.makedirs("/content/gowho/runs/c1_mfaconformer/out_all12", exist_ok=True)
log_path = "/content/gowho/runs/c1_mfaconformer/plan_c_all12.log"
_last = [time.time()]
_stop = threading.Event()


def _hb():
    while not _stop.wait(25.0):
        if time.time() - _last[0] >= 24.0:
            sys.stdout.write(f"[c-all12-hb {time.strftime('%H:%M:%S')}]\n")
            sys.stdout.flush()
            _last[0] = time.time()


threading.Thread(target=_hb, daemon=True).start()


def run_step(title, cmd, log_f):
    hdr = f"\n=== {title} ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
    log_f.write(hdr); sys.stdout.write(hdr); sys.stdout.flush()
    _last[0] = time.time()
    p = subprocess.Popen(cmd, cwd="/content/gowho", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        log_f.write(line); log_f.flush()
        sys.stdout.write(line); sys.stdout.flush()
        _last[0] = time.time()
    rc = p.wait()
    if rc != 0:
        sys.exit(rc)


with open(log_path, "w", buffering=1) as log_f:
    out_dir = "/content/gowho/runs/c1_mfaconformer/out_all12"
    run_step(
        "Stage 2 ALL-8007-PLAYERS 12-epoch ArcFace (from pretrain_final.pkl)",
        [
            "python3", "-u", "runs/c1_mfaconformer/jax_mfa.py",
            "--stage", "arcface", "--all-players",
            "--data-root", "/content/gowho/data",
            "--out-dir", out_dir,
            "--cache-dir", "/content/mfa_cache",
            "--init-ckpt", "/content/gowho/runs/c1_mfaconformer/out_v1/pretrain/pretrain_final.pkl",
            "--dim", "320", "--layers", "8", "--heads", "8", "--ffn", "1280", "--mfa-dim", "512", "--emb-dim", "320",
            "--epochs", "12", "--batch-size", "128", "--lr", "2.5e-4", "--warmup", "1000",
            "--extra-per-epoch", "874297", "--seed", "142",
        ],
        log_f,
    )
    run_step(
        "Stage 3 Per-Pool Gallery Enrollment (S=300 on pub2, priv2)",
        [
            "python3", "-u", "runs/c1_mfaconformer/jax_mfa.py",
            "--stage", "enroll", "--all-players",
            "--data-root", "/content/gowho/data",
            "--out-dir", out_dir,
            "--cache-dir", "/content/mfa_cache",
            "--init-ckpt", f"{out_dir}/arcface_final.pkl",
            "--dim", "320", "--layers", "8", "--heads", "8", "--ffn", "1280", "--mfa-dim", "512", "--emb-dim", "320",
            "--batch-size", "128", "--enroll-steps", "300", "--enroll-pools", "pub2", "priv2", "--seed", "142",
        ],
        log_f,
    )
    _stop.set()
    done = f"\n=== PLAN C ALL-12 COMPLETE ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
    log_f.write(done); sys.stdout.write(done); sys.stdout.flush()
