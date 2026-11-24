"""Foreground Colab GPU kernel runner for Plan F2 (Issue #198: Cross-Modal Dual-Stream Reranker).

Keeps Jupyter kernel BUSY 100% of the time with 20s heartbeat; child `train_cm_rerank.py` owns CUDA cleanly.
"""
import os
import subprocess
import sys
import threading
import time

OUT_DIR = "/content/gowho/runs/f2_cm_rerank/out_v1"
os.makedirs(OUT_DIR, exist_ok=True)
log_path = "/content/gowho/runs/f2_cm_rerank/plan_f2.log"
_last_out = [time.time()]
_stop_hb = threading.Event()


def _heartbeat():
    while not _stop_hb.wait(20.0):
        if time.time() - _last_out[0] >= 19.0:
            sys.stdout.write(f"[plan-f2 heartbeat {time.strftime('%H:%M:%S')}]\n")
            sys.stdout.flush()
            _last_out[0] = time.time()


threading.Thread(target=_heartbeat, daemon=True).start()

with open(log_path, "w", buffering=1) as log_f:
    hdr = f"\n==================== PLAN F2 START ({time.strftime('%Y-%m-%d %H:%M:%S')}) ====================\n"
    log_f.write(hdr)
    sys.stdout.write(hdr)
    sys.stdout.flush()
    proc = subprocess.Popen(
        [
            "python3", "-u", "/content/gowho/runs/f2_cm_rerank/train_cm_rerank.py",
            "--data-root", "/content/gowho/data",
            "--runs-root", "/content/gowho/runs",
            "--mfa-ckpt", "/content/gowho/runs/c1_mfaconformer/out_v1/arcface/arcface_final.pkl",
            "--cache-dir", "/content/mfa_cache",
            "--out-dir", OUT_DIR,
            "--base-scores-dir", "/content/gowho/runs/b135_bundle",
            "--tier2-scores-dir", "/content/gowho/runs/final_grand/cand_pool_tier2",
            "--steps", "20000",
            "--max-minutes", "58.0",
            "--lr", "3e-4",
            "--q-limit", "256",
            "--g-limit", "768",
            "--eval-g-limit", "1024",
            "--players-per-episode", "12",
            "--seed", "198",
            "--use-ogs",
            "--top-k", "30",
            "--score-pools", "val", "test", "pub2", "priv2",
        ],
        cwd="/content/gowho",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        log_f.write(line)
        log_f.flush()
        sys.stdout.write(line)
        sys.stdout.flush()
        _last_out[0] = time.time()
    rc = proc.wait()
    _stop_hb.set()
    if rc != 0:
        sys.stderr.write(f"\n[ERROR] Plan F2 exited with rc={rc}\n")
        sys.exit(rc)
    done = f"\n==================== PLAN F2 COMPLETE ({time.strftime('%Y-%m-%d %H:%M:%S')}) ====================\n"
    log_f.write(done)
    sys.stdout.write(done)
    sys.stdout.flush()
