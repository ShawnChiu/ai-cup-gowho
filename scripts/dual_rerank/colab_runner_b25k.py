"""Foreground Colab kernel runner for Plan B Resume (steps 9,842 -> 24,842 full cosine decay)."""
import os
import subprocess
import sys
import threading
import time

os.makedirs("/content/gowho/runs/b160_dualrerank_25k", exist_ok=True)
log_path = "/content/gowho/runs/b160_dualrerank_25k/train.log"
_last = [time.time()]
_stop = threading.Event()


def _hb():
    while not _stop.wait(20.0):
        if time.time() - _last[0] >= 19.0:
            sys.stdout.write(f"[b25k-hb {time.strftime('%H:%M:%S')}]\n")
            sys.stdout.flush()
            _last[0] = time.time()


threading.Thread(target=_hb, daemon=True).start()

cmd = [
    "python3", "-u", "/content/gowho/runs/b160_dualrerank/train_dual_rerank.py",
    "--data-root", "/content/gowho/data",
    "--runs-root", "/content/gowho/runs",
    "--cache-dir", "/content/mfa_cache",
    "--out-dir", "/content/gowho/runs/b160_dualrerank_25k",
    "--base-scores-dir", "/content/gowho/runs/b135_bundle",
    "--resume", "/content/gowho/runs/b160_dualrerank/final.pt",
    "--steps", "15000", "--max-minutes", "240", "--lr", "2e-4",
    "--q-limit", "256", "--g-limit", "768", "--eval-g-limit", "1024",
    "--players-per-episode", "12", "--seed", "260",
    "--use-ogs", "--top-k", "30", "--score-pools", "val", "test", "pub2", "priv2",
]

with open(log_path, "w", buffering=1) as log_f:
    proc = subprocess.Popen(cmd, cwd="/content/gowho", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        log_f.write(line)
        log_f.flush()
        sys.stdout.write(line)
        sys.stdout.flush()
        _last[0] = time.time()
    rc = proc.wait()
    _stop.set()
    msg = f"\n[colab_runner_b25k] exited with rc={rc}\n"
    log_f.write(msg); sys.stdout.write(msg); sys.stdout.flush()
    if rc != 0:
        sys.exit(rc)
