"""Foreground Colab kernel runner for Plan A + Plan B on L4 GPU (keeps kernel BUSY 100% of time!).

Sequential zero-gap pipeline:
  [1/3] Plan A KataGo HumanSL residual extraction on test, pub2, priv2 (~28 min)
  [2/3] Plan A Supervised 6,807-player ArcFace MLP + Global SNR-WCCN/LDA + Enroll (~65 min)
  [3/3] Plan B Flash-SDPA Disentangled Dual-Stream Bidirectional Reranker (~160 min)
"""
import os
import subprocess
import sys
import threading
import time

os.makedirs("/content/gowho/runs/a1_humansl", exist_ok=True)
os.makedirs("/content/gowho/runs/b160_dualrerank", exist_ok=True)
log_path = "/content/gowho/runs/plan_ab.log"
_last_out = [time.time()]
_stop_hb = threading.Event()


def _heartbeat():
    while not _stop_hb.wait(20.0):
        if time.time() - _last_out[0] >= 19.0:
            sys.stdout.write(f"[heartbeat {time.strftime('%H:%M:%S')}]\n")
            sys.stdout.flush()
            _last_out[0] = time.time()


threading.Thread(target=_heartbeat, daemon=True).start()


def run_step(title: str, cmd: list[str], log_f) -> None:
    hdr = f"\n==================== {title} ({time.strftime('%Y-%m-%d %H:%M:%S')}) ====================\n"
    log_f.write(hdr)
    sys.stdout.write(hdr)
    sys.stdout.flush()
    _last_out[0] = time.time()
    proc = subprocess.Popen(
        cmd,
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
    if rc != 0:
        err = f"\n[ERROR] Step '{title}' exited with rc={rc}\n"
        log_f.write(err)
        sys.stdout.write(err)
        sys.stdout.flush()
        sys.exit(rc)


with open(log_path, "w", buffering=1) as log_f:
    run_step(
        "STEP 1/3: Plan A KataGo HumanSL Residuals on pub2, priv2",
        [
            "python3", "-u", "/content/gowho/runs/a1_humansl/probe_humansl.py",
            "--data-root", "/content/gowho/data",
            "--katago-dir", "/content/katago_humansl",
            "--out-dir", "/content/gowho/runs/a1_humansl",
            "--pools", "pub2", "priv2",
            "--max-samples", "40", "--batch-size", "256", "--skip-parity",
        ],
        log_f,
    )

    run_step(
        "STEP 2/3: Plan A Supervised 6807-player ArcFace MLP + Global SNR-WCCN/LDA + Enroll",
        [
            "python3", "-u", "/content/gowho/runs/a1_humansl/train_humansl_head.py",
            "--data-root", "/content/gowho/data",
            "--katago-dir", "/content/katago_humansl",
            "--emb-dir", "/content/gowho/runs/a1_humansl",
            "--games-per-player", "12", "--max-samples", "24", "--batch-size", "256",
            "--epochs", "35", "--enroll-steps", "300", "--seed", "42",
            "--pools", "val", "test", "pub2", "priv2",
        ],
        log_f,
    )

    run_step(
        "STEP 3/3: Plan B Flash-SDPA Disentangled Dual-Stream Bidirectional Reranker",
        [
            "python3", "-u", "/content/gowho/runs/b160_dualrerank/train_dual_rerank.py",
            "--data-root", "/content/gowho/data",
            "--runs-root", "/content/gowho/runs",
            "--cache-dir", "/content/mfa_cache",
            "--out-dir", "/content/gowho/runs/b160_dualrerank",
            "--base-scores-dir", "/content/gowho/runs/b135_bundle",
            "--steps", "25000", "--max-minutes", "150", "--lr", "3e-4",
            "--q-limit", "256", "--g-limit", "768", "--eval-g-limit", "1024",
            "--players-per-episode", "12", "--seed", "160",
            "--use-ogs", "--top-k", "30", "--score-pools", "val", "test", "pub2", "priv2",
        ],
        log_f,
    )

    done = f"\n==================== ALL PLAN A + B STEPS COMPLETE ({time.strftime('%Y-%m-%d %H:%M:%S')}) ====================\n"
    log_f.write(done)
    sys.stdout.write(done)
    sys.stdout.flush()
