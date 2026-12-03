"""Foreground Colab kernel runner for Plan C Stage 2+3 with 25s heartbeat (zero idle-prune!)."""
import os
import subprocess
import sys
import threading
import time

os.makedirs("/content/gowho/runs/c1_mfaconformer", exist_ok=True)
log_path = "/content/gowho/runs/c1_mfaconformer/plan_c_s23.log"
_last = [time.time()]
_stop = threading.Event()


def _hb():
    while not _stop.wait(25.0):
        if time.time() - _last[0] >= 24.0:
            sys.stdout.write(f"[tpu-hb {time.strftime('%H:%M:%S')}]\n")
            sys.stdout.flush()
            _last[0] = time.time()


threading.Thread(target=_hb, daemon=True).start()

with open(log_path, "w", buffering=1) as log_f:
    proc = subprocess.Popen(
        ["bash", "/content/gowho/runs/c1_mfaconformer/run_plan_c_stage23.sh"],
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
        _last[0] = time.time()
    rc = proc.wait()
    _stop.set()
    msg = f"\n[colab_runner_plan_c23] exited with rc={rc}\n"
    log_f.write(msg)
    sys.stdout.write(msg)
    sys.stdout.flush()
    if rc != 0:
        sys.exit(rc)
