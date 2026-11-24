"""Foreground Colab kernel runner for Plan C (keeps TPU Jupyter kernel BUSY 100% of the time!).

Does NOT import jax or torch in the kernel process so child jax_mfa.py gets exclusive TPU access.
Streams every line to both Jupyter stdout and /content/gowho/runs/c1_mfaconformer/plan_c.log.
"""
import os
import subprocess
import sys

os.makedirs("/content/gowho/runs/c1_mfaconformer", exist_ok=True)
log_path = "/content/gowho/runs/c1_mfaconformer/plan_c.log"

with open(log_path, "w", buffering=1) as log_f:
    proc = subprocess.Popen(
        ["bash", "/content/gowho/runs/c1_mfaconformer/run_plan_c.sh"],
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
    rc = proc.wait()
    msg = f"\n[colab_runner_plan_c] exited with rc={rc}\n"
    log_f.write(msg)
    sys.stdout.write(msg)
    sys.stdout.flush()
    if rc != 0:
        sys.exit(rc)
