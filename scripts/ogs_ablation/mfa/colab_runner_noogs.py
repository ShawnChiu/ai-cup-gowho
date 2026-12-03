"""B171 S8：MFA-Conformer v1 拿掉 OGS（Colab TPU 前景 kernel runner）。

和原配方（scripts/mfa_conformer/run_plan_c.sh，out_v1）的唯一差別：data root 裡沒有 processed/ogs，
所以 jax_mfa.py:657 不會載入 OGS，ArcFace 類別只有 6,807 位官方訓練玩家。--extra-per-epoch 照原值留著
（沒有 extra_store 時不會用到，jax_mfa.py:841）。第 3 階段只在 val／test 微調（B171 只在 v2 big 評分）。
任何一步的 log 出現 "OGS extra:" 就中止。
"""
import os
import subprocess
import sys
import threading
import time

ROOT = "/content/gowho"
OUT = f"{ROOT}/runs/b171/mfa_v1"
CACHE = "/content/mfa_cache_noogs"
LOG = f"{ROOT}/runs/b171/mfa_noogs.log"
ARCH = ["--dim", "320", "--layers", "8", "--heads", "8", "--ffn", "1280", "--mfa-dim", "512", "--emb-dim", "320"]
JAX = ["python3", "-u", "scripts/mfa_conformer/jax_mfa.py", "--data-root", f"{ROOT}/data", "--cache-dir", CACHE]
os.makedirs(OUT, exist_ok=True)
assert not os.path.exists(f"{ROOT}/data/processed/ogs"), "data root 裡有 processed/ogs，會載入 OGS"

_last = [time.time()]
_stop = threading.Event()


def _hb():
    while not _stop.wait(25.0):
        if time.time() - _last[0] >= 24.0:
            sys.stdout.write(f"[b171-mfa-hb {time.strftime('%H:%M:%S')}]\n")
            sys.stdout.flush()
            _last[0] = time.time()


threading.Thread(target=_hb, daemon=True).start()


def run_step(title, args, done_file, log_f):
    if os.path.exists(done_file):
        msg = f"\n=== skip {title}（已有 {done_file}）===\n"
        log_f.write(msg); sys.stdout.write(msg); sys.stdout.flush()
        return
    hdr = f"\n=== {title} start ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
    log_f.write(hdr); sys.stdout.write(hdr); sys.stdout.flush()
    _last[0] = time.time()
    p = subprocess.Popen(JAX + args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        log_f.write(line); log_f.flush()
        sys.stdout.write(line); sys.stdout.flush()
        _last[0] = time.time()
        if line.startswith("OGS extra:"):
            p.kill()
            sys.exit("偵測到 OGS extra，中止")
    rc = p.wait()
    if rc != 0:
        sys.exit(rc)
    tail = f"=== {title} done ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
    log_f.write(tail); sys.stdout.write(tail); sys.stdout.flush()


with open(LOG, "a", buffering=1) as log_f:
    run_step("S8 stage 1 pretrain",
             ["--stage", "pretrain", "--out-dir", f"{OUT}/pretrain", *ARCH,
              "--epochs", "5", "--batch-size", "128", "--lr", "5e-4", "--warmup", "800",
              "--extra-per-epoch", "874297", "--seed", "42"],
             f"{OUT}/pretrain/pretrain_final.pkl", log_f)
    run_step("S8 stage 2 arcface",
             ["--stage", "arcface", "--out-dir", f"{OUT}/arcface", "--init-ckpt", f"{OUT}/pretrain/pretrain_final.pkl", *ARCH,
              "--epochs", "7", "--batch-size", "128", "--lr", "2.5e-4", "--warmup", "1000", "--max-hours", "5.4",
              "--extra-per-epoch", "874297", "--seed", "42"],
             f"{OUT}/arcface/arcface_final.pkl", log_f)
    run_step("S8 stage 3 enroll val test",
             ["--stage", "enroll", "--out-dir", f"{OUT}/arcface", "--init-ckpt", f"{OUT}/arcface/arcface_final.pkl", *ARCH,
              "--batch-size", "128", "--enroll-steps", "300", "--enroll-pools", "val", "test", "--seed", "42"],
             f"{OUT}/arcface/enrolled/mfa_test_enr.pkl", log_f)
    _stop.set()
    done = f"\n=== B171 MFA NOOGS COMPLETE ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
    log_f.write(done); sys.stdout.write(done); sys.stdout.flush()
