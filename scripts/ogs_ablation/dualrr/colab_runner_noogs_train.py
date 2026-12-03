"""B171 S9a：雙流重排器 25k 拿掉 OGS，只訓練（Colab L4 前景 kernel runner）。

照原配方兩段（第 1 段 runs/b160_dualrerank/colab_runner_plan_ab.py STEP 3/3、第 2 段 scripts/dual_rerank/colab_runner_b25k.py），
唯一差別：不加 --use-ogs、data root 裡沒有 processed/ogs；凍結的三個編碼器是 b171 版（控制端上傳時放在原路徑）。
兩段都不打分（--score-pools 留空），打分等無 OGS 的候選池（ens135／sbase）做好後在 S9b 用 --score-only 做。
log 出現 "OGS players" 就中止。
"""
import os
import subprocess
import sys
import threading
import time

ROOT = "/content/gowho"
OUT1 = f"{ROOT}/runs/b171/dualrr_s1"
OUT2 = f"{ROOT}/runs/b171/dualrr"
LOG = f"{ROOT}/runs/b171/dualrr_noogs.log"
COMMON = [
    "python3", "-u", f"{ROOT}/scripts/dual_rerank/train_dual_rerank.py",
    "--data-root", f"{ROOT}/data", "--runs-root", f"{ROOT}/runs", "--cache-dir", "/content/dualrr_cache_noogs",
    "--q-limit", "256", "--g-limit", "768", "--eval-g-limit", "1024", "--players-per-episode", "12",
    "--top-k", "30", "--score-pools",
]
os.makedirs(OUT2, exist_ok=True)
assert not os.path.exists(f"{ROOT}/data/processed/ogs"), "data root 裡有 processed/ogs"

_last = [time.time()]
_stop = threading.Event()


def _hb():
    while not _stop.wait(25.0):
        if time.time() - _last[0] >= 24.0:
            sys.stdout.write(f"[b171-dualrr-hb {time.strftime('%H:%M:%S')}]\n")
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
    p = subprocess.Popen(COMMON + args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        log_f.write(line); log_f.flush()
        sys.stdout.write(line); sys.stdout.flush()
        _last[0] = time.time()
        if "OGS players" in line:
            p.kill()
            sys.exit("偵測到 OGS players，中止")
    rc = p.wait()
    if rc != 0:
        sys.exit(rc)
    tail = f"=== {title} done ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
    log_f.write(tail); sys.stdout.write(tail); sys.stdout.flush()


with open(LOG, "a", buffering=1) as log_f:
    run_step("S9a stage 1 (25k steps, 150 min cap)",
             ["--out-dir", OUT1, "--steps", "25000", "--max-minutes", "150", "--lr", "3e-4", "--seed", "160"],
             f"{OUT1}/final.pt", log_f)
    run_step("S9a stage 2 (resume, 15k steps, 240 min cap)",
             ["--out-dir", OUT2, "--resume", f"{OUT1}/final.pt",
              "--steps", "15000", "--max-minutes", "240", "--lr", "2e-4", "--seed", "260"],
             f"{OUT2}/final.pt", log_f)
    _stop.set()
    done = f"\n=== B171 DUALRR NOOGS TRAIN COMPLETE ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
    log_f.write(done); sys.stdout.write(done); sys.stdout.flush()
