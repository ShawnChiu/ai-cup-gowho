"""B171 S9b：雙流重排器打分（Colab L4 前景 kernel runner，--score-only）。

1. 自我檢查：原 25k final.pt＋原三個編碼器（/content/gowho/runs）＋原 b135_bundle，只打 val，
   拉回後和 runs/b160_dualrerank_25k/dualrr_val.npz 比（後端同為 L4）。
2. 無 OGS：b171 的 final.pt＋b171 編碼器（/content/b171/runs，放在原相對路徑）＋無 OGS 的 ens135／sbase，打 val、test。
"""
import subprocess
import sys
import time

G = "/content/gowho"
B = "/content/b171"
LOG = f"{B}/dualrr_score.log"
COMMON = ["python3", "-u", f"{G}/scripts/dual_rerank/train_dual_rerank.py", "--data-root", f"{G}/data",
          "--q-limit", "256", "--g-limit", "768", "--eval-g-limit", "1024", "--players-per-episode", "12", "--top-k", "30"]
RUNS = [
    ("selfcheck (original 25k, val)",
     ["--runs-root", f"{G}/runs", "--cache-dir", "/content/cache_ref", "--out-dir", f"{B}/selfcheck",
      "--score-only", f"{G}/runs/b160_dualrerank_25k/final.pt", "--base-scores-dir", f"{G}/runs/b135_bundle",
      "--score-pools", "val"]),
    ("b171 no-OGS (val, test)",
     ["--runs-root", f"{B}/runs", "--cache-dir", "/content/cache_b171", "--out-dir", f"{B}/out",
      "--score-only", f"{B}/dualrr/final.pt", "--base-scores-dir", f"{B}/b135_bundle",
      "--score-pools", "val", "test"]),
]

with open(LOG, "a", buffering=1) as log_f:
    for title, args in RUNS:
        hdr = f"\n=== {title} start ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
        log_f.write(hdr); sys.stdout.write(hdr); sys.stdout.flush()
        p = subprocess.Popen(COMMON + args, cwd=G, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert p.stdout is not None
        for line in p.stdout:
            log_f.write(line); log_f.flush()
            sys.stdout.write(line); sys.stdout.flush()
        rc = p.wait()
        if rc != 0:
            sys.exit(rc)
        log_f.write(f"=== {title} done ===\n")
    log_f.write(f"\n=== B171 DUALRR SCORE COMPLETE ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
