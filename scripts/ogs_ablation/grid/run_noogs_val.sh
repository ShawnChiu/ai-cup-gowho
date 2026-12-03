#!/bin/bash
# B171 S10：無 OGS 流程的 D6 網格（val p=0.08），同一支 grid171.py、同一個網格，經 map.json 改讀 runs/b171/pipe；可重跑接續
cd /d/Project/ai-cup-gowho
PYTHONIOENCODING=utf-8 PYTHONPATH=src CUDA_VISIBLE_DEVICES=-1 /c/Users/Shawn/miniforge3/envs/gowho/python.exe runs/b171/pathmap.py map runs/b171/map.json runs/b171/grid171.py runs/b171/grid/noogs_val.tsv val --selfcheck >> runs/b171/grid/noogs_val.log 2>&1
echo "exit $?" >> runs/b171/grid/noogs_val.log
