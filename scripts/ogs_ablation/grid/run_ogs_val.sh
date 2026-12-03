#!/bin/bash
# B171 S10：有 OGS 流程的 D6 網格（val p=0.08），可重跑接續
cd /d/Project/ai-cup-gowho
PYTHONIOENCODING=utf-8 PYTHONPATH=src /c/Users/Shawn/miniforge3/envs/gowho/python.exe runs/b171/grid171.py runs/b171/grid/ogs_val.tsv val --selfcheck >> runs/b171/grid/ogs_val.log 2>&1
echo "exit $?" >> runs/b171/grid/ogs_val.log
