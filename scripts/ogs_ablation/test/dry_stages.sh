#!/bin/bash
# stages171 試跑（未跑完的有 OGS 網格，--allow-partial），數字不報告
cd /d/Project/ai-cup-gowho
export PYTHONIOENCODING=utf-8 PYTHONPATH=src CUDA_VISIBLE_DEVICES=-1
/c/Users/Shawn/miniforge3/envs/gowho/python.exe runs/b171/stages171.py runs/b171/grid/ogs_val.tsv runs/b171/test/dry_stages_ogs.txt --ref runs/b171/test/dry_ogs.npz --allow-partial >> runs/b171/test/dry_stages_ogs.log 2>&1
echo "exit $?" >> runs/b171/test/dry_stages_ogs.log
