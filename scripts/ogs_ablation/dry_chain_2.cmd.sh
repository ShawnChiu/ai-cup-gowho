#!/bin/bash
# chain_2 的 CPU 試跑（獨立行程，agent 的 session 結束後繼續跑）
cd /d/Project/ai-cup-gowho
DRY=1 CUDA_VISIBLE_DEVICES=-1 bash runs/b171/chain_2.sh > runs/b171/dry_chain_2.log 2>&1
echo "exit $?" >> runs/b171/dry_chain_2.log
