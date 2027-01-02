#!/bin/bash
# local GPU queue with evaluations in between (never two GPU jobs at once)
cd "/c/backup file d/lomba/task-3/work"
waitfor() { until grep -q "training worker done\|Traceback" "logs/local_$1.out" 2>/dev/null; do sleep 60; done; }
train() { python -u analysis/local_train.py $1 > logs/local_$1.out 2>&1; }
waitfor kebersamaan_f1
python -u analysis/a12_ab.py kebersamaan_f1/best.pt kebersamaan_f1/last.pt > logs/ab_f1.log 2>&1
train kebersamaan_v1f
train kebersamaan_v1c
python -u analysis/a12_ab.py kebersamaan_v1f/best.pt kebersamaan_v1f/last.pt kebersamaan_v1c/best.pt kebersamaan_v1c/last.pt > logs/ab_v1fc.log 2>&1
train kebersamaan_m9
python -u analysis/a12_ab.py kebersamaan_m9/best.pt kebersamaan_m9/last.pt > logs/ab_m9.log 2>&1
