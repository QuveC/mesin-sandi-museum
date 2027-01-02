#!/bin/bash
# overnight continuation after local_chain2.sh: pick feature or plain models from the A/B result, train two more
cd "/c/backup file d/lomba/task-3/work"
until grep -q "ensemble of\|Traceback" logs/ab_m9.log 2>/dev/null; do sleep 60; done
choice=$(python analysis/decide_feats.py 2>> logs/decide.log); echo "$(date) choice=$choice" >> logs/decide.log
if [ "$choice" = "feats" ]; then a=kebersamaan_f6; b=kebersamaan_f7; else a=kebersamaan_m10; b=kebersamaan_m11; fi
for st in $a $b; do python -u analysis/local_train.py $st > logs/local_$st.out 2>&1; done
python -u analysis/a12_ab.py $a/best.pt $b/best.pt > logs/ab_night.log 2>&1
