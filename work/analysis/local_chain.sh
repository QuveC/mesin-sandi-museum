#!/bin/bash
# local GPU queue: arg1 = stage currently running (wait for it), then train the remaining args one after another
cd "/c/backup file d/lomba/task-3/work"
prev=$1; shift
for st in "$@"; do
  until grep -q "training worker done\|Traceback" logs/local_$prev.out 2>/dev/null; do sleep 60; done
  python -u analysis/local_train.py $st > logs/local_$st.out 2>&1
  prev=$st
done
