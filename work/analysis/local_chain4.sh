#!/bin/bash
# after the overnight models: validate bigram prior + TR-only TTT on holdout 600-799
cd "/c/backup file d/lomba/task-3/work"
until grep -q "ensemble of\|Traceback" logs/ab_night.log 2>/dev/null; do sleep 60; done
python -u analysis/a13_validate.py > logs/a13_validate.log 2>&1
