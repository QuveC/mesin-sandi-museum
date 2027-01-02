"""Rebuild the notebook's validation episodes (holdout T-sim + TR-sim) with numpy only (no torch / no GPU).
Identical algorithm to the notebook (make_split seed 2026, build_val_T / build_val_TR). Saves a pickle."""
import csv, sys, pickle
import numpy as np, pandas as pd
DATA = sys.argv[1] if len(sys.argv) > 1 else '../..'
START, NT, NTR = (int(x) for x in (sys.argv[2:5] if len(sys.argv) > 4 else (400, 200, 200)))
OUT = sys.argv[5] if len(sys.argv) > 5 else f'analysis/val_eps_{START}_{START + NT - 1}.pkl'
SHORT_ROWS, LONG_ROWS = tuple(range(8, 13)), tuple(range(0, 8))
test = pd.read_csv(f'{DATA}/test.csv', keep_default_na=False, dtype=str)
protected = set(test.task_id[test.task_id.str.startswith('TR')])
ids = set()
with open(f'{DATA}/train.csv', newline='', encoding='utf-8') as f:
    r = csv.reader(f); next(r)
    for row in r: ids.add(row[0])
cand = sorted(ids - protected)
rng = np.random.RandomState(2026); perm = rng.permutation(len(cand))
need = set(cand[i] for i in perm[:1500 + 2600])
rows = {}
with open(f'{DATA}/train.csv', newline='', encoding='utf-8') as f:
    r = csv.reader(f); next(r)
    for t, rid, i, o in r:
        if t in need: rows.setdefault(t, []).append((rid, i.split(), o.split()))
M = {t: [(i, o) for _, i, o in sorted(v)] for t, v in rows.items()}
def eligible(rs):
    return [r for r in SHORT_ROWS if not any(rs[r][0][-1] in rs[k][0] for k in range(len(rs)) if k != r)]
holdout = sorted(cand[i] for i in perm[:1500])
trsim = {}
for i in perm[1500:]:
    if len(trsim) >= 1500: break
    el = eligible(M[cand[i]])
    if el: trsim[cand[i]] = int(rng.choice(el))
trsim = dict(sorted(trsim.items()))
eps = []
rT = np.random.RandomState(1000)
for t in holdout[START:START + NT]:
    rs = M[t]; sup = [rs[r] for r in rT.choice(LONG_ROWS, 6, replace=False)]
    eps.append(dict(task_id=t, kind='T', support=sup,
                    queries=[dict(qid=f'{t}_v0_{r:02d}', input=rs[r][0], target=rs[r][1][-1]) for r in SHORT_ROWS]))
rR = np.random.RandomState(2000)
for t, r in list(trsim.items())[START:START + NTR]:
    idx = [k for k in range(13) if k != r]; rR.shuffle(idx)
    eps.append(dict(task_id=t, kind='TR', support=[M[t][k] for k in idx],
                    queries=[dict(qid=f'{t}_x_{r:02d}', input=M[t][r][0], target=M[t][r][1][-1])]))
pickle.dump(eps, open(OUT, 'wb'))
print('saved', OUT, len(eps), 'episodes', sum(len(e['queries']) for e in eps), 'queries')
