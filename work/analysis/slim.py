"""Memory-light version of nbdefs: loads only the train machines needed for the holdout / TR-sim split
(identical split algorithm and episodes as the notebook)."""
import os, csv
import numpy as np, pandas as pd
os.environ.setdefault('MPLBACKEND', 'Agg')
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.path.join(HERE, '..', 'nb_src', 'kebersamaan_Task3_Notebook.py')
# pass 1: all task ids
ids = set()
with open(f'{DATA}/train.csv', newline='', encoding='utf-8') as f:
    r = csv.reader(f); next(r)
    for row in r: ids.add(row[0])
test = pd.read_csv(f'{DATA}/test.csv', keep_default_na=False, dtype=str)
protected = sorted(set(test.task_id[test.task_id.str.startswith('TR')]))
cand = sorted(ids - set(protected)); perm = np.random.RandomState(2026).permutation(len(cand))
need = set(cand[i] for i in perm[:1500 + 2600])
rows = []
with open(f'{DATA}/train.csv', newline='', encoding='utf-8') as f:
    r = csv.reader(f); hdr = next(r)
    for row in r:
        if row[0] in need: rows.append(row)
SLIM_TRAIN = pd.DataFrame(rows, columns=hdr); del rows
src = open(SRC, encoding='utf-8').read()
src = src[:src.index('# ## 8. Training')]
a = src.index('# ### Plot EDA ringkas'); b = src.index('# ## 3. Metrik'); src = src[:a] + src[b:]
reps = [("train_df = load_csv(f'{LOCAL}/train.csv')", "train_df = SLIM_TRAIN"),
        ("    cand = sorted(set(M) - set(protected))", "    cand = sorted(ALL_IDS - set(protected))")]
for x, y in reps:
    assert src.count(x) == 1, x; src = src.replace(x, y)
G = {'__name__': 'slim', 'SLIM_TRAIN': SLIM_TRAIN, 'ALL_IDS': ids}
_cwd = os.getcwd(); os.chdir(os.path.join(HERE, '..', 'nb_src'))
exec(compile(src, SRC, 'exec'), G)
os.chdir(_cwd)
assert len(G['SPLIT']['trsim']) == 1500 and len(G['SPLIT']['holdout']) == 1500
