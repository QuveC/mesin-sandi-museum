"""Error decomposition of the 4-model ensemble (v1 b/l + m2 b/l, A4+B8, wA=4) on holdout 400-599 + TR-sim 400-599."""
import sys, os, pickle, collections
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from slim import G
eps = G['val_episodes'](400, 200, 200); top2 = G['top2']
st = pickle.load(open('analysis/a9_store.pkl', 'rb'))
fam = pd.read_csv('splits/families.csv').set_index('task_id')['family'].to_dict()

def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]

W = 4
rows = []
for ep in eps:
    e = st[ep['task_id']]
    parts = [(e['A4'][0], W), (e['B8'][0], 1), (e['L_A4'][0], W), (e['L_B8'][0], 1),
             (e['M2_A4'][0], W), (e['M2_B8'][0], 1), (e['M2L_A4'][0], W), (e['M2L_B8'][0], 1)]
    for q in ep['queries']:
        acc = collections.defaultdict(float)
        for d, w in parts:
            for x, p in d.get(q['qid'], {}).items():
                acc[x] += w * p
        c = sorted(acc.items(), key=lambda x: -x[1]); tot = sum(acc.values()) or 1
        p1, p2 = top2(c, q['input'], ep['support'])
        words = [w for w, _ in c]
        t = q['target']
        rank = words.index(t) if t in acc else -1
        rows.append(dict(kind=ep['kind'], fam=fam.get(ep['task_id'], '?'), nw=len(q['input']), hit=t in (p1, p2),
                         rank=rank, conf1=c[0][1] / tot if c else 0, ed1=lev(p1, t), lenok=len(p1) == len(t),
                         in_support_words=sum(w in {x for I, O in ep['support'] for x in I} for w in q['input'][:-1]) / max(1, len(q['input']) - 1)))
df = pd.DataFrame(rows)
print('overall hit', round(df.hit.mean(), 4), '| n', len(df))
miss = df[~df.hit]
print('\nmissed queries:', len(miss), f'({len(miss) / len(df):.1%} of all)')
print('  truth not in candidate union :', (miss['rank'] == -1).sum())
print('  truth in union, rank >= 2    :', (miss['rank'] >= 2).sum())
print('\nedit distance between our pred_1 and the truth (missed only):')
print(miss.ed1.clip(upper=5).value_counts().sort_index().rename({5: '5+'}).to_string())
print('\nmissed with same length as truth:', round(miss.lenok.mean(), 3))
print('\nconfidence of top-1 (share of ensemble mass) -> accuracy')
df['cbin'] = pd.cut(df.conf1, [0, .2, .4, .6, .8, .95, 1.01])
print(df.groupby('cbin', observed=True).hit.agg(['mean', 'count']).to_string())
print('\nby family'); print(df.groupby('fam').hit.agg(['mean', 'count']).to_string())
print('\nby query length'); print(df.groupby('nw').hit.agg(['mean', 'count']).to_string())
