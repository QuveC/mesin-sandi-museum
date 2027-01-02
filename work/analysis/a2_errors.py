import sys, os, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from nbdefs import G
eps = G['val_episodes'](400, 300, 300)
C = pickle.load(open('analysis/a1_cands.pkl', 'rb'))['cands']['best']
rows = []
for ep in eps:
    sup_in = ''.join(w for I, O in ep['support'] for w in I)
    sup_words = set(w for I, O in ep['support'] for w in I)
    for q in ep['queries']:
        c = C.get(q['qid'], [])
        words = [w for w, _ in c]
        tot = sum(s for _, s in c) or 1
        rank = words.index(q['target']) + 1 if q['target'] in words else 99
        w = q['input'][-1]
        rows.append(dict(kind=ep['kind'], n_words=len(q['input']), rank=rank, p1=c[0][1] / tot if c else 0,
                         p1abs=c[0][1] if c else 0, unseen_letters=sum(ch not in sup_in for ch in set(w)),
                         prefix_in_sup=all(x in sup_words for x in q['input'][:-1]), wlen=len(w), tlen=len(q['target']),
                         len_eq=len(w) == len(q['target'])))
d = pd.DataFrame(rows); T = d[d.kind == 'T']
print('T: rank distribution', T['rank'].value_counts().sort_index().to_dict())
print('T hit@1 %.3f hit@2 %.3f hit@4 %.3f in-beam %.3f' % ((T['rank'] <= 1).mean(), (T['rank'] <= 2).mean(), (T['rank'] <= 4).mean(), (T['rank'] < 99).mean()))
T = T.assign(hit=T['rank'] <= 2)
print(T.groupby('unseen_letters').hit.agg(['mean', 'count']))
print(T.groupby('prefix_in_sup').hit.agg(['mean', 'count']))
print(T.groupby('len_eq').hit.agg(['mean', 'count']))
T['p1b'] = pd.cut(T.p1abs, [0, .2, .4, .6, .8, .9, 1.01])
print(T.groupby('p1b').hit.agg(['mean', 'count']))
T['wl'] = pd.cut(T.wlen, [0, 3, 5, 7, 9, 20])
print(T.groupby('wl').hit.agg(['mean', 'count']))
