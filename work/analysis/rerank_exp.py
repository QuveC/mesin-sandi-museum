"""Candidate re-ranker experiment (train-holdout only): features from the ensemble's candidate distributions + support
statistics -> gradient boosting, grouped 5-fold CV by machine -> Acc@2 vs the plain mixture ranking."""
import pickle, collections, math, sys
import numpy as np
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

eps = pickle.load(open('analysis/val_eps_400_599.pkl', 'rb'))
st = pickle.load(open('analysis/a9_store.pkl', 'rb'))
MEMBERS = [('A4', 'B8'), ('L_A4', 'L_B8'), ('M2_A4', 'M2_B8'), ('M2L_A4', 'M2L_B8')]
WA = 4.0
V = set('aeiou')

def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]

def support_stats(sup):
    pairs = [(a, b) for I, O in sup for a, b in zip(I, O)]
    diffs = collections.Counter(len(b) - len(a) for a, b in pairs)
    n = len(pairs)
    rel = {'same': sum(len(a) == len(b) for a, b in pairs) / n,
           'dbl': sum(len(b) == 2 * len(a) for a, b in pairs) / n,
           'pal': sum(len(b) == 2 * len(a) - 1 for a, b in pairs) / n}
    dmode, dcnt = diffs.most_common(1)[0]
    out_chars = set(''.join(b for _, b in pairs))
    bigr = set(b[k:k + 2] for _, b in pairs for k in range(len(b) - 1))
    ed = np.mean([lev(a, b) / max(len(a), len(b)) for a, b in pairs])
    cont = np.mean([a in b for a, b in pairs])          # input kept inside the output
    same_first = np.mean([a[0] == b[0] for a, b in pairs])
    return dict(dmode=dmode, dcons=dcnt / n, rel=rel, out_chars=out_chars, bigr=bigr, ed=ed, cont=cont, same_first=same_first)

rows, labels, groups, qkeys = [], [], [], []
meta = []   # (qid, kind, cand, w_in, target)
for ep in eps:
    e = st[ep['task_id']]; ss = support_stats(ep['support'])
    for q in ep['queries']:
        qid, w_in, tgt = q['qid'], q['input'][-1], q['target']
        dA = [e[a][0].get(qid, {}) for a, b in MEMBERS]; dB = [e[b][0].get(qid, {}) for a, b in MEMBERS]
        cands = set().union(*dA, *dB)
        if not cands:
            continue
        M = len(MEMBERS)
        mix = {c: sum(WA * a.get(c, 0) + b.get(c, 0) for a, b in zip(dA, dB)) / ((WA + 1) * M) for c in cands}
        Am = {c: np.mean([a.get(c, 0) for a in dA]) for c in cands}; Bm = {c: np.mean([b.get(c, 0) for b in dB]) for c in cands}
        order = sorted(cands, key=lambda c: -mix[c]); rk = {c: i for i, c in enumerate(order)}
        rA = {c: i for i, c in enumerate(sorted(cands, key=lambda c: -Am[c]))}
        rB = {c: i for i, c in enumerate(sorted(cands, key=lambda c: -Bm[c]))}
        top = mix[order[0]]; tot = sum(mix.values())
        Lin = len(w_in)
        for c in cands:
            L = len(c)
            fits = {'same': L == Lin, 'dbl': L == 2 * Lin, 'pal': L == 2 * Lin - 1}
            fitscore = sum(ss['rel'][k] * fits[k] for k in fits) + ss['dcons'] * (L - Lin == ss['dmode'])
            bg = [c[k:k + 2] for k in range(len(c) - 1)]
            f = [
                mix[c] / tot, math.log(mix[c] + 1e-9), mix[c] / top, rk[c], rA[c], rB[c],
                math.log(Am[c] + 1e-9), math.log(Bm[c] + 1e-9), Am[c] / (Am[c] + Bm[c] + 1e-12),
                np.mean([c in a for a in dA]), np.mean([c in b for b in dB]),
                max(a.get(c, 0) for a in dA), min(a.get(c, 0) for a in dA), max(b.get(c, 0) for b in dB),
                L - Lin, L - Lin - ss['dmode'], ss['dcons'], fitscore,
                np.mean([ch in ss['out_chars'] for ch in c]), np.mean([x in ss['bigr'] for x in bg]) if bg else 1.0,
                float(c == w_in), lev(c, w_in) / max(L, Lin) - ss['ed'], float(w_in in c) - ss['cont'],
                float(c[0] == w_in[0]) - ss['same_first'], len(cands), len(q['input']), float(ep['kind'] == 'TR'),
            ]
            rows.append(f); labels.append(int(c == tgt)); groups.append(ep['task_id']); meta.append((qid, ep['kind'], c, w_in, tgt))
X = np.array(rows, dtype=np.float64); y = np.array(labels); g = np.array(groups)
print('candidates', len(y), '| positives', y.sum(), '| queries', len({m[0] for m in meta}))

def acc2(score):
    byq = collections.defaultdict(list)
    for (qid, kind, c, w_in, tgt), s in zip(meta, score):
        byq[qid].append((s, c, w_in, tgt, kind))
    hT = nT = hR = nR = 0
    for qid, lst in byq.items():
        lst.sort(key=lambda x: -x[0]); w_in, tgt, kind = lst[0][2], lst[0][3], lst[0][4]
        words = [c for _, c, *_ in lst]; words = [w for w in words if w != w_in] + [w for w in words if w == w_in]
        p = words[:2]; hit = tgt in p
        if kind == 'T': hT += hit; nT += 1
        else: hR += hit; nR += 1
    aT, aR = hT / nT, hR / nR
    return (4250 * aT + 450 * aR) / 4700, aT, aR

base = X[:, 0]
print('baseline mixture (wA=4)      CV %.4f (T %.4f TR %.4f)' % acc2(base))
oof = np.zeros(len(y))
params = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0, deterministic=True)
for tr, va in GroupKFold(n_splits=5).split(X, y, g):
    m = lgb.train(params, lgb.Dataset(X[tr], y[tr]), num_boost_round=300)
    oof[va] = m.predict(X[va])
print('reranker (LGBM, 5-fold OOF)  CV %.4f (T %.4f TR %.4f)' % acc2(oof))
# ranking objective (lambdarank) grouped by query
qid_arr = np.array([m[0] for m in meta]); oof2 = np.zeros(len(y))
for tr, va in GroupKFold(n_splits=5).split(X, y, g):
    order = np.argsort(qid_arr[tr], kind='stable'); tri = tr[order]
    _, cnt = np.unique(qid_arr[tri], return_counts=True)
    # lightgbm needs contiguous groups in the given order
    seen = []; last = None
    for qq in qid_arr[tri]:
        if qq != last: seen.append(0); last = qq
        seen[-1] += 1
    m = lgb.train(dict(params, objective='lambdarank', metric='ndcg', eval_at=[2]), lgb.Dataset(X[tri], y[tri], group=seen), num_boost_round=300)
    oof2[va] = m.predict(X[va])
print('reranker (lambdarank, OOF)   CV %.4f (T %.4f TR %.4f)' % acc2(oof2))

# --- smaller / more regularised variants ---
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
for nl, nr in ((4, 100), (7, 150)):
    o = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=5).split(X, y, g):
        m = lgb.train(dict(params, num_leaves=nl, min_data_in_leaf=50), lgb.Dataset(X[tr], y[tr]), num_boost_round=nr)
        o[va] = m.predict(X[va])
    print(f'LGBM leaves={nl} rounds={nr}         CV %.4f (T %.4f TR %.4f)' % acc2(o))
for C in (0.01, 0.1, 1.0):
    o = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=5).split(X, y, g):
        sc = StandardScaler().fit(X[tr]); lr = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        o[va] = lr.decision_function(sc.transform(X[va]))
    print(f'logistic C={C}                CV %.4f (T %.4f TR %.4f)' % acc2(o))
# residual: log(mix) + a * (length-fit / bigram) adjustments, grid over a
for name, col in (('fitscore', 17), ('bigram', 19), ('len-mode', 15)):
    for a in (0.25, 0.5, 1.0):
        adj = -np.abs(X[:, col]) if name == 'len-mode' else X[:, col]
        print(f'log(mix) + {a} * {name:9s}       CV %.4f (T %.4f TR %.4f)' % acc2(X[:, 1] + a * adj))
