"""Support-output character n-gram prior for re-ranking: score = log(mix) + a * prior(c).
prior variants: bigram coverage, trigram coverage, smoothed char-bigram LM log-prob (with word boundaries).
Reports CV, wins/losses vs the baseline, and stability across the two halves of the holdout."""
import pickle, collections, math
import numpy as np
eps = pickle.load(open('analysis/val_eps_400_599.pkl', 'rb'))
st = pickle.load(open('analysis/a9_store.pkl', 'rb'))
MEMBERS = [('A4', 'B8'), ('L_A4', 'L_B8'), ('M2_A4', 'M2_B8'), ('M2L_A4', 'M2L_B8')]
WA = 4.0

def priors(sup):
    outs = [b for I, O in sup for b in O]
    bi = collections.Counter(); uni = collections.Counter(); tri = set()
    for w in outs:
        s = '^' + w + '$'
        for k in range(len(s) - 1):
            bi[s[k:k + 2]] += 1; uni[s[k]] += 1
        for k in range(len(w) - 2):
            tri.add(w[k:k + 3])
    bigs = set(b for b in bi if '^' not in b and '$' not in b)
    def lm(c):   # add-0.5 smoothed bigram LM, per-char average log-prob
        s = '^' + c + '$'; lp = 0.0
        for k in range(len(s) - 1):
            lp += math.log((bi[s[k:k + 2]] + 0.5) / (uni[s[k]] + 0.5 * 28))
        return lp / (len(s) - 1)
    def cov2(c):
        b = [c[k:k + 2] for k in range(len(c) - 1)]; return np.mean([x in bigs for x in b]) if b else 1.0
    def cov3(c):
        t = [c[k:k + 3] for k in range(len(c) - 2)]; return np.mean([x in tri for x in t]) if t else 1.0
    return dict(cov2=cov2, cov3=cov3, lm=lm)

Q = []   # per query: (kind, half, w_in, tgt, {cand: (logmix, cov2, cov3, lm)})
for i, ep in enumerate(eps):
    e = st[ep['task_id']]; P = priors(ep['support'])
    for q in ep['queries']:
        qid = q['qid']
        dA = [e[a][0].get(qid, {}) for a, b in MEMBERS]; dB = [e[b][0].get(qid, {}) for a, b in MEMBERS]
        cands = set().union(*dA, *dB)
        mix = {c: sum(WA * a.get(c, 0) + b.get(c, 0) for a, b in zip(dA, dB)) for c in cands}
        Q.append((ep['kind'], (i % 2), q['input'][-1], q['target'],
                  {c: (math.log(mix[c] + 1e-12), P['cov2'](c), P['cov3'](c), P['lm'](c)) for c in cands}))

def evaluate(fn, subset=None):
    hits = []
    for kind, half, w_in, tgt, C in Q:
        if subset is not None and half != subset: continue
        if not C: hits.append((kind, False)); continue
        order = sorted(C, key=lambda c: -fn(C[c]))
        words = [w for w in order if w != w_in] + [w for w in order if w == w_in]
        hits.append((kind, tgt in words[:2]))
    aT = np.mean([h for k, h in hits if k == 'T']); aR = np.mean([h for k, h in hits if k == 'TR'])
    return (4250 * aT + 450 * aR) / 4700, [h for _, h in hits]

base_cv, base_h = evaluate(lambda v: v[0])
base0, _ = evaluate(lambda v: v[0], 0); base1, _ = evaluate(lambda v: v[0], 1)
print(f'baseline: CV {base_cv:.4f} | halves {base0:.4f} / {base1:.4f}')
for name, idx in (('cov2', 1), ('cov3', 2), ('lm', 3)):
    for a in (0.5, 1.0, 2.0, 3.0, 5.0):
        cv, h = evaluate(lambda v: v[0] + a * v[idx])
        h0, _ = evaluate(lambda v: v[0] + a * v[idx], 0); h1, _ = evaluate(lambda v: v[0] + a * v[idx], 1)
        win = sum(x and not y for x, y in zip(h, base_h)); loss = sum(y and not x for x, y in zip(h, base_h))
        print(f'{name:5s} a={a:<4} CV {cv:.4f} ({cv - base_cv:+.4f}) | halves {h0 - base0:+.4f} / {h1 - base1:+.4f} | wins {win} losses {loss}')
for a2, a3 in ((1.0, 1.0), (1.0, 2.0), (2.0, 1.0)):
    cv, h = evaluate(lambda v: v[0] + a2 * v[1] + a3 * v[3])
    win = sum(x and not y for x, y in zip(h, base_h)); loss = sum(y and not x for x, y in zip(h, base_h))
    print(f'cov2*{a2} + lm*{a3}: CV {cv:.4f} ({cv - base_cv:+.4f}) | wins {win} losses {loss}')
