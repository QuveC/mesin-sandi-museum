"""Night validation on a NEW holdout slice (600-799): candidate stores for the baseline members, then
(1) mixture vs mixture + support-bigram prior, (2) TTT only for TR episodes (v1 best), all with wA=4."""
import sys, os, time, pickle, collections, math
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from slim import G
from dec import episode_dists
CipherLM, top2 = G['CipherLM'], G['top2']
eps = pickle.load(open('analysis/val_eps_600_799.pkl', 'rb'))
OUT = 'analysis/a13_store.pkl'
st = pickle.load(open(OUT, 'rb')) if os.path.exists(OUT) else collections.defaultdict(dict)
members = [('v1b', 'ckpt/kebersamaan_v1/best.pt'), ('v1l', 'ckpt/kebersamaan_v1/last.pt'),
           ('m2b', '../results_extract/work/ckpt/kebersamaan_m2/best.pt'), ('m2l', '../results_extract/work/ckpt/kebersamaan_m2/last.pt')]
for key, path in members:
    if all(key + '_A4' in st[ep['task_id']] for ep in eps):
        continue
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = CipherLM(**ck['model_cfg']).cuda(); m.load_state_dict(ck['model']); m.eval(); del ck
    t0 = time.time()
    for ep in eps:
        st[ep['task_id']][key + '_A4'] = episode_dists(m, ep, beam=4, modes='A')[0]
        st[ep['task_id']][key + '_B8'] = episode_dists(m, ep, beam=8, modes='B')[0]
    print(key, f'{(time.time() - t0) / len(eps):.2f}s/ep', flush=True)
    del m; torch.cuda.empty_cache(); pickle.dump(dict(st), open(OUT, 'wb'))

def bigram_cov(sup):
    bigs = set(w[k:k + 2] for I, O in sup for w in O for k in range(len(w) - 1))
    return lambda c: np.mean([c[k:k + 2] in bigs for k in range(len(c) - 1)]) if len(c) > 1 else 1.0
def evaluate(keys, prior=0.0, WA=4.0):
    hT, hR = [], []
    for ep in eps:
        e = st[ep['task_id']]; cov = bigram_cov(ep['support'])
        for q in ep['queries']:
            acc = collections.defaultdict(float)
            for k in keys:
                for c, p in e[k + '_A4'].get(q['qid'], {}).items(): acc[c] += WA * p
                for c, p in e[k + '_B8'].get(q['qid'], {}).items(): acc[c] += p
            sc = {c: math.log(v + 1e-12) + prior * cov(c) for c, v in acc.items()}
            o = sorted(sc, key=lambda c: -sc[c]); w_in = q['input'][-1]; o = [x for x in o if x != w_in] + [x for x in o if x == w_in]
            (hT if ep['kind'] == 'T' else hR).append(q['target'] in o[:2])
    aT, aR = np.mean(hT), np.mean(hR); return (4250 * aT + 450 * aR) / 4700, aT, aR
K = [k for k, _ in members]
for pr in (0.0, 0.5, 1.0, 1.5):
    print(f'4-model mixture + {pr} * bigram prior: CV %.4f (T %.4f TR %.4f)' % evaluate(K, pr), flush=True)

# (2) TTT only on TR episodes, v1 best: compare TR accuracy with / without TTT
TTT = G['TTT']; predict_episode = G['predict_episode']
ck = torch.load('ckpt/kebersamaan_v1/best.pt', map_location='cpu', weights_only=False)
m = CipherLM(**ck['model_cfg']).cuda(); m.load_state_dict(ck['model']); m.eval(); del ck
tt = TTT(m); trs = [ep for ep in eps if ep['kind'] == 'TR']
for steps, lr in ((0, 0), (20, 1e-4), (40, 1e-4)):
    hit = []
    for i, ep in enumerate(trs):
        tt.reset()
        if steps: tt.adapt(ep['support'], steps, lr, 8, 42 * 100003 + i, max_rows=None)
        res = predict_episode(m, ep, beam=8, modes='AB', beam_A=4, wA=4.0)
        for q in ep['queries']:
            p = top2(res.get(q['qid'], []), q['input'], ep['support']); hit.append(q['target'] in p)
    tt.reset(); print(f'TR-sim (v1 best) TTT steps={steps} lr={lr}: acc {np.mean(hit):.4f} (n={len(hit)})', flush=True)
