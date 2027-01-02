"""A/B: single-model holdout CV (A4+B8, wA=4) of local runs, e.g. m9 (plain) vs f1 (+ sentence-level features)."""
import sys, os, time, pickle, collections
import torch
sys.path.insert(0, os.path.dirname(__file__))
from slim import G
from dec import episode_dists
CipherLM, top2, score = G['CipherLM'], G['top2'], G['score']
eps = G['val_episodes'](400, 200, 200)
st = pickle.load(open('analysis/a9_store.pkl', 'rb'))
names = sys.argv[1:]
for nm in names:
    key = 'X_' + nm.replace('/', '_')
    if key + '_A4' in st[eps[0]['task_id']]:
        continue
    ck = torch.load(f'ckpt/{nm}', map_location='cpu', weights_only=False)
    m = CipherLM(**ck['model_cfg']).cuda(); m.load_state_dict(ck['model']); m.eval(); del ck
    t0 = time.time()
    for i, ep in enumerate(eps):
        st[ep['task_id']][key + '_A4'] = episode_dists(m, ep, beam=4, modes='A')
        st[ep['task_id']][key + '_B8'] = episode_dists(m, ep, beam=8, modes='B')
    print(nm, f'{(time.time() - t0) / len(eps):.2f}s/ep', flush=True)
    del m; torch.cuda.empty_cache()
    pickle.dump(st, open('analysis/a9_store.pkl', 'wb'))
def ev(name, pairs, w=4):
    preds = {}
    for ep in eps:
        e = st[ep['task_id']]
        for q in ep['queries']:
            acc = collections.defaultdict(float)
            for ka, kb in pairs:
                for d, ww in ((e[ka][0], w), (e[kb][0], 1)):
                    for x, p in d.get(q['qid'], {}).items(): acc[x] += ww * p
            preds[q['qid']] = top2(sorted(acc.items(), key=lambda x: -x[1]), q['input'], ep['support'])
    r, _ = score(preds, eps); print(f"{name:50s} T {r['acc_T']:.4f} TR {r['acc_TR']:.4f} CV {r['cv']:.4f}", flush=True)
ev('ref: v1 best (6h Colab)', [('A4', 'B8')])
ev('ref: m2 best (12L, 6.5h Kaggle)', [('M2_A4', 'M2_B8')])
for nm in names:
    k = 'X_' + nm.replace('/', '_')
    ev(nm, [(k + '_A4', k + '_B8')])
if len(names) > 1:
    ks = ['X_' + nm.replace('/', '_') for nm in names]
    ev('ensemble of ' + ' + '.join(names), [(k + '_A4', k + '_B8') for k in ks])
