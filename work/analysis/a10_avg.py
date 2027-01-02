"""Weight averaging of best.pt and last.pt of the same run (SWA-like) as an extra / replacement ensemble member."""
import sys, os, time, pickle, collections
import torch
sys.path.insert(0, os.path.dirname(__file__))
from slim import G
from dec import episode_dists
CipherLM, top2, score = G['CipherLM'], G['top2'], G['score']
eps = G['val_episodes'](400, 200, 200)
st = pickle.load(open('analysis/a9_store.pkl', 'rb'))
a = torch.load('ckpt/kebersamaan_v1/best.pt', map_location='cpu', weights_only=False)
b = torch.load('ckpt/kebersamaan_v1/last.pt', map_location='cpu', weights_only=False)
sd = {k: (a['model'][k].float() + b['model'][k].float()) / 2 for k in a['model']}
m = CipherLM(**a['model_cfg']).cuda(); m.load_state_dict(sd); m.eval(); del a, b
t0 = time.time()
for i, ep in enumerate(eps):
    st[ep['task_id']]['AVG_A4'] = episode_dists(m, ep, beam=4, modes='A')
    st[ep['task_id']]['AVG_B8'] = episode_dists(m, ep, beam=8, modes='B')
    if (i + 1) % 100 == 0:
        print(i + 1, f'{(time.time() - t0) / (i + 1):.2f}s/ep', flush=True)
pickle.dump(st, open('analysis/a10_store.pkl', 'wb'))

def ev(name, sel, t=1.0):
    preds = {}
    for ep in eps:
        parts = sel(st[ep['task_id']])
        for q in ep['queries']:
            acc = collections.defaultdict(float)
            for d, w in parts:
                for x, p in d.get(q['qid'], {}).items(): acc[x] += w * p ** t
            preds[q['qid']] = top2(sorted(acc.items(), key=lambda x: -x[1]), q['input'], ep['support'])
    r, _ = score(preds, eps); print(f"{name:44s} T {r['acc_T']:.4f} TR {r['acc_TR']:.4f} CV {r['cv']:.4f}", flush=True)
w = 2
ev('v1 best  A4+B8', lambda e: [(e['A4'][0], w), (e['B8'][0], 1)])
ev('v1 last  A4+B8', lambda e: [(e['L_A4'][0], w), (e['L_B8'][0], 1)])
ev('v1 avg(best,last)  A4+B8', lambda e: [(e['AVG_A4'][0], w), (e['AVG_B8'][0], 1)])
ev('v1 best+last', lambda e: [(e['A4'][0], w), (e['B8'][0], 1), (e['L_A4'][0], w), (e['L_B8'][0], 1)])
ev('v1 best+last+avg', lambda e: [(e['A4'][0], w), (e['B8'][0], 1), (e['L_A4'][0], w), (e['L_B8'][0], 1),
                                  (e['AVG_A4'][0], w), (e['AVG_B8'][0], 1)])
