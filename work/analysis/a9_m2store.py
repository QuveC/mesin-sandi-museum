"""Candidates of m2 best/last (A4 + B8) on holdout 400-599 + TR-sim 400-599 -> measure the ensemble gain of a 2nd run."""
import sys, os, time, pickle, collections
import torch
sys.path.insert(0, os.path.dirname(__file__))
from slim import G
from dec import episode_dists
CipherLM, top2, score = G['CipherLM'], G['top2'], G['score']
eps = G['val_episodes'](400, 200, 200)
st = pickle.load(open('analysis/a7_store.pkl', 'rb'))
R = '../results_extract/work/ckpt/kebersamaan_m2'
for key, path in (('M2', f'{R}/best.pt'), ('M2L', f'{R}/last.pt')):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = CipherLM(**ck['model_cfg']).cuda(); m.load_state_dict(ck['model']); m.eval(); del ck
    t0 = time.time()
    for i, ep in enumerate(eps):
        st[ep['task_id']][key + '_A4'] = episode_dists(m, ep, beam=4, modes='A')
        st[ep['task_id']][key + '_B8'] = episode_dists(m, ep, beam=8, modes='B')
        if (i + 1) % 100 == 0:
            print(key, i + 1, f'{(time.time() - t0) / (i + 1):.2f}s/ep', flush=True)
    del m; torch.cuda.empty_cache()
    pickle.dump(st, open('analysis/a9_store.pkl', 'wb'))

def ev(name, sel, t=1.0):
    preds = {}
    for ep in eps:
        parts = sel(st[ep['task_id']])
        for q in ep['queries']:
            acc = collections.defaultdict(float)
            for d, w in parts:
                for x, p in d.get(q['qid'], {}).items(): acc[x] += w * p ** t
            preds[q['qid']] = top2(sorted(acc.items(), key=lambda x: -x[1]), q['input'], ep['support'])
    r, _ = score(preds, eps); print(f"{name:40s} T {r['acc_T']:.4f} TR {r['acc_TR']:.4f} CV {r['cv']:.4f}", flush=True)
for w in (1, 2, 4):
    ev(f'v1 b+l  wA={w}', lambda e: [(e['A4'][0], w), (e['B8'][0], 1), (e['L_A4'][0], w), (e['L_B8'][0], 1)])
    ev(f'm2 b+l  wA={w}', lambda e: [(e['M2_A4'][0], w), (e['M2_B8'][0], 1), (e['M2L_A4'][0], w), (e['M2L_B8'][0], 1)])
    ev(f'v1 b+l + m2 b+l  wA={w}', lambda e: [(e['A4'][0], w), (e['B8'][0], 1), (e['L_A4'][0], w), (e['L_B8'][0], 1),
                                              (e['M2_A4'][0], w), (e['M2_B8'][0], 1), (e['M2L_A4'][0], w), (e['M2L_B8'][0], 1)])
ev('v1 best only A4+B8', lambda e: [(e['A4'][0], 1), (e['B8'][0], 1)])
ev('m2 best only A4+B8', lambda e: [(e['M2_A4'][0], 1), (e['M2_B8'][0], 1)])
ev('v1 best + m2 best  wA=2', lambda e: [(e['A4'][0], 2), (e['B8'][0], 1), (e['M2_A4'][0], 2), (e['M2_B8'][0], 1)])
