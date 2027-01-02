import sys, os, time, pickle, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from slim import G
from dec import episode_dists, combine
score, top2, CipherLM = G['score'], G['top2'], G['CipherLM']
eps = G['val_episodes'](400, 200, 200)
st = pickle.load(open('analysis/a4_store.pkl', 'rb'))
ck = torch.load('ckpt/kebersamaan_v1/best.pt', map_location='cuda', weights_only=False)
m = CipherLM(**ck['model_cfg']).cuda(); m.load_state_dict(ck['model']); m.eval()
def ev(name, sel):
    D = {}
    for ep in eps: D.update(combine(sel(st[ep['task_id']])))
    preds = {q['qid']: top2(D.get(q['qid'], []), q['input'], ep['support']) for ep in eps for q in ep['queries']}
    r, qd = score(preds, eps); print(f"{name:36s} T {r['acc_T']:.4f} TR {r['acc_TR']:.4f} CV {r['cv']:.4f}", flush=True); return qd
t0 = time.time()
for i, ep in enumerate(eps):
    st[ep['task_id']]['A8'] = episode_dists(m, ep, beam=8, modes='A')
    if (i + 1) % 100 == 0: print(f'{i+1} {(time.time()-t0)/(i+1):.2f}s/m', flush=True)
pickle.dump(st, open('analysis/a7_store.pkl', 'wb'))
ev('A4', lambda e: [e['A4'][0]]); ev('A8', lambda e: [e['A8'][0]])
ev('A4+B8', lambda e: [e['A4'][0], e['B8'][0]]); ev('A8+B8', lambda e: [e['A8'][0], e['B8'][0]])
ev('best A8+B8 + last A4+B8', lambda e: [e['A8'][0], e['B8'][0], e['L_A4'][0], e['L_B8'][0]])
ev('best (A4x4,A8,B8x4) + last x2', lambda e: [e['A4'][0]] + e['A4p'] + [e['A8'][0]] + e['B8'] + e['L_A4'] + e['L_B8'])
qd = ev('best+last A4+B8 perm0', lambda e: [e['A4'][0], e['B8'][0], e['L_A4'][0], e['L_B8'][0]])
print(qd.groupby(['kind', 'n_words']).hit.mean().unstack(0).round(3))
