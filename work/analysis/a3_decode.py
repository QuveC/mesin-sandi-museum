import sys, os, time, pickle, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from nbdefs import G
from dec import episode_dists, combine
score, top2, CipherLM = G['score'], G['top2'], G['CipherLM']
eps = G['val_episodes'](400, 200, 200)
ck = torch.load('ckpt/kebersamaan_v1/best.pt', map_location='cuda', weights_only=False)
m = CipherLM(**ck['model_cfg']).cuda(); m.load_state_dict(ck['model']); m.eval()
def ev(name, D):
    preds = {q['qid']: top2(D.get(q['qid'], []), q['input'], ep['support']) for ep in eps for q in ep['queries']}
    r, _ = score(preds, eps); print(f"{name:28s} T {r['acc_T']:.4f} TR {r['acc_TR']:.4f} CV {r['cv']:.4f}", flush=True)
store = {}
t0 = time.time()
rng = np.random.RandomState(0)
for i, ep in enumerate(eps):
    S = len(ep['support'])
    perms = [None] + [list(rng.permutation(S)) for _ in range(3)]
    store[ep['task_id']] = dict(B8=episode_dists(m, ep, beam=8, perms=perms, modes='B'),
                                A4=episode_dists(m, ep, beam=4, perms=perms[:1], modes='A'))
print(f'decoded in {time.time()-t0:.0f}s')
pickle.dump(store, open('analysis/a3_store.pkl', 'wb'))
get = lambda key, idx: combine([d for e in store.values() for d in [e[key][j] for j in idx]] if False else [])
def agg(sel):
    D = {}
    for e in store.values():
        D.update(combine(sel(e)))
    return D
ev('B beam8 perm0', agg(lambda e: [e['B8'][0]]))
ev('B beam8 perm0..3 (mean)', agg(lambda e: e['B8']))
ev('A beam4', agg(lambda e: [e['A4'][0]]))
ev('A4 + B8 perm0', agg(lambda e: [e['A4'][0], e['B8'][0]]))
ev('A4 + B8 perm0..3', agg(lambda e: e['B8'] + [e['A4'][0]] * 4))
