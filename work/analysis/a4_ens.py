import sys, os, time, pickle, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from nbdefs import G
from dec import episode_dists, combine
score, top2, CipherLM = G['score'], G['top2'], G['CipherLM']
eps = G['val_episodes'](400, 200, 200)
def ev(name, D):
    preds = {q['qid']: top2(D.get(q['qid'], []), q['input'], ep['support']) for ep in eps for q in ep['queries']}
    r, _ = score(preds, eps); print(f"{name:34s} T {r['acc_T']:.4f} TR {r['acc_TR']:.4f} CV {r['cv']:.4f}", flush=True)
store = pickle.load(open('analysis/a3_store.pkl', 'rb'))
# 1) more A permutations with best.pt
ck = torch.load('ckpt/kebersamaan_v1/best.pt', map_location='cuda', weights_only=False)
m = CipherLM(**ck['model_cfg']).cuda(); m.load_state_dict(ck['model']); m.eval()
rng = np.random.RandomState(0); t0 = time.time()
for ep in eps:
    S = len(ep['support']); perms = [None] + [list(rng.permutation(S)) for _ in range(3)]
    store[ep['task_id']]['A4p'] = episode_dists(m, ep, beam=4, perms=perms[1:], modes='A')
print(f'A perms {time.time()-t0:.0f}s', flush=True)
# 2) last.pt: A4 + B8, perm0 and perms
ck = torch.load('ckpt/kebersamaan_v1/last.pt', map_location='cuda', weights_only=False)
m.load_state_dict(ck['model']); m.eval(); rng = np.random.RandomState(0); t0 = time.time()
for ep in eps:
    S = len(ep['support']); perms = [None] + [list(rng.permutation(S)) for _ in range(3)]
    store[ep['task_id']]['L_B8'] = episode_dists(m, ep, beam=8, perms=perms[:2], modes='B')
    store[ep['task_id']]['L_A4'] = episode_dists(m, ep, beam=4, perms=perms[:2], modes='A')
print(f'last.pt {time.time()-t0:.0f}s', flush=True)
pickle.dump(store, open('analysis/a4_store.pkl', 'wb'))
def agg(sel):
    D = {}
    for e in store.values(): D.update(combine(sel(e)))
    return D
ev('best: A4 perm0..3', agg(lambda e: [e['A4'][0]] + e['A4p']))
ev('best: A4 x4 + B8 x4', agg(lambda e: [e['A4'][0]] + e['A4p'] + e['B8']))
ev('best: A4 x2 + B8 x2', agg(lambda e: [e['A4'][0], e['A4p'][0]] + e['B8'][:2]))
ev('last: A4 + B8 perm0', agg(lambda e: [e['L_A4'][0], e['L_B8'][0]]))
ev('best+last: A+B perm0', agg(lambda e: [e['A4'][0], e['B8'][0], e['L_A4'][0], e['L_B8'][0]]))
ev('best+last: A+B perm0,1', agg(lambda e: [e['A4'][0], e['A4p'][0], e['B8'][0], e['B8'][1]] + e['L_A4'] + e['L_B8']))
ev('best x4 + last x2 (A+B)', agg(lambda e: [e['A4'][0]] + e['A4p'] + e['B8'] + e['L_A4'] * 2 + e['L_B8'] * 2))
