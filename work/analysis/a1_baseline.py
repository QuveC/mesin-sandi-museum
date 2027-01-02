import sys, os, time, json, math, numpy as np, torch, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from nbdefs import G
from collections import defaultdict
run_inference, score, val_episodes, CipherLM = G['run_inference'], G['score'], G['val_episodes'], G['CipherLM']
predict_episode, top2 = G['predict_episode'], G['top2']
DEV = 'cuda'
def load(p):
    ck = torch.load(p, map_location=DEV, weights_only=False)
    m = CipherLM(**ck['model_cfg']).to(DEV); m.load_state_dict(ck['model']); m.eval(); return m
eps = val_episodes(400, 300, 300)
res = {}
cands = {}
for name, p in [('best', 'ckpt/kebersamaan_v1/best.pt'), ('last', 'ckpt/kebersamaan_v1/last.pt')]:
    m = load(p); t0 = time.time(); C = {}
    for i, ep in enumerate(eps):
        C.update(predict_episode(m, ep, beam=4))
    preds = {q['qid']: top2(C.get(q['qid'], []), q['input'], ep['support']) for ep in eps for q in ep['queries']}
    r, qd = score(preds, eps); print(name, r, f'{time.time()-t0:.0f}s', flush=True)
    cands[name] = C; del m; torch.cuda.empty_cache()
# ensemble: sum probabilities
E = {}
for k in cands['best']:
    d = defaultdict(float)
    for n in cands:
        for w, s in cands[n].get(k, []): d[w] += s / len(cands)
    E[k] = sorted(d.items(), key=lambda x: -x[1])
preds = {q['qid']: top2(E.get(q['qid'], []), q['input'], ep['support']) for ep in eps for q in ep['queries']}
r, qd = score(preds, eps); print('ensemble best+last', r)
import pickle; pickle.dump(dict(cands=cands), open('analysis/a1_cands.pkl', 'wb'))
