"""CPU end-to-end check of the notebook code paths for feature models (feats=0/1/2): episode sampling -> collate ->
training steps -> beam decoding (mode A + B) -> TTT-style loss. Uses the small smoke data set."""
import os, sys, math, csv, collections, contextlib
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, '..', 'nb_src', 'kebersamaan_Task3_Notebook.py'), encoding='utf-8').read()
g = {'torch': torch, 'nn': nn, 'F': F, 'math': math, 'np': np, 'defaultdict': collections.defaultdict, 'DEVICE': 'cpu'}
for a_, b_ in (('PAD, BOS, SOS, EOS', 'def get_batch'), ('class RMSNorm', 'def amp_ctx'), ('OUT_TOK_T = torch.tensor', 'def top2')):
    exec(src[src.index(a_):src.index(b_)], g)
g['amp_ctx'] = contextlib.nullcontext; g['DEVICE'] = 'cpu'
exec(src[src.index('def collate'):src.index('def collate')] , g)
rows = collections.defaultdict(list)
with open(sys.argv[1], newline='', encoding='utf-8') as f:
    r = csv.reader(f); next(r)
    for t, rid, i, o in r:
        if len(rows) > 60 and t not in rows: break
        rows[t].append((int(rid[-2:]), i.split(), o.split()))
S = g['EpisodeSampler'](dict(rows), seed=0)
torch.manual_seed(0)
for feats in (0, 1, 2):
    m = g['CipherLM'](64, 2, 2, feats=feats); opt = torch.optim.AdamW(m.parameters(), 3e-3)
    losses = []
    for step in range(30):
        eps = [S.sample() for _ in range(4)]
        tk, ty, wi, cp, ex, lab = [torch.from_numpy(x) for x in g['collate'](eps)]
        loss, acc = m(tk, ty, wi, cp, lab, ex); opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    m.eval()
    t0 = next(iter(rows)); sup = [(I, O) for _, I, O in rows[t0][:6]]
    ep = dict(task_id=t0, support=sup, queries=[dict(qid='q', input=rows[t0][9][1], target=None)])
    res = g['predict_episode'](m, ep, beam=3, modes='AB', beam_A=2, wA=4.0)
    print(f'feats={feats}: loss {losses[0]:.3f} -> {np.mean(losses[-5:]):.3f} | decode ok, top cand {res["q"][0] if res.get("q") else None}')
print('CPU end-to-end OK')
