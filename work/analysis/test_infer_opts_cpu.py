"""CPU test of run_inference options: ttt_only='TR' (weights restored for T machines), prior_bigram, candidate cache."""
import os, sys, math, csv, json, time, collections, contextlib, tempfile
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, '..', 'nb_src', 'kebersamaan_Task3_Notebook.py'), encoding='utf-8').read()
g = {'torch': torch, 'nn': nn, 'F': F, 'math': math, 'np': np, 'defaultdict': collections.defaultdict, 'json': json, 'os': os,
     'time': time, 'sdpa_kernel': sdpa_kernel, 'SDPBackend': SDPBackend, 'SEED': 42, 'DEVICE': 'cpu', 'AMP': torch.bfloat16,
     'log': print}
for a_, b_ in (('PAD, BOS, SOS, EOS', 'def get_batch'), ('class RMSNorm', 'def amp_ctx'), ('OUT_TOK_T = torch.tensor', '# %% [markdown]\n# ## 8. Training')):
    seg = src[src.index(a_):src.index(b_)]
    exec(seg, g)
g['amp_ctx'] = contextlib.nullcontext; g['DEVICE'] = 'cpu'; g['charsub_predict'] = lambda sup, q: q[-1]
rows = collections.defaultdict(list)
with open(sys.argv[1], newline='', encoding='utf-8') as f:
    r = csv.reader(f); next(r)
    for t, rid, i, o in r:
        if len(rows) > 6 and t not in rows: break
        rows[t].append((i.split(), o.split()))
ts = list(rows)[:4]
eps = []
for k, t in enumerate(ts):
    rs = rows[t]; kind = 'TR' if k % 2 else 'T'
    sup = rs[:12] if kind == 'TR' else rs[:6]
    eps.append(dict(task_id=t, kind=kind, support=sup, queries=[dict(qid=f'{t}_q', input=rs[12][0], target=rs[12][1][-1])]))
torch.manual_seed(0); m = g['CipherLM'](64, 2, 2, feats=2).eval()
base = {k: v.clone() for k, v in m.state_dict().items()}
tmp = tempfile.mkdtemp(); cache = os.path.join(tmp, 'test_preds_x.json')
out = g['run_inference']([m], eps, beam=3, modes='AB', beam_A=2, wA=4.0, ttt_steps=2, ttt_lr=1e-3, ttt_batch=2,
                         ttt_only='TR', prior_bigram=1.0, cache_path=cache)
same = all(torch.equal(base[k], v) for k, v in m.state_dict().items())
print('predictions:', len(out), '| weights restored after run:', same)
print('cands cache exists:', os.path.exists(cache.replace('.json', '_cands.json')),
      '| entries:', len(json.load(open(cache.replace('.json', '_cands.json')))))
# T machines must give the same answer as a run without TTT (weights are the base weights for T machines)
out2 = g['run_inference']([m], [e for e in eps if e['kind'] == 'T'], beam=3, modes='AB', beam_A=2, wA=4.0, prior_bigram=1.0)
print('T predictions identical with/without TR-only TTT:', all(out[q] == out2[q] for q in out2))
print('bigram prior example:', g['bigram_prior']([(['ab'], ['xyz', 'yzq'])])('xyzq'))
Teps = [e for e in eps if e['kind'] == 'T']
a1 = g['run_inference']([m], Teps, beam=3, modes='AB', beam_A=2, wA=4.0, prior_bigram=1.0)
a2 = g['run_inference']([m], Teps, beam=3, modes='AB', beam_A=2, wA=4.0, prior_bigram=1.0)
print('determinism (same call twice):', a1 == a2)
for q in out2: print(q, 'with TR-TTT run:', out[q], '| plain run:', out2[q])
out3 = g['run_inference']([m], eps, beam=3, modes='AB', beam_A=2, wA=4.0, prior_bigram=1.0)
print('full eps list without TTT vs T-only list:', {q: out3[q] == out2[q] for q in out2})
