"""Exact re-scoring of the candidate union (product of experts over models x support orders), holdout 400-599.
Candidates come from the stored beam outputs (a7_store: v1 best A8/B8 + v1 last A4/B8)."""
import sys, os, time, pickle, math, collections
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from slim import G
from dec import combine
score, top2, CipherLM = G['score'], G['top2'], G['CipherLM']
encode_query_prefix, encode_support_prefix, _dev, amp_ctx, _pad = (G['encode_query_prefix'], G['encode_support_prefix'],
                                                                   G['_dev'], G['amp_ctx'], G['_pad'])
C0, BAR, T_OUT, MAX_CPOS = G['C0'], G['BAR'], G['T_OUT'], G['MAX_CPOS']
OUT_T = torch.tensor(G['OUT_TOKENS'], device='cuda')
K = int(os.environ.get('K', 8)); NP = int(os.environ.get('NP', 4))
eps = G['val_episodes'](400, 200, 200)
st = pickle.load(open('analysis/a7_store.pkl', 'rb'))

def load(p):
    ck = torch.load(p, map_location='cpu', weights_only=False)
    m = CipherLM(**ck['model_cfg']).cuda(); m.load_state_dict(ck['model']); m.eval(); return m
paths = sys.argv[1:] or ['ckpt/kebersamaan_v1/best.pt', 'ckpt/kebersamaan_v1/last.pt']
models = [load(p) for p in paths]

@torch.no_grad()
def score_B(model, kvs, qps, cands):
    rows, meta = [], []
    for qi, (b, ws) in enumerate(zip(qps, cands)):
        j = b.widx[-1]
        for w in ws:
            g = [C0 + ord(c) - 97 for c in w]; n = len(g)
            rows.append((b.tok + g, b.typ + [T_OUT] * n, b.widx + [j] * n, b.cpos + [min(i, MAX_CPOS) for i in range(n)]))
            meta.append((qi, w, len(b.tok)))
    if not rows:
        return [{} for _ in qps]
    (tk, ty, wi, cp), lens = _pad(rows)
    lp = F.log_softmax(model.forward_cont(kvs, tk, ty, wi, cp).float()[:, :, OUT_T], -1)
    res = [{} for _ in qps]
    for n, (qi, w, L0) in enumerate(meta):
        tgt = [ord(c) - 97 for c in w] + [26]
        pos = torch.arange(L0 - 1, L0 - 1 + len(tgt), device='cuda')
        res[qi][w] = float(lp[n, pos, torch.tensor(tgt, device='cuda')].sum())
    return res

t0 = time.time()
R = {}   # qid -> {'agg': {w: p}, 'lp': {w: [lp per (model, order)]}}
for ei, ep in enumerate(eps):
    e = st[ep['task_id']]
    D = combine([e['A8'][0], e['B8'][0], e['L_A4'][0], e['L_B8'][0]])
    cands = [[w for w, _ in D.get(q['qid'], [])[:K]] for q in ep['queries']]
    qps = [encode_query_prefix(q['input']) for q in ep['queries']]
    rng = np.random.RandomState(ei); S = len(ep['support'])
    orders = [list(range(S))] + [list(rng.permutation(S)) for _ in range(NP - 1)]
    lps = collections.defaultdict(lambda: collections.defaultdict(list))
    for m in models:
        for od in orders:
            with amp_ctx():
                kvs = m.prefix_kv(*_dev(encode_support_prefix([ep['support'][i] for i in od])))
                res = score_B(m, kvs, qps, cands)
            for q, r in zip(ep['queries'], res):
                for w, v in r.items():
                    lps[q['qid']][w].append(v)
    for q in ep['queries']:
        R[q['qid']] = dict(agg=dict(D.get(q['qid'], [])), lp={w: v for w, v in lps[q['qid']].items()})
    if (ei + 1) % 100 == 0:
        print(f'{ei + 1} eps {(time.time() - t0) / (ei + 1):.2f}s/ep', flush=True)
pickle.dump(R, open('analysis/a8_rescore.pkl', 'wb'))

def ev(name, f):
    preds = {}
    for ep in eps:
        for q in ep['queries']:
            r = R[q['qid']]; c = sorted(((w, f(r, w)) for w in r['lp']), key=lambda x: -x[1])
            preds[q['qid']] = top2(c, q['input'], ep['support'])
    res, _ = score(preds, eps); print(f"{name:40s} T {res['acc_T']:.4f} TR {res['acc_TR']:.4f} CV {res['cv']:.4f}", flush=True)
nm = len(models)
ev('baseline agg (mean prob)', lambda r, w: r['agg'].get(w, 0))
ev('exact B, order0, mean lp', lambda r, w: np.mean(r['lp'][w][::NP]))
ev('exact B, all orders, mean lp', lambda r, w: np.mean(r['lp'][w]))
ev('exact B, all orders, mean prob', lambda r, w: np.mean(np.exp(r['lp'][w])))
for a in (0.5, 1.0, 2.0):
    ev(f'log agg + {a} * mean lp', lambda r, w, a=a: math.log(r['agg'].get(w, 1e-9)) + a * np.mean(r['lp'][w]))
    ev(f'agg + {a} * mean prob', lambda r, w, a=a: r['agg'].get(w, 0) + a * np.mean(np.exp(r['lp'][w])))
