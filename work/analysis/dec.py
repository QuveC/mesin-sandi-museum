"""Extra decoders for analysis: mode A (full-sentence FULL format), multi-model / multi-perm aggregation."""
import math, numpy as np, torch, torch.nn.functional as F
from collections import defaultdict
from slim import G
Seq, add_in, add_out = G['Seq'], G['add_in'], G['add_out']
SOS, T_SPEC, GT, T_GT, CHARS, C0 = G['SOS'], G['T_SPEC'], G['GT'], G['T_GT'], G['CHARS'], G['C0']
OUT_TOKENS, BAR_IDX, _pad, DEVICE = G['OUT_TOKENS'], G['BAR_IDX'], G['_pad'], 'cuda'
encode_query_prefix, encode_support_prefix, beam_last_word, _dev, amp_ctx = (G['encode_query_prefix'], G['encode_support_prefix'],
    G['beam_last_word'], G['_dev'], G['amp_ctx'])

def _full_rows(I, done, cur):
    s = Seq(); s.add(SOS, T_SPEC, 0, 0)
    for k, o in enumerate(done):
        add_in(s, I[k], k); s.add(GT, T_GT, k + 1, len(I[k])); add_out(s, o, k, tgt=False)
    j = len(done); add_in(s, I[j], j); s.add(GT, T_GT, j + 1, len(I[j])); add_out(s, cur, j, tgt=False, close=False)
    return s.tok, s.typ, s.widx, s.cpos

@torch.no_grad()
def beam_full(model, kvs, queries, beam=4, max_word=20):
    Q = len(queries); out_tok = torch.tensor(OUT_TOKENS, device=DEVICE)
    hyps = [[((), '', 0.0)] for _ in range(Q)]; finished = [[] for _ in range(Q)]
    while any(hyps):
        batch = [(qi, d, c, sc) for qi in range(Q) for d, c, sc in hyps[qi]]
        rows = [_full_rows(queries[qi], d, c) for qi, d, c, sc in batch]
        (tk, ty, wi, cp), lens = _pad(rows)
        logits = model.forward_cont(kvs, tk, ty, wi, cp)
        lp = F.log_softmax(logits[torch.arange(len(rows), device=DEVICE), lens - 1].float()[:, out_tok], -1)
        for n, (qi, d, c, sc) in enumerate(batch):
            if len(c) == 0: lp[n, BAR_IDX] = -1e9
            elif len(c) >= max_word: lp[n, :BAR_IDX] = -1e9
        tv, ti = lp.topk(beam, -1); tv, ti = tv.cpu().numpy(), ti.cpu().numpy()
        new = [[] for _ in range(Q)]
        for n, (qi, d, c, sc) in enumerate(batch):
            nq = len(queries[qi])
            for v, i in zip(tv[n], ti[n]):
                s = sc + float(v)
                if s < -1e8: continue
                if i == BAR_IDX:
                    (finished[qi] if len(d) + 1 == nq else None) is not None and finished[qi].append((d + (c,), s))
                    if len(d) + 1 != nq: new[qi].append((d + (c,), '', s))
                else:
                    new[qi].append((d, c + CHARS[int(OUT_TOKENS[i]) - C0], s))
        for qi in range(Q):
            cand = sorted(new[qi], key=lambda x: -x[2])[:beam]; fin = sorted(finished[qi], key=lambda x: -x[1])
            if len(fin) >= beam and cand and cand[0][2] < fin[beam - 1][1]: cand = []
            hyps[qi] = cand
    res = []
    for qi in range(Q):
        agg = defaultdict(float)
        for d, s in finished[qi]: agg[d[-1]] += math.exp(s)
        res.append(sorted(((w, math.log(p)) for w, p in agg.items()), key=lambda x: -x[1]))
    return res

beam_full_nb = G['beam_full']   # notebook version (handles the sentence-level feature array)

@torch.no_grad()
def episode_dists(model, ep, beam=4, perms=(None,), modes='B'):
    """Returns list over (perm, mode) of {qid: {word: prob}}."""
    sup = ep['support']; out = []
    qps = [encode_query_prefix(q['input']) for q in ep['queries']]; qin = [q['input'] for q in ep['queries']]
    for order in perms:
        order = order if order is not None else list(range(len(sup)))
        with amp_ctx():
            kvs = model.prefix_kv(*_dev(encode_support_prefix([sup[i] for i in order])))
            for md in modes:
                res = beam_last_word(model, kvs, qps, beam=beam) if md == 'B' else beam_full_nb(model, kvs, qin, beam=beam)
                out.append({q['qid']: {w: math.exp(s) for w, s in r} for q, r in zip(ep['queries'], res)})
    return out

def combine(dlist, how='mean'):
    keys = set().union(*[d.keys() for d in dlist]); res = {}
    for k in keys:
        acc = defaultdict(float)
        for d in dlist:
            for w, p in d.get(k, {}).items():
                acc[w] += p / len(dlist)
        res[k] = sorted(acc.items(), key=lambda x: -x[1])
    return res
