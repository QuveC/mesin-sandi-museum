"""Inference: beam search over the last word's cipher (QUERY format, "mode B"),
self-consistency over support permutations, top-2 extraction with safe fallbacks.

Everything is generic and identical for every machine (no task-specific rules).
"""
import math
from collections import defaultdict
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from . import tok as T
from .baselines import charsub_predict

OUT_TOK = torch.tensor(T.OUT_TOKENS)
BAR_IDX = len(T.OUT_TOKENS) - 1  # index of BAR inside OUT_TOKENS


def _to_dev(seq: T.Seq, device):
    a = seq.arrays()
    return [torch.from_numpy(x[None]).to(device) for x in a[:4]]


def _pad_batch(rows, device):
    """rows: list of (tok, typ, widx, cpos) python lists -> padded tensors + lengths."""
    L = max(len(r[0]) for r in rows)
    N = len(rows)
    out = [np.zeros((N, L), np.int64) for _ in range(4)]
    lens = np.zeros(N, np.int64)
    for n, r in enumerate(rows):
        m = len(r[0])
        lens[n] = m
        for k in range(4):
            out[k][n, :m] = r[k]
    return [torch.from_numpy(x).to(device) for x in out], torch.from_numpy(lens).to(device)


@torch.no_grad()
def beam_last_word(model, kvs, qprefixes, beam=4, max_len=24, device='cuda'):
    """Beam search for the cipher of the last word of each query (all share the prefix kvs).

    qprefixes: list of tok.Seq ending with '>' (QUERY format).
    Returns per query: list of (word, logprob) sorted desc (unique words).
    """
    Q = len(qprefixes)
    out_tok = OUT_TOK.to(device)
    hyps = [[((), 0.0)] for _ in range(Q)]
    finished = [[] for _ in range(Q)]
    for step in range(max_len + 1):
        batch = [(qi, g, sc) for qi in range(Q) for g, sc in hyps[qi]]
        if not batch:
            break
        rows = []
        for qi, g, sc in batch:
            b = qprefixes[qi]
            j = b.widx[-1]
            n = len(g)
            rows.append((b.tok + list(g), b.typ + [T.T_OUT] * n, b.widx + [j] * n,
                         b.cpos + [min(i, T.MAX_CPOS) for i in range(n)]))
        (tk, ty, wi, cp), lens = _pad_batch(rows, device)
        logits = model.forward_cont(kvs, tk, ty, wi, cp)
        last = logits[torch.arange(len(rows), device=device), lens - 1]
        lp = F.log_softmax(last.float()[:, out_tok], dim=-1)
        if step == 0:
            lp[:, BAR_IDX] = -1e9  # no empty word
        if step == max_len:
            lp[:, :BAR_IDX] = -1e9  # force close
        k = min(beam, lp.shape[1])
        tv, ti = lp.topk(k, dim=-1)
        tv, ti = tv.cpu().numpy(), ti.cpu().numpy()
        new = [[] for _ in range(Q)]
        for n, (qi, g, sc) in enumerate(batch):
            for v, i in zip(tv[n], ti[n]):
                s = sc + float(v)
                if i == BAR_IDX:
                    if g:
                        finished[qi].append((g, s))
                else:
                    new[qi].append((g + (int(T.OUT_TOKENS[i]),), s))
        for qi in range(Q):
            cand = sorted(new[qi], key=lambda x: -x[1])[:beam]
            fin = sorted(finished[qi], key=lambda x: -x[1])
            if len(fin) >= beam and cand and cand[0][1] < fin[beam - 1][1]:
                cand = []
            hyps[qi] = cand
    res = []
    for qi in range(Q):
        best = {}
        for g, s in finished[qi]:
            w = ''.join(T.ITOS[t] for t in g)
            best[w] = max(best.get(w, -1e18), s)
        res.append(sorted(best.items(), key=lambda x: -x[1]))
    return res


def _full_rows(I, done, cur):
    """Rebuild FULL-format query tokens: <s> w1 > o1 | ... wj > cur  (inputs forced)."""
    s = T.Seq()
    s.add(T.SOS, T.T_SPEC, 0, 0)
    for k, o in enumerate(done):
        T.add_word_in(s, I[k], k)
        s.add(T.GT, T.T_GT, k + 1, len(I[k]))
        T.add_word_out(s, o, k, tgt=False)
    j = len(done)
    T.add_word_in(s, I[j], j)
    s.add(T.GT, T.T_GT, j + 1, len(I[j]))
    T.add_word_out(s, cur, j, tgt=False, close=False)
    return s.tok, s.typ, s.widx, s.cpos


@torch.no_grad()
def beam_full(model, kvs, queries, beam=4, max_word=20, device='cuda'):
    """Mode A: decode every output word of the query (input words are forced), beam over the
    whole sentence; the probability of each distinct LAST word is marginalised over paths.

    queries: list of input word lists. Returns per query: list of (word, logprob) desc.
    """
    Q = len(queries)
    out_tok = OUT_TOK.to(device)
    hyps = [[((), '', 0.0)] for _ in range(Q)]  # (done words, current chars, score)
    finished = [[] for _ in range(Q)]
    while any(hyps):
        batch = [(qi, d, c, sc) for qi in range(Q) for d, c, sc in hyps[qi]]
        rows = [_full_rows(queries[qi], d, c) for qi, d, c, sc in batch]
        (tk, ty, wi, cp), lens = _pad_batch(rows, device)
        logits = model.forward_cont(kvs, tk, ty, wi, cp)
        last = logits[torch.arange(len(rows), device=device), lens - 1]
        lp = F.log_softmax(last.float()[:, out_tok], dim=-1)
        for n, (qi, d, c, sc) in enumerate(batch):
            if len(c) == 0:
                lp[n, BAR_IDX] = -1e9
            elif len(c) >= max_word:
                lp[n, :BAR_IDX] = -1e9
        k = min(beam, lp.shape[1])
        tv, ti = lp.topk(k, dim=-1)
        tv, ti = tv.cpu().numpy(), ti.cpu().numpy()
        new = [[] for _ in range(Q)]
        for n, (qi, d, c, sc) in enumerate(batch):
            nq = len(queries[qi])
            for v, i in zip(tv[n], ti[n]):
                s = sc + float(v)
                if s < -1e8:
                    continue
                if i == BAR_IDX:
                    if len(d) + 1 == nq:
                        finished[qi].append((d + (c,), s))
                    else:
                        new[qi].append((d + (c,), '', s))
                else:
                    new[qi].append((d, c + T.CHARS[int(T.OUT_TOKENS[i]) - T.C0], s))
        for qi in range(Q):
            cand = sorted(new[qi], key=lambda x: -x[2])[:beam]
            fin = sorted(finished[qi], key=lambda x: -x[1])
            if len(fin) >= beam and cand and cand[0][2] < fin[beam - 1][1]:
                cand = []
            hyps[qi] = cand
    res = []
    for qi in range(Q):
        agg = defaultdict(float)
        for d, s in finished[qi]:
            agg[d[-1]] += math.exp(s)
        res.append(sorted(((w, math.log(p)) for w, p in agg.items()), key=lambda x: -x[1]))
    return res


def autocast_ctx(device, amp_dtype):
    if amp_dtype is None or 'cuda' not in str(device):
        return nullcontext()
    return torch.autocast('cuda', dtype=amp_dtype)


@torch.no_grad()
def predict_episode(model, ep, beam=4, n_perm=1, rng=None, device='cuda', amp_dtype=None, max_len=24,
                    mode='B'):
    """Returns qid -> list of (word, mean probability) for one episode.

    mode 'B' = QUERY format (last word only), 'A' = FULL format (decode all words),
    'AB' = average of both distributions. Self-consistency: average over n_perm support orders.
    """
    sup = ep['support']
    agg = defaultdict(lambda: defaultdict(float))
    qps = [T.encode_query_prefix(q['input']) for q in ep['queries']]
    qin = [q['input'] for q in ep['queries']]
    modes = list(mode)
    for p in range(n_perm):
        order = list(range(len(sup))) if p == 0 else list(rng.permutation(len(sup)))
        sp = T.encode_support_prefix([sup[i] for i in order])
        with autocast_ctx(device, amp_dtype):
            kvs = model.prefix_kv(*_to_dev(sp, device))
            for md in modes:
                if md == 'B':
                    res = beam_last_word(model, kvs, qps, beam=beam, max_len=max_len, device=device)
                else:
                    res = beam_full(model, kvs, qin, beam=beam, device=device)
                for q, r in zip(ep['queries'], res):
                    for w, s in r:
                        agg[q['qid']][w] += math.exp(s) / (n_perm * len(modes))
    return {qid: sorted(d.items(), key=lambda x: -x[1]) for qid, d in agg.items()}


def top2(cands, query_words, support, ban_identity=True):
    """Pick 2 unique non-empty predictions. Train statistic: the target is never equal
    to the input word (0/153k), so identity candidates are pushed to the end."""
    w_in = query_words[-1]
    words = [w for w, _ in cands if w.strip()]
    if ban_identity:
        words = [w for w in words if w != w_in] + [w for w in words if w == w_in]
    fb = charsub_predict(support, query_words)
    for f in fb + [w_in]:
        if f not in words:
            words.append(f)
    p1 = words[0]
    p2 = next((w for w in words[1:] if w != p1), p1)
    return p1, p2


def predict_episodes(model, episodes, beam=4, n_perm=1, seed=0, device='cuda', amp_dtype=None,
                     return_cands=False, progress=False, mode='B'):
    model.eval()
    rng = np.random.RandomState(seed)
    preds, cands_all = {}, {}
    it = episodes
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(episodes, mininterval=10)
    for ep in it:
        c = predict_episode(model, ep, beam=beam, n_perm=n_perm, rng=rng, device=device, amp_dtype=amp_dtype,
                            mode=mode)
        for q in ep['queries']:
            cq = c.get(q['qid'], [])
            preds[q['qid']] = top2(cq, q['input'], ep['support'])
            if return_cands:
                cands_all[q['qid']] = cq[:10]
    return (preds, cands_all) if return_cands else preds
