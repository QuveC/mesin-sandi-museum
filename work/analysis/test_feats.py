"""Consistency tests for the sentence-level position features (run with KB_SMOKE=1 TASK3_DATA_DIR=<small data>)."""
import os, sys, random
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'nb_src', 'kebersamaan_Task3_Notebook.py')
src = open(SRC, encoding='utf-8').read()
src = src[:src.index('# ## 8. Training')]
a = src.index('# ### Plot EDA ringkas'); b = src.index('# ## 3. Metrik'); src = src[:a] + src[b:]
G = {'__name__': 'test'}
os.chdir(os.path.join(HERE, '..', 'nb_src'))
exec(compile(src, SRC, 'exec'), G)
M = G['M']; encode_full, encode_query, encode_query_prefix, _full_rows = G['encode_full'], G['encode_query'], G['encode_query_prefix'], G['_full_rows']
query_out_ext, _ext, UNK_OPOS, UNK_LC = G['query_out_ext'], G['_ext'], G['UNK_OPOS'], G['UNK_LC']
random.seed(0); ids = random.sample(sorted(M), 200); nfail = 0
for t in ids:
    for I, O in M[t]:
        f = encode_full(I, O)
        ra = _full_rows(I, O[:-1], O[-1])           # mode A row: everything up to the last output char (unclosed)
        L = len(ra[0])
        for k, name in enumerate(('tok', 'typ', 'widx', 'cpos', 'ext')):
            if list(getattr(f, name)[:L]) != list(ra[k]):
                nfail += 1; print('MODE A MISMATCH', t, name); break
        q = encode_query(I, O[-1]); p = encode_query_prefix(I)
        gen_ext = [query_out_ext(I)] * len(O[-1])
        if list(q.ext[:len(p.ext) + len(O[-1])]) != list(p.ext) + gen_ext:
            nfail += 1; print('MODE B MISMATCH', t)
        # spot checks of the feature values
        e = f.ext; tok = f.tok
        ipos = [(x >> 12) & 255 for x in e]; opos = [(x >> 4) & 255 for x in e]; lc = [x & 15 for x in e]
        vc = [(x >> 20) & 63 for x in e]; cc = [(x >> 26) & 63 for x in e]; rp = [(x >> 32) & 31 for x in e]
        ins = [i for i, ty in enumerate(f.typ) if ty == G['T_IN']]; outs = [i for i, ty in enumerate(f.typ) if ty == G['T_OUT']]
        assert [ipos[i] for i in ins] == [min(k, 255) for k in range(len(ins))], 'ipos of input chars must count 0,1,2,..'
        assert [opos[i] for i in outs] == [min(k, 255) for k in range(len(outs))], 'opos of output chars must count 0,1,2,..'
        s_in = ''.join(I); assert [lc[i] for i in ins] == [min(s_in[:k].count(ch), 15) for k, ch in enumerate(s_in)]
        s_out = ''.join(O); VW = set('aeiou')
        assert [vc[i] for i in ins] == [min(sum(x in VW for x in s_in[:k]), 63) for k in range(len(s_in))], 'vcnt in'
        assert [cc[i] for i in ins] == [min(sum(x not in VW for x in s_in[:k]), 63) for k in range(len(s_in))], 'ccnt in'
        assert [vc[i] for i in outs] == [min(sum(x in VW for x in s_out[:k]), 63) for k in range(len(s_out))], 'vcnt out'
        assert [rp[i] for i in ins] == [min(len(w) - 1 - k, 31) for w in I for k in range(len(w))], 'rpos'
print('encoding consistency:', 'OK' if nfail == 0 else f'{nfail} FAILURES')

# KV-cache path == full forward for a feature model and a plain model
CipherLM, _dev, encode_support_prefix, amp_ctx = G['CipherLM'], G['_dev'], G['encode_support_prefix'], G['amp_ctx']
torch.manual_seed(0)
for feats in (False, True):
    m = CipherLM(64, 2, 2, feats=feats).cuda().eval()
    t = ids[0]; rows = M[t]; sup = [(I, O) for I, O in rows[:5]]; I, O = rows[6]
    pre = encode_support_prefix(sup); full = G['Seq'](); full.extend(pre)
    q = encode_query(I, O[-1]); full.extend(q)
    arr = [torch.from_numpy(a[None]).cuda() for a in full.arrays()[:5]]
    with torch.no_grad():
        x = m.embed(*arr); L = x.shape[1]
        for blk in m.blocks: x = blk(x, m.cos[:L], m.sin[:L])
        logits_full = m.head(m.norm(x))[0, len(pre.tok):]
        kvs = m.prefix_kv(*_dev(pre))
        qa = [torch.from_numpy(a[None]).cuda() for a in q.arrays()[:5]]
        logits_kv = m.forward_cont(kvs, *qa)[0]
    print(f'feats={feats}: max |full - kv| = {float((logits_full - logits_kv).abs().max()):.2e}',
          '| param count', sum(p.numel() for p in m.parameters()))
# a feature model must react to ext, a plain model must not
m = CipherLM(64, 2, 2, feats=True).cuda().eval(); arr = [torch.from_numpy(a[None]).cuda() for a in encode_full(I, O).arrays()[:5]]
with torch.no_grad():
    d = (m.embed(*arr) - m.embed(*arr[:4], torch.zeros_like(arr[4]))).abs().max()
print('feature embedding active:', float(d) > 0)
