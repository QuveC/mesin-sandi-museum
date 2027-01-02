"""Test-time training (TTT): per machine, briefly fine-tune a copy of the trained weights on
leave-one-out episodes built ONLY from that machine's support rows, then predict its queries.
Weights are restored to the saved checkpoint before the next machine. Fully automatic,
seeded per machine (seed + episode index), identical procedure for every machine.

Reference idea: Akyürek et al. 2024, "The Surprising Effectiveness of Test-Time Training
for Abstract Reasoning" (arXiv:2411.07279); Sun et al. 2020 (TTT).
"""
import time

import numpy as np
import torch

from . import tok as T, decode


def loo_episodes(support, rng, n, max_queries=2, max_rows=None):
    """n training sequences from support rows only: random order, last 1-2 rows in QUERY format
    (preferring rows whose last word is unseen in the other rows, as in the test design);
    all rows before them in FULL format (loss on every output word)."""
    eps = []
    S = len(support)
    for _ in range(n):
        perm = list(rng.permutation(S))
        if max_rows and S > max_rows:  # long supports (TR: 13 rows): random subset of rows -> shorter episode
            perm = perm[:max_rows]
        nq = rng.randint(1, max_queries + 1)
        sup_i, q_i = perm[:-nq], perm[-nq:]
        sw = set(w for k in sup_i for w in support[k][0])
        q_i = [k for k in q_i if support[k][0][-1] not in sw] or q_i[:1]
        parts = [T.Seq()]
        parts[0].add(T.BOS, T.T_SPEC, 0, 0)
        for k in sup_i:
            parts.append(T.encode_full(*support[k], tgt=True))
        for k in q_i:
            I, O = support[k]
            parts.append(T.encode_query(I, O[-1], tgt=True))
        s = T.Seq()
        for p in parts:
            s.extend(p)
        tok, typ, widx, cpos, tgt = s.arrays()
        eps.append((tok, typ, widx, cpos, tgt, np.ones(len(tok), np.float32)))
    return eps


class TTT:
    def __init__(self, model, device='cuda', amp_dtype=None):
        self.model = model
        self.device = device
        self.amp_dtype = amp_dtype
        self.base = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def reset(self):
        self.model.load_state_dict(self.base)

    def adapt(self, support, steps=30, lr=1e-4, batch=8, seed=0, wd=0.0, micro=1, max_rows=None):
        """Deterministic: MATH attention backward + fixed-order micro-batch gradient accumulation."""
        from torch.nn.attention import sdpa_kernel, SDPBackend
        if steps <= 0:
            return
        rng = np.random.RandomState(seed)
        torch.manual_seed(seed)
        m = self.model
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=wd)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024.0) if self.amp_dtype == torch.float16 else None
        for st in range(steps):
            eps = loo_episodes(support, rng, batch, max_rows=max_rows)
            chunks = [T.collate(eps[i:i + micro]) for i in range(0, len(eps), micro)]
            n_tot = sum(int((c[4] >= 0).sum()) for c in chunks)
            for g in opt.param_groups:  # short linear warmup then constant
                g['lr'] = lr * min(1.0, (st + 1) / max(1, steps // 5))
            opt.zero_grad(set_to_none=True)
            for c in chunks:
                tk, ty, wi, cp, lab, lw = [torch.from_numpy(x).to(self.device) for x in c]
                w = int((c[4] >= 0).sum()) / n_tot
                with decode.autocast_ctx(self.device, self.amp_dtype), sdpa_kernel(SDPBackend.MATH):
                    loss, _ = m(tk, ty, wi, cp, lab, lw)
                    (scaler.scale(loss * w) if scaler else loss * w).backward()
            if scaler:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
        m.eval()

    def predict_episodes(self, episodes, steps=30, lr=1e-4, batch=8, beam=4, n_perm=1, mode='B', seed=0,
                         progress=False, return_cands=False, max_rows=None):
        preds, cands, times = {}, {}, []
        it = enumerate(episodes)
        if progress:
            from tqdm.auto import tqdm
            it = tqdm(it, total=len(episodes), mininterval=15)
        for i, ep in it:
            t0 = time.time()
            self.reset()
            self.adapt(ep['support'], steps=steps, lr=lr, batch=batch, seed=seed * 100003 + i, max_rows=max_rows)
            c = decode.predict_episode(self.model, ep, beam=beam, n_perm=n_perm,
                                       rng=np.random.RandomState(seed * 7919 + i), device=self.device,
                                       amp_dtype=self.amp_dtype, mode=mode)
            for q in ep['queries']:
                cq = c.get(q['qid'], [])
                preds[q['qid']] = decode.top2(cq, q['input'], ep['support'])
                if return_cands:
                    cands[q['qid']] = cq[:10]
            times.append(time.time() - t0)
        self.reset()
        self.sec_per_episode = float(np.mean(times)) if times else 0.0
        return (preds, cands) if return_cands else preds
