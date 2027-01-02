import sys, os, time, torch
sys.path.insert(0, os.path.dirname(__file__))
from nbdefs import G
CipherLM, EpisodeSampler, collate, get_batch, TRAIN_ROWS, amp_ctx = G['CipherLM'], G['EpisodeSampler'], G['collate'], G['get_batch'], G['TRAIN_ROWS'], G['amp_ctx']
for L, drop in [(8, 0.0), (12, 0.1)]:
    for budget in (4000, 8000):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        m = CipherLM(512, L, 8, dropout=drop).cuda(); opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
        s = EpisodeSampler(TRAIN_ROWS, seed=1); peak = 0; t0 = time.time()
        for it in range(6):
            b = get_batch(s, budget)
            tk, ty, wi, cp, lab = [torch.from_numpy(x).cuda() for x in collate(b)]
            with torch.autocast('cuda', dtype=torch.float16):
                loss, _ = m(tk, ty, wi, cp, lab)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(f'L{L} drop{drop} budget {budget}: peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB, {(time.time()-t0)/6:.3f}s/step', flush=True)
        del m, opt
