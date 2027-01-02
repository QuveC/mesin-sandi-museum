"""TTT on top of A+B decoding (best.pt). Fast non-deterministic TTT for tuning only."""
import sys, os, time, pickle, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from slim import G
from dec import episode_dists, combine
score, top2, CipherLM, TTT = G['score'], G['top2'], G['CipherLM'], G['TTT']
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 120
configs = [tuple(map(float, c.split(':'))) for c in (sys.argv[2] if len(sys.argv) > 2 else '0:0,20:1e-4').split(',')]
eps = G['val_episodes'](400, NT, NT)
ck = torch.load('ckpt/kebersamaan_v1/best.pt', map_location='cuda', weights_only=False)
m = CipherLM(**ck['model_cfg']).cuda(); m.load_state_dict(ck['model']); m.eval()
ttt = TTT(m)
def ev(name, D):
    preds = {q['qid']: top2(D.get(q['qid'], []), q['input'], ep['support']) for ep in eps for q in ep['queries']}
    r, _ = score(preds, eps); print(f"{name:34s} T {r['acc_T']:.4f} TR {r['acc_TR']:.4f} CV {r['cv']:.4f}", flush=True)
for steps, lr in configs:
    steps = int(steps); t0 = time.time(); DA, DB, DAB = {}, {}, {}
    for i, ep in enumerate(eps):
        ttt.reset()
        if steps:
            ttt.adapt(ep['support'], steps, lr, 8, 42 * 100003 + i, micro=8, max_rows=7)
        d = episode_dists(m, ep, beam=8, modes='B') + episode_dists(m, ep, beam=4, modes='A')
        DB.update(combine(d[:1])); DA.update(combine(d[1:])); DAB.update(combine(d))
    spm = (time.time() - t0) / len(eps)
    ev(f'ttt{steps} lr{lr:g} B8', DB); ev(f'ttt{steps} lr{lr:g} A4', DA); ev(f'ttt{steps} lr{lr:g} A4+B8  ({spm:.2f}s/m)', DAB)
