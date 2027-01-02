"""TTT on top of A+B (v1 best.pt), progress printed; compares per machine with the no-TTT baseline (a3 store)."""
import sys, os, time, pickle, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from slim import G
from dec import episode_dists, combine
score, top2, CipherLM, TTT = G['score'], G['top2'], G['CipherLM'], G['TTT']
NT, steps, lr, micro = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
eps = G['val_episodes'](400, NT, NT)
st = pickle.load(open('analysis/a3_store.pkl', 'rb'))
ck = torch.load('ckpt/kebersamaan_v1/best.pt', map_location='cuda', weights_only=False)
m = CipherLM(**ck['model_cfg']).cuda(); m.load_state_dict(ck['model']); m.eval(); ttt = TTT(m)
def ev(name, D, E):
    preds = {q['qid']: top2(D.get(q['qid'], []), q['input'], ep['support']) for ep in E for q in ep['queries']}
    r, _ = score(preds, E); return f"{name} T {r['acc_T']:.4f} TR {r['acc_TR']:.4f} CV {r['cv']:.4f}"
D0, D1 = {}, {}; t0 = time.time(); done = []
order = [e for pair in zip(eps[:NT], eps[NT:]) for e in pair]   # interleave T / TR so partial results are balanced
for i, ep in enumerate(order):
    ttt.reset(); ttt.adapt(ep['support'], steps, lr, 8, 42 * 100003 + i, micro=micro, max_rows=7)
    d = episode_dists(m, ep, beam=8, modes='B') + episode_dists(m, ep, beam=4, modes='A')
    D1.update(combine(d)); D0.update(combine([st[ep['task_id']]['A4'][0], st[ep['task_id']]['B8'][0]])); done.append(ep)
    if (i + 1) % 20 == 0 or i + 1 == len(order):
        print(f'[{i+1}/{len(order)} {(time.time()-t0)/(i+1):.1f}s/m] ' + ev('noTTT', D0, done) + ' || ' + ev(f'TTT{steps}@{lr:g}', D1, done), flush=True)
