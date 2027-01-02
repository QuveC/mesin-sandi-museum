"""Local test inference with the notebook code: ensemble v1 best+last, modes A+B (no TTT) -> submission CSV."""
import sys, os, time, json, torch, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from nbdefs import G
src = open(os.path.join(os.path.dirname(__file__), '..', 'nb_src', 'kebersamaan_Task3_Notebook.py'), encoding='utf-8').read()
a = src.index('def make_bundle'); b = src.index('if not INFERENCE_ONLY:\n    BEST_PT = make_bundle')
exec(src[a:b], G)
torch.use_deterministic_algorithms(True, warn_only=True); G['seed_everything'](42)
models = []
for f in ('best.pt', 'last.pt'):
    ck = torch.load(f'ckpt/kebersamaan_v1/{f}', map_location='cuda', weights_only=False)
    m = G['CipherLM'](**ck['model_cfg']).cuda(); m.load_state_dict(ck['model']); m.eval(); models.append(m)
INFER = dict(modes='AB', beam=8, beam_A=4, n_perm=1, ttt_steps=0, ttt_lr=1e-4, ttt_batch=8, ttt_max_rows=7)
eps = G['test_episodes']()
t0 = time.time()
preds = G['run_inference'](models, eps, cache_path='submissions/local_v1ens_AB_cache.json', progress_every=100, **INFER)
print(f'done in {(time.time()-t0)/60:.1f} min', flush=True)
ss = G['sample_sub']
sub = pd.DataFrame({'row_id': ss.row_id}); sub['pred_1'] = [preds[r][0] for r in sub.row_id]; sub['pred_2'] = [preds[r][1] for r in sub.row_id]
assert len(sub) == 4700 and sub.row_id.is_unique and (sub.pred_1.str.strip() != '').all() and (sub.pred_2.str.strip() != '').all()
sub.to_csv('submissions/submission_local_v1ens_AB.csv', index=False)
print('SAVED submissions/submission_local_v1ens_AB.csv', flush=True)
