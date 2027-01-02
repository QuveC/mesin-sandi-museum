# %% [markdown]
# # 03 — Inferensi, self-consistency, test-time training (TTT) → `submission.csv`
#
# 1. Memuat `best.pt` (tanpa melatih ulang).
# 2. Memilih pengaturan inferensi **berdasarkan CV** pada subset holdout yang **tidak** dipakai untuk memilih checkpoint
#    (mesin holdout 300+). Yang dibandingkan: mode B (prediksi kata terakhir), mode A (dekode seluruh kalimat), gabungan AB,
#    lebar beam, dan jumlah permutasi support (self-consistency).
# 3. TTT: untuk setiap mesin, salinan bobot di-fine-tune singkat pada episode leave-one-out yang dibentuk **hanya dari baris
#    support mesin itu**. Bobot dikembalikan ke `best.pt` sebelum mesin berikutnya. Seed per mesin tetap, prosedur identik
#    untuk semua mesin. Jumlah step dan LR dipilih dari kurva gain di CV, bukan dari LB.
# 4. Inferensi test → validasi format → `submissions/submission_<tanggal>_<tag>.csv` dan `WORK_DIR/submission.csv`.

# %%
import os, sys
try:
    from google.colab import drive  # type: ignore
    drive.mount('/content/drive')
    DATA_DIR = '/content/drive/MyDrive/task-3'
except ImportError:
    DATA_DIR = os.environ.get('TASK3_DATA_DIR') or next(
        p for p in [os.path.abspath(os.path.join(os.getcwd(), *(['..'] * k))) for k in range(5)]
        if os.path.exists(os.path.join(p, 'train.csv')))
WORK_DIR = f'{DATA_DIR}/work'
sys.path.insert(0, WORK_DIR)

import time, datetime, json
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from src import common, data, metric, decode, model as Mdl, ttt as TTTm, train as TRN

P = common.get_paths(DATA_DIR)
LOCAL = common.local_data_dir(P)
common.set_plot_dir(P['PLOT_DIR'])
save_plot, save_plot_data = common.save_plot, common.save_plot_data
common.seed_everything(42)
DEVICE = 'cuda'
AMP = TRN.pick_amp('auto')

EXP = 'e1'                     # which training run to use
QUICK = dict(nT=200, nTR=200)  # size of the CV subset used to choose settings
print(torch.cuda.get_device_name(0), AMP)

# %%
tr = data.load_csv(f'{LOCAL}/train.csv'); te = data.load_csv(f'{LOCAL}/test.csv')
ss = data.load_csv(f'{LOCAL}/sample_submission.csv')
M = data.train_machines(tr)
split = data.load_split(f"{P['SPLIT_DIR']}/split_v1.json")
fam = pd.read_csv(f"{P['SPLIT_DIR']}/families.csv")[['task_id', 'family']]

st = torch.load(f"{P['CKPT_DIR']}/{EXP}/best.pt", map_location=DEVICE, weights_only=False)
model = Mdl.CipherLM(**st['model_cfg']).to(DEVICE)
model.load_state_dict(st['model']); model.eval()
print(f"loaded {EXP}/best.pt: step {st['step']}, subset CV during training {st['best']:.4f}, params {model.n_params()/1e6:.1f}M")

def val_eps(start, nT, nTR, seed=0):
    ho = split['holdout'][start:start + nT]
    trs = dict(list(split['trsim'].items())[start:start + nTR])
    return data.build_val_T(M, ho, seed=seed) + data.build_val_TR(M, trs)

def evaluate(preds, eps):
    q = data.flat_queries(eps)
    r, qq = metric.score_predictions(q, preds)
    return r, qq

EPS_Q = val_eps(300, **QUICK)   # selection subset (disjoint from the training-time eval subset)

# %% [markdown]
# ## 1. Pengaturan decoding (tanpa TTT)

# %%
rows = []
for mode, beam, nperm in [('B', 4, 1), ('A', 4, 1), ('AB', 4, 1), ('B', 8, 1), ('AB', 4, 4)]:
    t0 = time.time()
    preds = decode.predict_episodes(model, EPS_Q, beam=beam, n_perm=nperm, mode=mode, device=DEVICE, amp_dtype=AMP)
    r, _ = evaluate(preds, EPS_Q)
    rows.append(dict(mode=mode, beam=beam, n_perm=nperm, cv_T=r['acc_T'], cv_TR=r['acc_TR'], cv=r['cv'],
                     acc1_T=r['acc1_T'], sec_per_machine=(time.time() - t0) / len(EPS_Q)))
    print(rows[-1])
dec = pd.DataFrame(rows); save_plot_data('03_decoding_settings', dec)
fig, ax = plt.subplots(figsize=(8, 3.5))
lab = [f"{r.mode} b{r.beam} p{r.n_perm}" for r in dec.itertuples()]
ax.bar(lab, dec.cv, color='C0'); ax.set_ylabel('CV Acc@2'); ax.set_title('decoding settings (holdout subset, no TTT)')
for i, v in enumerate(dec.cv): ax.text(i, v, f'{v:.3f}', ha='center', va='bottom')
save_plot('03_decoding_settings')
BEST_DEC = dec.loc[dec.cv.idxmax()].to_dict(); print('best decoding:', BEST_DEC)

# %% [markdown]
# ## 2. TTT: gain vs jumlah step (waktu per mesin diukur untuk memastikan 1.000 mesin muat satu sesi)

# %%
TTT_LR = 1e-4
ttt = TTTm.TTT(model, DEVICE, AMP)
EPS_TTT = val_eps(300, nT=100, nTR=100)
trow = []
for steps in [0, 10, 30, 60]:
    t0 = time.time()
    preds = ttt.predict_episodes(EPS_TTT, steps=steps, lr=TTT_LR, batch=8, beam=int(BEST_DEC['beam']),
                                 n_perm=1, mode=BEST_DEC['mode'])
    r, _ = evaluate(preds, EPS_TTT)
    spm = (time.time() - t0) / len(EPS_TTT)
    trow.append(dict(steps=steps, lr=TTT_LR, cv_T=r['acc_T'], cv_TR=r['acc_TR'], cv=r['cv'], sec_per_machine=spm,
                     est_test_hours=spm * 1000 / 3600))
    print(trow[-1])
tt = pd.DataFrame(trow); save_plot_data('04_ttt_gain_by_steps', tt)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(tt.steps, tt.cv, 'o-', label='CV'); ax[0].plot(tt.steps, tt.cv_T, 's--', label='CV-T'); ax[0].plot(tt.steps, tt.cv_TR, '^--', label='CV-TR')
ax[0].set_xlabel('TTT steps'); ax[0].set_ylabel('Acc@2'); ax[0].legend(); ax[0].set_title(f'TTT gain (lr={TTT_LR})')
ax[1].plot(tt.steps, tt.est_test_hours, 'o-', color='C3'); ax[1].set_xlabel('TTT steps'); ax[1].set_ylabel('hours for 1000 test machines')
save_plot('04_ttt_gain_by_steps')

# %%
BUDGET_H = 2.5   # max hours for test inference in one Colab session
ok = tt[tt.est_test_hours * (BEST_DEC['n_perm']) <= BUDGET_H]
TTT_STEPS = int(ok.loc[ok.cv.idxmax(), 'steps']) if len(ok) else 0
print('chosen TTT steps:', TTT_STEPS)

# %% [markdown]
# ## 3. CV final dengan pengaturan terpilih (holdout 300-800, tidak dipakai untuk memilih)

# %%
EPS_F = val_eps(800, nT=500, nTR=500)
t0 = time.time()
preds = ttt.predict_episodes(EPS_F, steps=TTT_STEPS, lr=TTT_LR, batch=8, beam=int(BEST_DEC['beam']),
                             n_perm=int(BEST_DEC['n_perm']), mode=BEST_DEC['mode'])
rF, qF = evaluate(preds, EPS_F)
print(f"FINAL CV: T {rF['acc_T']:.4f} | TR {rF['acc_TR']:.4f} | combined {rF['cv']:.4f} | {time.time() - t0:.0f}s")
qF = qF.merge(fam, on='task_id', how='left')
save_plot_data('06_cv_queries_final', qF)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].bar(['T (850 mesin)', 'TR (150 mesin)', 'gabungan'], [rF['acc_T'], rF['acc_TR'], rF['cv']], color=['C0', 'C1', 'C2'])
ax[0].set_ylabel('Acc@2'); ax[0].set_title('CV per tipe')
bf = qF[qF.kind == 'T'].groupby('family').hit.mean().sort_values()
ax[1].barh(bf.index, bf.values, color='C1'); ax[1].set_title('CV-T per keluarga mesin')
bn = qF.groupby('n_words').hit.mean()
ax[2].bar(bn.index, bn.values); ax[2].set_xlabel('words in query'); ax[2].set_title('CV per panjang query')
save_plot('06_cv_per_family')

# %% [markdown]
# ## 4. Inferensi test → submission

# %%
EPS_TEST = data.test_episodes(te, M)
print('test episodes:', len(EPS_TEST), '| queries:', sum(len(e['queries']) for e in EPS_TEST))
t0 = time.time()
preds = ttt.predict_episodes(EPS_TEST, steps=TTT_STEPS, lr=TTT_LR, batch=8, beam=int(BEST_DEC['beam']),
                             n_perm=int(BEST_DEC['n_perm']), mode=BEST_DEC['mode'], progress=True)
print(f'test inference: {(time.time() - t0) / 60:.1f} min')
sub = pd.DataFrame({'row_id': ss.row_id})
sub['pred_1'] = [preds[r][0] for r in sub.row_id]
sub['pred_2'] = [preds[r][1] for r in sub.row_id]
metric.check_submission(sub, ss)
tag = f"{EXP}_{BEST_DEC['mode']}b{int(BEST_DEC['beam'])}p{int(BEST_DEC['n_perm'])}_ttt{TTT_STEPS}"
fn = f"{P['SUB_DIR']}/submission_{datetime.date.today().isoformat()}_{tag}.csv"
sub.to_csv(fn, index=False); sub.to_csv(f'{WORK_DIR}/submission.csv', index=False)
print('saved', fn, '| format check OK')
json.dump(dict(file=fn, cv_T=rF['acc_T'], cv_TR=rF['acc_TR'], cv=rF['cv'], settings=BEST_DEC, ttt_steps=TTT_STEPS,
               ttt_lr=TTT_LR, exp=EXP, ckpt_step=st['step']), open(fn.replace('.csv', '.json'), 'w'), indent=1)
