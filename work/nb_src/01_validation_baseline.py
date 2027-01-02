# %% [markdown]
# # 01 — Validasi lokal yang jujur + metrik + baseline
#
# **Tujuan:** membangun skema validasi yang meniru test set, fungsi metrik yang identik dengan metrik resmi
# (Accuracy@2, exact match, case-sensitive, strip spasi), dan baseline non-neural sebagai pemeriksa pipeline.
#
# | Test | Simulasi lokal |
# |---|---|
# | 850 mesin `T`: 6 support + 5 query baru | **T-sim**: 1.500 mesin *holdout* (tidak pernah dilatih). Support = 6 acak dari baris 00-07, query = baris 08-12. 3 seed. |
# | 150 mesin `TR`: 13 baris train sebagai support + 3 query kalimat baru | **TR-sim**: 1.500 mesin yang **ikut dilatih**, tetapi 1 baris pendek dikeluarkan dari training dan dipakai sebagai query. Support = 12 baris lain. Kata terakhir query tidak muncul di 12 baris itu. |
# | skor = rata-rata per query | **CV = (4250·acc_T + 450·acc_TR) / 4700** |
#
# Satu-satunya informasi test yang dipakai adalah **daftar `task_id` TR** (agar 150 mesin itu tetap 100% di training)
# dan **statistik agregat** (coverage 0%). Isi baris test tidak dianalisis.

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

import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src import common, data, metric, baselines

P = common.get_paths(DATA_DIR)
LOCAL = common.local_data_dir(P)
common.set_plot_dir(P['PLOT_DIR'])
save_plot, save_plot_data = common.save_plot, common.save_plot_data
common.seed_everything(42)

# %% [markdown]
# ## 1. Split berdasarkan `task_id` (deterministik, seed 2026)

# %%
tr = data.load_csv(f'{LOCAL}/train.csv')
te = data.load_csv(f'{LOCAL}/test.csv')
M = data.train_machines(tr)
protected = sorted(set(te.task_id[te.task_id.str.startswith('TR')]))   # only the id list is used
split_path = f"{P['SPLIT_DIR']}/split_v1.json"
split = data.make_split(M, protected, n_holdout=1500, n_trsim=1500, seed=2026)
if os.path.exists(split_path):
    old = data.load_split(split_path)
    assert old['holdout'] == split['holdout'] and old['trsim'] == split['trsim'], 'split changed!'
data.save_split(split, split_path)
assert not set(protected) & set(split['holdout']) and not set(protected) & set(split['trsim'])
print(f"holdout (T-sim) machines: {len(split['holdout'])} | TR-sim machines: {len(split['trsim'])} | "
      f"protected TR test ids kept in train: {split['n_protected']}")
rows = data.training_rows(M, split)
print('training machines:', len(rows), '| training rows:', sum(map(len, rows.values())))

# %% [markdown]
# ## 2. Episode validasi

# %%
VAL_T = {s: data.build_val_T(M, split['holdout'], seed=s) for s in range(3)}
VAL_TR = data.build_val_TR(M, split['trsim'])
e = VAL_T[0][0]
print('example T-sim episode:', e['task_id'], '| support rows:', len(e['support']), '| queries:', len(e['queries']))
print('  query input :', ' '.join(e['queries'][0]['input']), '-> target:', e['queries'][0]['target'])
cov = np.mean([q['input'][-1] in set(w for I, _ in ep['support'] for w in I) for ep in VAL_T[0] for q in ep['queries']])
covr = np.mean([q['input'][-1] in set(w for I, _ in ep['support'] for w in I) for ep in VAL_TR for q in ep['queries']])
print(f'coverage of last query word in support: T-sim {cov:.3f}, TR-sim {covr:.3f}  (test aggregate: 0.000 / 0.000)')

# %% [markdown]
# ## 3. Metrik resmi: Accuracy@2
# `hit = strip(pred_1) == strip(truth) or strip(pred_2) == strip(truth)`, case-sensitive, prediksi kosong selalu salah.

# %%
assert metric.hit_at_2('abc', ' abc ', 'x')            # whitespace ignored
assert not metric.hit_at_2('abc', 'ABC', 'Abc')         # case-sensitive
assert metric.hit_at_2('abc', 'x', 'abc')               # second guess counts
assert not metric.hit_at_2('abc', '', '')               # empty = wrong
print('metric unit tests: OK')
import inspect; print(inspect.getsource(metric.hit_at_2))

# %% [markdown]
# ## 4. Baseline
# * **lookup_freq / lookup_ctx**: kata terakhir query dicari di support (versi `ctx` mengutamakan konteks/posisi yang sama).
# * **identity**: prediksi = kata input.
# * **charsub**: substitusi huruf bebas-konteks yang dipelajari dari kata support yang panjangnya sama.

# %%
FN = {
    'lookup_freq': lambda s, q: baselines.lookup_predict(s, q, 'freq')[0],
    'lookup_ctx': lambda s, q: baselines.lookup_predict(s, q, 'context')[0],
    'identity': lambda s, q: [q[-1], q[-1]],
    'charsub': baselines.charsub_predict,
}
recs, qframes = [], {}
for name, fn in FN.items():
    for s in range(3):
        eps = VAL_T[s] + VAL_TR
        qdf = data.flat_queries(eps)
        res, qq = metric.score_predictions(qdf, baselines.run_baseline(eps, fn))
        recs.append(dict(baseline=name, seed=s, **{k: res[k] for k in ('acc_T', 'acc_TR', 'cv', 'acc1_T', 'n_T', 'n_TR')}))
        if s == 0:
            qframes[name] = qq
base = pd.DataFrame(recs)
summary = base.groupby('baseline')[['acc_T', 'acc_TR', 'cv', 'acc1_T']].agg(['mean', 'std']).round(4)
save_plot_data('01_baseline_scores', base)
summary

# %%
m = base.groupby('baseline')[['acc_T', 'acc_TR', 'cv']].mean().sort_values('cv')
fig, ax = plt.subplots(figsize=(8, 3.5))
x = np.arange(len(m)); w = 0.27
for k, c in enumerate(['acc_T', 'acc_TR', 'cv']):
    ax.bar(x + (k - 1) * w, m[c], width=w, label={'acc_T': 'CV-T', 'acc_TR': 'CV-TR', 'cv': 'CV combined'}[c])
ax.set_xticks(x); ax.set_xticklabels(m.index); ax.set_ylabel('Acc@2'); ax.legend(); ax.set_title('baselines on local validation (mean of 3 seeds)')
save_plot('01_baseline_scores')

# %% [markdown]
# ## 5. Diagnosis charsub: per jumlah kata query dan per keluarga mesin

# %%
qq = qframes['charsub']
fam_path = f"{P['SPLIT_DIR']}/families.csv"
fam = pd.read_csv(fam_path)[['task_id', 'family']] if os.path.exists(fam_path) else None
by_n = qq[qq.kind == 'T'].groupby('n_words').hit.mean()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar(by_n.index, by_n.values); ax[0].set_xlabel('words in query'); ax[0].set_ylabel('Acc@2'); ax[0].set_title('charsub: CV-T by query length')
if fam is not None:
    qf = qq.merge(fam, on='task_id', how='left')
    by_f = qf[qf.kind == 'T'].groupby('family').hit.mean().sort_values()
    ax[1].barh(by_f.index, by_f.values, color='C1'); ax[1].set_xlabel('Acc@2'); ax[1].set_title('charsub: CV-T by machine family')
    save_plot_data('01_charsub_by_family', by_f.reset_index())
save_plot('01_charsub_breakdown')
save_plot_data('01_charsub_by_nwords', by_n.reset_index())

# %% [markdown]
# ## 6. Catat ke `experiments.md`

# %%
today = datetime.date.today().isoformat()
done = set()
if os.path.exists(f'{WORK_DIR}/experiments.jsonl'):
    import json
    done = {json.loads(l)['exp'] for l in open(f'{WORK_DIR}/experiments.jsonl', encoding='utf-8')}
for name in FN:
    if f'baseline_{name}' in done:
        continue
    r = base[base.baseline == name].mean(numeric_only=True)
    common.append_experiment(WORK_DIR, dict(date=today, exp=f'baseline_{name}', config='no training', cv_T=float(r.acc_T),
                                            cv_TR=float(r.acc_TR), cv=float(r.cv), train_time='0',
                                            notes='mean of 3 T-sim seeds; split_v1'))
print(open(f'{WORK_DIR}/experiments.md', encoding='utf-8').read())

# %% [markdown]
# **Catatan pipeline:** lookup ≈ 0 **sesuai desain data**. Target query selalu kata yang tidak ada di support,
# baik di train maupun di test (agregat). Angka ±0,10 pada brief awal berasal dari simulasi acak 6/13 yang tidak
# meniru test. Acuan non-neural yang jujur adalah **charsub ≈ 0,10**. Target model: ≥ 0,50.
