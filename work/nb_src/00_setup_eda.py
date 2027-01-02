# %% [markdown]
# # 00 — Setup & EDA terarah (Datavidia ARKAV 11.0 · Task 3 "Mesin Sandi Museum")
#
# **Tujuan notebook ini**
# 1. Mount Google Drive, menyalin data ke disk lokal Colab, dan menyiapkan folder kerja (`WORK_DIR`).
# 2. EDA **hanya pada `train.csv`** untuk memahami struktur mesin sandi dan menentukan desain validasi dan model.
# 3. Pemeriksaan `test.csv` dibatasi pada **format** (3 baris pertama) dan **statistik agregat**
#    (jumlah baris, panjang kalimat, coverage). Tidak ada isi baris test yang dianalisis aturannya.
#
# Semua plot disimpan ke `WORK_DIR/plots/` (PNG + PDF) beserta data mentahnya di `plots/data/`.

# %% [markdown]
# ## 0. Setup lingkungan
# Di Colab, sel ini me-mount Drive. Saat dijalankan lokal, sel ini mencari `train.csv` ke atas dari folder kerja.

# %%
import os, sys
try:
    from google.colab import drive  # type: ignore
    drive.mount('/content/drive')
    DATA_DIR = '/content/drive/MyDrive/task-3'
except ImportError:  # local run
    DATA_DIR = os.environ.get('TASK3_DATA_DIR') or next(
        p for p in [os.path.abspath(os.path.join(os.getcwd(), *(['..'] * k))) for k in range(5)]
        if os.path.exists(os.path.join(p, 'train.csv')))
WORK_DIR = f'{DATA_DIR}/work'
os.makedirs(WORK_DIR, exist_ok=True)
sys.path.insert(0, WORK_DIR)
print('DATA_DIR =', DATA_DIR)

# %%
import collections
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from src import common, data

P = common.get_paths(DATA_DIR)
LOCAL = common.local_data_dir(P)        # Colab: /content/data (fast local disk)
PLOT_DIR = P['PLOT_DIR']
common.set_plot_dir(PLOT_DIR)
save_plot, save_plot_data = common.save_plot, common.save_plot_data
common.seed_everything(42)
plt.rcParams.update({'figure.dpi': 100, 'axes.grid': True, 'grid.alpha': 0.3})
print('data read from:', LOCAL, '| plots ->', PLOT_DIR)

# %% [markdown]
# ## 1. Load data & cek format

# %%
tr = data.load_csv(f'{LOCAL}/train.csv')
te = data.load_csv(f'{LOCAL}/test.csv')
ss = data.load_csv(f'{LOCAL}/sample_submission.csv')
print('train', tr.shape, '| test', te.shape, '| sample_submission', ss.shape)
print('train machines:', tr.task_id.nunique(), '| rows per machine:', tr.groupby('task_id').size().unique())
print('test columns:', list(te.columns))
print(te.head(3)[['task_id', 'row_id', 'role']])      # format check only (3 rows, no content analysis)
te_kind = np.where(te.task_id.str.startswith('TR'), 'TR', 'T')
print(pd.crosstab(te_kind, te.role))

# %%
M = data.train_machines(tr)
ins = tr.input.str.split().tolist()
outs = tr.output.str.split().tolist()
assert all(len(a) == len(b) for a, b in zip(ins, outs)), 'word counts differ'
print('word count input == output for every train row: OK (word alignment 1:1 is free)')
vin = collections.Counter(w for x in ins for w in x)
print('input vocabulary:', len(vin), 'words | input alphabet:', ''.join(sorted(set(''.join(vin)))))
print('output alphabet:', ''.join(sorted(set(''.join(tr.output.str.replace(' ', ''))))))

# %% [markdown]
# ## 2. Struktur baris di dalam mesin
# Baris `00-07` selalu kalimat panjang (5-8 kata), baris `08-12` selalu kalimat pendek (1-7 kata).
# Pola ini **identik** dengan test: `support` = 5-8 kata, `query` = 1-7 kata.
# Maka simulasi validasi tipe T memakai support = 6 dari baris 00-07 dan query = baris 08-12.

# %%
tr['ri'] = tr.row_id.str[-2:].astype(int)
tr['nw'] = tr.input.str.split().str.len()
ct = pd.crosstab(tr.ri, tr.nw)
save_plot_data('00_eda_row_structure', ct.reset_index())
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
im = ax[0].imshow(ct.values, aspect='auto', cmap='viridis')
ax[0].set_xticks(range(ct.shape[1])); ax[0].set_xticklabels(ct.columns)
ax[0].set_yticks(range(13)); ax[0].set_yticklabels([f'{r:02d}' for r in ct.index])
ax[0].set_xlabel('words per sentence'); ax[0].set_ylabel('row index in machine'); ax[0].set_title('train: row index vs sentence length')
fig.colorbar(im, ax=ax[0])
s_te = te[te.role == 'support'].input.str.split().str.len().value_counts().sort_index()
q_te = te[te.role == 'query'].input.str.split().str.len().value_counts().sort_index()
l_tr = tr[tr.ri < 8].nw.value_counts(normalize=True).sort_index()
s_tr = tr[tr.ri >= 8].nw.value_counts(normalize=True).sort_index()
w = 0.2
for k, (ser, lab) in enumerate([(l_tr, 'train rows 00-07'), (s_te / s_te.sum(), 'test support (aggregate)'),
                                 (s_tr, 'train rows 08-12'), (q_te / q_te.sum(), 'test query (aggregate)')]):
    ax[1].bar(ser.index + (k - 1.5) * w, ser.values, width=w, label=lab)
ax[1].set_xlabel('words per sentence'); ax[1].set_ylabel('fraction'); ax[1].legend(fontsize=8)
ax[1].set_title('sentence length: train vs test')
save_plot('00_eda_row_structure')
save_plot_data('00_eda_sentence_words', pd.DataFrame({'train_long': l_tr, 'train_short': s_tr,
                                                     'test_support': s_te / s_te.sum(), 'test_query': q_te / q_te.sum()}).reset_index())

# %% [markdown]
# ## 3. Distribusi panjang kata input/output dan rasio panjang

# %%
wl = np.array([len(w) for x in ins for w in x]); ol = np.array([len(w) for x in outs for w in x])
ratio = ol / wl
save_plot_data('00_eda_len_in_out', pd.DataFrame({'in_len': wl, 'out_len': ol}).sample(50000, random_state=0))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(wl, bins=np.arange(0.5, 22), alpha=0.6, label='input word', density=True)
ax[0].hist(ol, bins=np.arange(0.5, 22), alpha=0.6, label='output word', density=True)
ax[0].set_xlabel('characters'); ax[0].set_title('word length distribution'); ax[0].legend()
ax[1].hist(ratio, bins=np.linspace(0, 3.5, 71), color='C2')
ax[1].set_xlabel('len(out)/len(in) per word'); ax[1].set_yscale('log')
ax[1].set_title(f'length ratio | same length: {np.mean(ratio == 1):.1%}')
save_plot('00_eda_len_ratio_hist')
same_machine = np.mean([all(len(a) == len(b) for I, O in rows for a, b in zip(I, O)) for rows in M.values()])
print(f'word pairs with same length: {np.mean(ratio == 1):.3f} | machines fully length-preserving: {same_machine:.3f}')

# %% [markdown]
# ## 4. "Ingatan" mesin: deterministik, kausal, dan state di-reset per kalimat
# Untuk setiap mesin, kata dikelompokkan berdasarkan sebuah *kunci* (hipotesis state), lalu dihitung
# fraksi mesin yang semua kelompoknya menghasilkan sandi yang sama.

# %%
V = set('aeiou')
def consistency(keyfn):
    ok = 0
    for rows in M.values():
        d = collections.defaultdict(set)
        for I, O in rows:
            for j in range(len(I)):
                d[keyfn(I, O, j)].add(O[j])
        ok += all(len(s) == 1 for s in d.values())
    return ok / len(M)

hyps = {
    'word only': lambda I, O, j: (I[j],),
    'word + idx%2': lambda I, O, j: (I[j], j % 2),
    'word + idx%3': lambda I, O, j: (I[j], j % 3),
    'word + #chars before %2': lambda I, O, j: (I[j], sum(map(len, I[:j])) % 2),
    'word + prev last char': lambda I, O, j: (I[j], I[j - 1][-1] if j else ''),
    'word + word index': lambda I, O, j: (I[j], j),
    'word + prev word': lambda I, O, j: (I[j], I[j - 1] if j else ''),
    'word + full input prefix': lambda I, O, j: (I[j], tuple(I[:j])),
}
cons = pd.DataFrame({'hypothesis': list(hyps), 'machines_consistent': [consistency(f) for f in hyps.values()]})
save_plot_data('00_eda_state_dependence', cons)
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(cons.hypothesis, cons.machines_consistent, color='C0'); ax.set_xlim(0, 1.05)
for y, v in enumerate(cons.machines_consistent):
    ax.text(v + 0.01, y, f'{v:.3f}', va='center')
ax.set_xlabel('fraction of machines where key -> cipher is unique'); ax.set_title('what determines a word cipher? (train)')
save_plot('00_eda_state_dependence')

# position-0 determinism and causality (prefix -> output) checks
p0 = []; groups = cons_ok = 0
for rows in M.values():
    d0 = collections.defaultdict(set); dp = collections.defaultdict(set); cnt = collections.Counter()
    for I, O in rows:
        d0[I[0]].add(O[0])
        for j in range(len(I)):
            dp[tuple(I[:j + 1])].add(O[j]); cnt[tuple(I[:j + 1])] += 1
    p0 += [len(s) == 1 for s in d0.values()]
    for k, s in dp.items():
        if cnt[k] >= 2:
            groups += 1; cons_ok += len(s) == 1
print(f'position-0 word -> cipher unique within machine: {np.mean(p0):.4f}')
print(f'causality: identical input prefix -> identical output word: {cons_ok}/{groups} = {cons_ok / groups:.4f}')

# %% [markdown]
# **Kesimpulan:** setiap mesin adalah *transducer kausal deterministik*. State di-reset di awal kalimat
# (kata pertama selalu konsisten), dan sandi kata ke-j hanya bergantung pada kata 0..j.
# State **bukan** sekadar indeks kata, paritas, atau kata sebelumnya: ia bergantung pada riwayat input.
# Implikasi desain: model kausal char-level dengan format **interleaved** `in_kata > out_kata |`
# (alignment per kata gratis) bisa melihat seluruh riwayat dan tidak butuh kata sesudahnya.

# %% [markdown]
# ## 5. Sifat kata target query (desain generator)

# %%
a = b = c = n = 0
for rows in M.values():
    longw = set(w for I, _ in rows[:8] for w in I)
    for r in range(8, 13):
        I, O = rows[r]; n += 1
        a += I[-1] in longw
        b += O[-1] == I[-1]
        c += len(O[-1]) == len(I[-1])
nonlast = np.mean([w in set(x for I, _ in rows[:8] for x in I) for rows in M.values() for r in range(8, 13) for w in rows[r][0][:-1]])
# test: aggregate coverage only (no row content is displayed or used)
sw = te[te.role == 'support'].groupby('task_id').input.apply(lambda x: set(' '.join(x).split())).to_dict()
q = te[te.role == 'query']
cov_te = np.mean([i.split()[-1] in (sw[t] if t in sw else set(w for I, _ in M[t] for w in I)) for t, i in zip(q.task_id, q.input)])
tab = pd.DataFrame({'statistic': ['train: last word of query row appears in rows 00-07',
                                  'train: non-last query words appear in rows 00-07',
                                  'train: query target == input word', 'train: query target same length as input',
                                  'test (aggregate): last query word appears in its support'],
                    'value': [a / n, nonlast, b / n, c / n, cov_te]})
save_plot_data('00_eda_query_target_stats', tab)
tab

# %% [markdown]
# **Kesimpulan penting:** kata terakhir query **tidak pernah** muncul di support (train 0%, test agregat 0%).
# Baseline lookup karena itu bernilai ≈0 secara desain. Model harus **menggeneralisasi aturan mesin ke kata baru**.
# Target juga tidak pernah sama dengan kata input (dipakai sebagai aturan umum saat memilih top-2).

# %% [markdown]
# ## 6. Klasifikasi otomatis keluarga mesin (untuk diagnosis CV, bukan untuk prediksi)

# %%
def is_rotation(a, b):
    return len(a) == len(b) and a != b and b in a + a

def machine_features(rows):
    pairs = [(x, y) for I, O in rows for x, y in zip(I, O)]
    same = np.mean([len(x) == len(y) for x, y in pairs])
    ratio_m = np.mean([len(y) / len(x) for x, y in pairs])
    pal = np.mean([len(y) >= 3 and y == y[::-1] for x, y in pairs])
    sub_in = np.mean([x in y for x, y in pairs])
    rot = np.mean([is_rotation(x, y) for x, y in pairs])
    redup = np.mean([any(len(y) >= 2 * k and y[:k] == y[k:2 * k] for k in (2, 3)) for x, y in pairs])
    suffix_copy = np.mean([len(y) > len(x) and y.endswith(y[:2]) for x, y in pairs])
    char_id = np.mean([np.mean([u == v for u, v in zip(x, y)]) for x, y in pairs if len(x) == len(y)] or [0])
    # context-free char substitution consistency on length-preserving words
    mp = collections.defaultdict(collections.Counter)
    for x, y in pairs:
        if len(x) == len(y):
            for u, v in zip(x, y):
                mp[u][v] += 1
    tot = sum(sum(c.values()) for c in mp.values())
    sub_cons = sum(c.most_common(1)[0][1] for c in mp.values()) / tot if tot else 0
    return dict(same_len=same, len_ratio=ratio_m, palindrome=pal, contains_input=sub_in, rotation=rot,
                redup=redup, suffix_copy=suffix_copy, char_identity=char_id, subst_consistency=sub_cons)

def family(f):
    if f['palindrome'] > 0.5: return 'palindrome/mirror'
    if f['same_len'] == 1.0:
        return 'len-preserving: permute' if f['rotation'] > 0.2 else 'len-preserving: substitution'
    if f['suffix_copy'] > 0.3 or f['redup'] > 0.3: return 'copy/reduplication'
    if f['contains_input'] > 0.3: return 'affix/insertion (input kept)'
    if f['len_ratio'] > 1.15: return 'expanding (mixed ops)'
    return 'mixed / length-changing'

feat = pd.DataFrame([dict(task_id=t, **machine_features(rows)) for t, rows in M.items()])
feat['family'] = [family(r) for r in feat.to_dict('records')]
feat.to_csv(f"{P['SPLIT_DIR']}/families.csv", index=False)
fc = feat.family.value_counts()
save_plot_data('01_eda_family_counts', fc.rename_axis('family').reset_index(name='machines'))
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(fc.index[::-1], fc.values[::-1], color='C1')
for y, v in enumerate(fc.values[::-1]):
    ax.text(v, y, f' {v} ({v / len(feat):.1%})', va='center')
ax.set_xlabel('machines'); ax.set_title('automatic machine families (train, heuristic)')
save_plot('01_eda_family_counts')
feat.drop(columns='task_id').groupby('family').mean().round(3)

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].hist(feat.same_len, bins=40); ax[0].set_title('per machine: frac same-length words')
ax[1].hist(feat.subst_consistency, bins=40, color='C2'); ax[1].set_title('per machine: char-substitution consistency')
ax[2].hist(feat.len_ratio, bins=40, color='C3'); ax[2].set_title('per machine: mean len ratio')
save_plot('00_eda_machine_feature_hists')
save_plot_data('00_eda_machine_features', feat)

# %% [markdown]
# ## 7. Frekuensi kosakata (300 kata buatan, dipakai bersama semua mesin)

# %%
vf = pd.Series(vin).sort_values(ascending=False)
save_plot_data('00_eda_vocab_freq', vf.rename_axis('word').reset_index(name='count'))
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(vf.values); ax.set_yscale('log'); ax.set_xlabel('word rank'); ax.set_ylabel('count')
ax.set_title(f'input word frequency (train), {len(vf)} words; top: ' + ', '.join(vf.index[:6]))
save_plot('00_eda_vocab_freq')

# %% [markdown]
# ## 8. Ringkasan untuk desain
# * **Validasi:** T-sim = 6 dari baris 00-07 sebagai support dan baris 08-12 sebagai query (holdout mesin).
#   TR-sim = 1 baris pendek mesin latih yang dikeluarkan dari training, dan kata terakhirnya tidak muncul di 12 baris lain.
# * **Baseline lookup ≈ 0** secara desain, karena target selalu kata baru. Acuan non-neural yang lebih jujur adalah substitusi huruf.
# * **Model:** transformer kausal char-level dengan format interleaved per kata, fitur indeks kata dan posisi huruf,
#   serta loss pada **semua** kata output support (setiap kalimat memprediksi dengan kalimat sebelumnya sebagai konteks)
#   ditambah format query (prediksi kata terakhir saja).
