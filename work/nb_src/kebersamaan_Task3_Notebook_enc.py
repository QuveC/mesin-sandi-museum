# %% [markdown]
# # kebersamaan — Task 3 "Mesin Sandi Museum" (Datavidia ARKAV 11.0) — versi ENCODER-ONLY (tanpa decoder)
#
# **Satu notebook, end-to-end (Kaggle GPU T4 x2 atau Google Colab T4):** setup → data → validasi → training
# transformer **encoder-only** dengan head **CTC** (checkpoint + resume otomatis, paralel di 2 GPU) → inferensi ensemble
# → **`submission.csv`**.
#
# ### Cara menjalankan
# * **Kaggle:** Add Input = data kompetisi (+ dataset bobot encoder yang sudah dilatih, opsional) → Accelerator
#   **GPU T4 x2** → Save & Run All. Stage di `TRAIN_ONLY` dilatih paralel (satu per GPU). Hasil: `/kaggle/working/submission.csv`.
# * **Colab:** letakkan `train.csv`, `test.csv`, `sample_submission.csv` di `MyDrive/task-3/`, runtime **T4 GPU**, Run all.
#   Jika terputus, Run all lagi: training lanjut dari `last.pt`.
# * **Tanpa train ulang (untuk juri):** set `RUN_MODE = 'infer'` (atau env `KB_RUN_MODE=infer`) dan sediakan file model
#   `kebersamaan_Task3_model_enc.pt` di samping notebook / di input, atau isi `MODEL_PATH`.
#
# ### Kepatuhan aturan: tidak ada komponen decoder
# * Arsitektur = **transformer encoder-only** (seperti BERT): self-attention **dua arah penuh** (hanya mask padding,
#   tanpa mask kausal), tanpa cross-attention, tanpa KV-cache, tanpa blok decoder, tanpa encoder-decoder/seq2seq.
# * Output dibaca **non-autoregresif dalam satu forward pass**: setiap kata query diberi slot `[MASK]` sebanyak
#   3×panjang+2; head linear memberi distribusi (huruf atau *blank*) per slot, dilatih dengan **CTC loss**
#   (Graves et al. 2006). Model tidak pernah membaca keluarannya sendiri, jadi tidak ada generasi token demi token.
# * Kandidat jawaban = CTC prefix beam search pada distribusi slot (pencarian di atas probabilitas encoder, tidak ada
#   jaringan tambahan), lalu diberi skor likelihood CTC eksak yang dirata-rata atas anggota ensemble.
# * Tidak memakai LLM, model pralatih, Hugging Face, API, atau AutoML. Semua bobot dilatih **dari nol** di notebook ini.
#   Bobot model decoder versi sebelumnya **tidak** dipakai sama sekali (nama checkpoint baru `kebersamaan_e*`).
#
# ### Ringkasan pendekatan
# * **Temuan data (EDA hanya pada train):** setiap mesin adalah *transducer kausal deterministik*. Sandi kata ke-j hanya
#   bergantung pada kata 0..j kalimat itu, dan state di-reset tiap kalimat. Sebagian state berupa *counter* sepanjang
#   kalimat. Baris 00-07 = kalimat panjang (seperti support test), 08-12 = pendek (seperti query); kata terakhir query tidak
#   pernah muncul di support, jadi model harus menggeneralisasi aturan mesin ke kata baru. Panjang sandi per kata
#   ≤ 3×panjang input (99,998% kata muat dalam 3×len+2 slot CTC).
# * **Input encoder per episode:** baris support lengkap `<s> kata_in > kata_out | ... </s>` lalu baris query
#   `<q> kata_in > [MASK]×(3n+2) | ... </s>`. Fitur per token: tipe, indeks kata, posisi huruf dalam kata, indeks huruf
#   dalam kalimat, dan hitungan kemunculan huruf yang sama dalam kalimat (agar model bisa "menghitung" seperti counter mesin).
# * **Supervisi:** CTC loss pada semua kata baris query (kata terakhir bobot 1, kata sebelumnya 0,5). Slot kata terakhir
#   dapat melihat slot kata sebelumnya (attention dua arah), sehingga state kalimat tetap bisa dimodelkan.
# * **Augmentasi:** hanya resampling subset dan urutan baris **asli** dalam satu `task_id`. Tidak ada data sintetis atau eksternal.
# * **Validasi:** 1.500 mesin holdout tidak pernah dilatih (T-sim: 6 baris panjang sebagai support, 5 baris pendek sebagai
#   query) dan 1.500 baris TR-sim dikeluarkan dari training. CV = (4250*T + 450*TR)/4700. Pengaturan dipilih dengan CV lokal.
#
# Prediksi hanya dari model/kode. Tidak ada aturan per `task_id`, tidak ada inspeksi manual test. EDA hanya pada train.
# Dari test hanya dipakai daftar `task_id` TR (agar mesin itu tetap di training) dan baris support/query sebagai input
# inferensi. Seed dipakai untuk semua randomness.
#
# ### Referensi
# Vaswani et al. 2017 (Transformer) · Devlin et al. 2019 BERT (encoder-only, arXiv:1810.04805) · Graves et al. 2006 CTC ·
# Su et al. 2021 RoPE (arXiv:2104.09864) · Shazeer 2020 GLU variants (arXiv:2002.05202) · Zhang & Sennrich 2019 RMSNorm.
# Seluruh kode ditulis sendiri dengan PyTorch.

# %% [markdown]
# ## 0. Setup: Drive, path, salin data ke disk lokal, seed

# %%
import os, sys, json, math, time, random, shutil, datetime, collections
from collections import Counter, defaultdict
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

IN_KAGGLE = os.path.exists('/kaggle/input')
IN_COLAB = False
if not IN_KAGGLE:
    try:
        from google.colab import drive  # type: ignore
        drive.mount('/content/drive')
        DATA_DIR = '/content/drive/MyDrive/task-3'
        IN_COLAB = True
    except (ImportError, NotImplementedError):
        IN_COLAB = False
if not IN_COLAB:
    import glob
    _cands = ([os.environ.get('TASK3_DATA_DIR')]
              + [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)]
              + [os.path.abspath(os.path.join(os.getcwd(), *(['..'] * k))) for k in range(5)])
    DATA_DIR = next(p for p in _cands if p and os.path.exists(os.path.join(p, 'train.csv')))
WORK_DIR = f'{DATA_DIR}/work'
try:
    os.makedirs(WORK_DIR, exist_ok=True); open(f'{WORK_DIR}/.write_test', 'w').close()
except OSError:
    WORK_DIR = os.path.abspath('work')
for d in ('', '/plots', '/plots/data', '/ckpt', '/logs', '/submissions'):
    os.makedirs(WORK_DIR + d, exist_ok=True)
LOCAL = '/content/data' if IN_COLAB else DATA_DIR
if IN_COLAB:
    os.makedirs(LOCAL, exist_ok=True)
    for f in ('train.csv', 'test.csv', 'sample_submission.csv'):
        if not os.path.exists(f'{LOCAL}/{f}'):
            shutil.copy(f'{DATA_DIR}/{f}', f'{LOCAL}/{f}')
SMOKE = os.environ.get('KB_SMOKE') == '1'
print('DATA_DIR', DATA_DIR, '| WORK_DIR', WORK_DIR, '| Colab', IN_COLAB, '| Kaggle', IN_KAGGLE, '| SMOKE', SMOKE)

# %%
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt

SEED = 42
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
seed_everything(SEED)

DEVICE = 'cuda'
assert torch.cuda.is_available(), 'Pilih runtime GPU (T4)'
GPU = torch.cuda.get_device_name(0)
GPU_MEM = torch.cuda.get_device_properties(0).total_memory / 1e9
AMP = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
print(f'GPU {GPU} ({GPU_MEM:.0f} GB) | AMP {AMP} | torch {torch.__version__}')

PLOT_DIR = f'{WORK_DIR}/plots'
def save_plot(name, fig=None, show=True):
    fig = fig or plt.gcf()
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{PLOT_DIR}/{name}.{ext}', dpi=150, bbox_inches='tight')
    if show: plt.show()
    plt.close(fig)

def save_plot_data(name, df):
    df.to_csv(f'{PLOT_DIR}/data/{name}.csv', index=False)

_wk = os.environ.get('KB_CHILD')
LOG_FILE = f"{WORK_DIR}/logs/enc_run{'_' + _wk + '_' + os.environ.get('KB_TAG', '') if _wk else ''}.log"
def log(msg):
    line = f"{datetime.datetime.now().strftime('%m-%d %H:%M:%S')} | {msg}"
    print(line, flush=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

# %% [markdown]
# ## 1. Konfigurasi
# Beberapa model encoder independen (seed/kedalaman berbeda) dilatih sebagai **stage**; stage yang sudah selesai
# dilewati otomatis. `RUN_MODE = 'infer'` → tanpa training, hanya memuat file model lalu membuat `submission.csv`.

# %%
RUN_MODE = os.environ.get('KB_RUN_MODE', 'train')
MODEL_PATH = os.environ.get('KB_MODEL_PATH')
HOURS = float(os.environ.get('KB_HOURS', 5.0))   # training hours per model
BASE_CFG = dict(
    d_model=512, n_heads=8, n_layers=8, dropout=0.1,
    lr=5e-4, min_lr_ratio=0.05, warmup=1000, wd=0.1, grad_clip=1.0,
    tokens_per_batch=24000 if GPU_MEM > 12 else 12000,
    p_tlike=0.5, max_queries=5, w_prev=0.5,
    eval_every=2000, eval_T=200, eval_TR=200, ckpt_minutes=15,
)
STAGES = [
    dict(exp='kebersamaan_e1', hours=HOURS, n_layers=8),
    dict(exp='kebersamaan_e2', hours=HOURS, n_layers=10),
    dict(exp='kebersamaan_e3', hours=HOURS, n_layers=8, dropout=0.0),
    dict(exp='kebersamaan_e4', hours=HOURS, n_layers=8, d_model=640, n_heads=10, lr=4e-4),
]
TRAIN_ONLY = os.environ.get('KB_TRAIN_ONLY', 'kebersamaan_e3' if IN_COLAB else 'kebersamaan_e1,kebersamaan_e2').split(',')
TRAIN_BUDGET_H = float(os.environ.get('KB_TRAIN_BUDGET_H', 10.5))
SESSION_T0 = time.time()
IMPORT_DIRS = ['/kaggle/input', f'{DATA_DIR}/imports']
ENSEMBLE_EXCLUDE = [e for e in os.environ.get('KB_EXCLUDE', '').split(',') if e]
N_GPU = int(os.environ.get('KB_NGPU', torch.cuda.device_count()))
CHILD = os.environ.get('KB_CHILD')
KB_SRC_B64 = None
INFER = dict(n_perm=int(os.environ.get('KB_NPERM', 2)), beam=16, topk=8)
if SMOKE:
    BASE_CFG.update(d_model=128, n_heads=2, n_layers=2, tokens_per_batch=6000, eval_every=100, eval_T=20, eval_TR=20,
                    ckpt_minutes=1, warmup=20)
    STAGES = [dict(exp='smoke_e1', hours=0.03), dict(exp='smoke_e2', hours=0.02, n_layers=3)]
    TRAIN_ONLY = os.environ['KB_TRAIN_ONLY'].split(',') if os.environ.get('KB_TRAIN_ONLY') else None

def stage_cfg(stage):
    return {**BASE_CFG, **stage}

FINAL_EXP = 'ensemble_enc' if not SMOKE else 'smoke_enc'
CFG = stage_cfg(STAGES[-1]); EXP = FINAL_EXP

import glob
for _st in STAGES:
    _d = f"{WORK_DIR}/ckpt/{_st['exp']}"
    for _f in ('best', 'last'):
        _src = [p for d in IMPORT_DIRS for pat in (f"{d}/**/{_st['exp']}_{_f}.pt", f"{d}/**/ckpt/{_st['exp']}/{_f}.pt")
                for p in glob.glob(pat, recursive=True)]
        if _src and not os.path.exists(f'{_d}/{_f}.pt'):
            os.makedirs(_d, exist_ok=True); shutil.copy(_src[0], f'{_d}/{_f}.pt'); print('imported', _src[0])
CKPT_DIR = f'{WORK_DIR}/ckpt/{EXP}'
os.makedirs(CKPT_DIR, exist_ok=True)
BUNDLE_NAME = 'kebersamaan_Task3_model_enc.pt'
if RUN_MODE == 'infer' and MODEL_PATH is None:
    _found = [p for p in [BUNDLE_NAME, f'{WORK_DIR}/{BUNDLE_NAME}', f'{DATA_DIR}/{BUNDLE_NAME}']
              + glob.glob(f'/kaggle/input/**/{BUNDLE_NAME}', recursive=True) if os.path.exists(p)]
    assert _found, 'infer mode: model file not found (set MODEL_PATH)'
    MODEL_PATH = _found[0]
BEST_PT = MODEL_PATH or f'{WORK_DIR}/{BUNDLE_NAME}'
INFERENCE_ONLY = RUN_MODE == 'infer'
print(STAGES, INFER, '| RUN_MODE =', RUN_MODE, '| final model:', BEST_PT)

# %% [markdown]
# ## 2. Data & split validasi
# Split berdasarkan `task_id` dengan seed tetap (2026). Mesin `TR` yang ada di test tidak pernah masuk holdout atau TR-sim.

# %%
def load_csv(path):
    return pd.read_csv(path, keep_default_na=False, dtype=str)

train_df = load_csv(f'{LOCAL}/train.csv')
test_df = load_csv(f'{LOCAL}/test.csv')
sample_sub = load_csv(f'{LOCAL}/sample_submission.csv')
print('train', train_df.shape, '| test', test_df.shape, '| sample', sample_sub.shape)

def train_machines(df):
    df = df.sort_values(['task_id', 'row_id'])
    return {t: [(i.split(), o.split()) for i, o in zip(g['input'], g['output'])] for t, g in df.groupby('task_id', sort=True)}

M = train_machines(train_df)
SHORT_ROWS = tuple(range(8, 13))
LONG_ROWS = tuple(range(0, 8))

def eligible_query_rows(rows):
    return [r for r in SHORT_ROWS if not any(rows[r][0][-1] in rows[k][0] for k in range(len(rows)) if k != r)]

def make_split(M, protected, n_holdout=1500, n_trsim=1500, seed=2026):
    rng = np.random.RandomState(seed)
    cand = sorted(set(M) - set(protected))
    perm = rng.permutation(len(cand))
    holdout = sorted(cand[i] for i in perm[:n_holdout])
    trsim = {}
    for i in perm[n_holdout:]:
        if len(trsim) >= n_trsim:
            break
        el = eligible_query_rows(M[cand[i]])
        if el:
            trsim[cand[i]] = int(rng.choice(el))
    return dict(holdout=holdout, trsim=dict(sorted(trsim.items())))

protected = sorted(set(test_df.task_id[test_df.task_id.str.startswith('TR')]))
SPLIT = make_split(M, protected)
HOLD = set(SPLIT['holdout'])
TRAIN_ROWS = {t: [(r, i, o) for r, (i, o) in enumerate(rows) if r != SPLIT['trsim'].get(t, -1)]
              for t, rows in M.items() if t not in HOLD}
print(f"holdout {len(SPLIT['holdout'])} | TR-sim {len(SPLIT['trsim'])} | train machines {len(TRAIN_ROWS)} "
      f"| train rows {sum(map(len, TRAIN_ROWS.values()))}")

def build_val_T(ids, seed=0):
    rng = np.random.RandomState(1000 + seed)
    eps = []
    for t in ids:
        rows = M[t]
        sup = [rows[r] for r in rng.choice(LONG_ROWS, 6, replace=False)]
        qs = [dict(qid=f'{t}_v{seed}_{r:02d}', input=rows[r][0], target=rows[r][1][-1]) for r in SHORT_ROWS]
        eps.append(dict(task_id=t, kind='T', support=sup, queries=qs))
    return eps

def build_val_TR(items, seed=0):
    rng = np.random.RandomState(2000 + seed)
    eps = []
    for t, r in items:
        idx = [k for k in range(13) if k != r]; rng.shuffle(idx)
        q = dict(qid=f'{t}_x_{r:02d}', input=M[t][r][0], target=M[t][r][1][-1])
        eps.append(dict(task_id=t, kind='TR', support=[M[t][k] for k in idx], queries=[q]))
    return eps

def val_episodes(start, nT, nTR):
    return build_val_T(SPLIT['holdout'][start:start + nT]) + build_val_TR(list(SPLIT['trsim'].items())[start:start + nTR])

def test_episodes():
    eps = []
    for t, g in test_df.groupby('task_id', sort=False):
        sup, qry = g[g.role == 'support'], g[g.role == 'query']
        support = [(i.split(), o.split()) for i, o in zip(sup.input, sup.output)] if len(sup) else list(M[t])
        eps.append(dict(task_id=t, kind='T' if len(sup) else 'TR', support=support,
                        queries=[dict(qid=r, input=i.split(), target=None) for r, i in zip(qry.row_id, qry.input)]))
    return eps

# %% [markdown]
# ### Plot EDA ringkas (hanya train)

# %%
nw = train_df.input.str.split().str.len(); ri = train_df.row_id.str[-2:].astype(int)
dist = pd.DataFrame({
    'train rows 00-07 (long)': nw[ri < 8].value_counts(normalize=True),
    'train rows 08-12 (short)': nw[ri >= 8].value_counts(normalize=True),
}).fillna(0).sort_index()
save_plot_data('enc_eda_sentence_words', dist.reset_index())
ax = dist.plot.bar(figsize=(9, 3.5), width=0.8); ax.set_xlabel('words per sentence'); ax.set_ylabel('fraction')
ax.set_title('Train: rows 00-07 are long (5-8 words), rows 08-12 are short (1-7 words)')
save_plot('enc_eda_sentence_words', ax.figure)
_pairs = [(a, b) for x, y in zip(train_df.input, train_df.output) for a, b in zip(x.split(), y.split())]
wl = np.array([len(a) for a, _ in _pairs]); ol = np.array([len(b) for _, b in _pairs])
need = np.array([len(b) + sum(b[i] == b[i - 1] for i in range(1, len(b))) for _, b in _pairs])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.3))
ax[0].hist(ol / wl, bins=np.linspace(0, 3.5, 71), color='C2'); ax[0].set_yscale('log')
ax[0].set_title(f'len(out)/len(in): {np.mean(ol == wl):.1%} same length')
cov = [np.mean(need <= k * wl + 2) for k in (1, 2, 3)]
ax[1].bar(['n+2', '2n+2', '3n+2'], cov); ax[1].set_ylim(0.5, 1.0)
ax[1].set_title(f'CTC slots cover (3n+2: {cov[2]:.5f})')
save_plot('enc_eda_ctc_slots', fig)
del _pairs

# %% [markdown]
# ## 3. Metrik (identik dengan metrik resmi) dan fallback non-neural

# %%
def _norm(x):
    return '' if x is None else str(x).strip()

def hit_at_2(truth, p1, p2):
    t = _norm(truth)
    return (_norm(p1) != '' and _norm(p1) == t) or (_norm(p2) != '' and _norm(p2) == t)

assert hit_at_2('abc', ' abc', 'x') and not hit_at_2('abc', 'ABC', '') and not hit_at_2('abc', '', '')

def score(preds, eps):
    rec = [dict(task_id=e['task_id'], kind=e['kind'], n_words=len(q['input']), hit=hit_at_2(q['target'], *preds[q['qid']]))
           for e in eps for q in e['queries']]
    q = pd.DataFrame(rec)
    aT = q[q.kind == 'T'].hit.mean() if (q.kind == 'T').any() else float('nan')
    aR = q[q.kind == 'TR'].hit.mean() if (q.kind == 'TR').any() else float('nan')
    cv = (4250 * aT + 450 * aR) / 4700 if not (np.isnan(aT) or np.isnan(aR)) else (aT if not np.isnan(aT) else aR)
    return dict(acc_T=float(aT), acc_TR=float(aR), cv=float(cv)), q

def charsub_predict(support, query_words):
    m = defaultdict(Counter)
    for I, O in support:
        for a, b in zip(I, O):
            if len(a) == len(b):
                for x, y in zip(a, b):
                    m[x][y] += 1
    w = query_words[-1]
    return ''.join(m[c].most_common(1)[0][0] if c in m else c for c in w)

# %% [markdown]
# ## 4. Tokenisasi & episode (input encoder)
# ```
# SUPPORT : <s> k i w o > k r w r | n u d a m > n j d j m | ... </s>
# QUERY   : <q> n i p u > [M]x14 | o r a > [M]x11 | e s k u n l a > [M]x23 | </s>
# ```
# Semua token terlihat dua arah. Slot `[M]` milik kata j dibaca oleh head CTC → sandi kata j.

# %%
PAD, BOS, SOS, EOS, GT, BAR, QS, MASK = range(8)
C0 = 8
CHARS = 'abcdefghijklmnopqrstuvwxyz'
VOCAB = C0 + 26
T_SPEC, T_IN, T_GT, T_OUT, T_BAR, T_SLOT = range(6)
N_TYPES = 6
MAX_WIDX, MAX_CPOS, MAX_SPOS, MAX_LC = 15, 31, 127, 15
SPOS_UNK, LC_UNK = MAX_SPOS, MAX_LC
BLANK, N_CTC = 0, 27
FEATS = ('tok', 'typ', 'widx', 'cpos', 'spos', 'lcnt')

def n_slots(w):
    return 3 * len(w) + 2

class Seq:
    __slots__ = FEATS + ('words',)
    def __init__(self):
        for a in FEATS:
            setattr(self, a, [])
        self.words = []   # (slot start, n slots, target or None, weight, key)
    def add(self, tok, typ, widx, cpos, spos=SPOS_UNK, lcnt=LC_UNK):
        self.tok.append(tok); self.typ.append(typ); self.widx.append(min(widx, MAX_WIDX)); self.cpos.append(min(cpos, MAX_CPOS))
        self.spos.append(min(spos, MAX_SPOS - 1) if spos != SPOS_UNK else SPOS_UNK); self.lcnt.append(min(lcnt, MAX_LC))
    def pack(self):
        d = {a: np.array(getattr(self, a), np.int64) for a in FEATS}
        d['words'] = list(self.words)
        return d

def _add_chars(s, w, j, typ, cnt, n0):
    for i, c in enumerate(w):
        k = ord(c) - 97
        s.add(C0 + k, typ, j + 1, i, n0 + i, cnt[k]); cnt[k] += 1
    return n0 + len(w)

def encode_full(I, O):
    s = Seq(); s.add(SOS, T_SPEC, 0, 0); ci, co = [0] * 26, [0] * 26; ni = no = 0
    for j, (a, b) in enumerate(zip(I, O)):
        ni = _add_chars(s, a, j, T_IN, ci, ni); s.add(GT, T_GT, j + 1, len(a), ni)
        no = _add_chars(s, b, j, T_OUT, co, no); s.add(BAR, T_BAR, j + 1, len(b), no)
    s.add(EOS, T_SPEC, 0, 0)
    return s.pack()

def encode_query(I, O=None, key=None, last_only=False, w_prev=0.5):
    s = Seq(); s.add(QS, T_SPEC, 0, 0); ci = [0] * 26; ni = 0; n = len(I)
    for j, a in enumerate(I):
        ni = _add_chars(s, a, j, T_IN, ci, ni); s.add(GT, T_GT, j + 1, len(a), ni)
        st = len(s.tok)
        for i in range(n_slots(a)):
            s.add(MASK, T_SLOT, j + 1, i)
        last = j == n - 1
        if last or not last_only:
            s.words.append((st, n_slots(a), O[j] if O is not None else None, 1.0 if last else w_prev, key if last else None))
        s.add(BAR, T_BAR, j + 1, 0)
    s.add(EOS, T_SPEC, 0, 0)
    return s.pack()

def join_parts(parts):
    out = {a: [np.array([BOS if a == 'tok' else (SPOS_UNK if a == 'spos' else (LC_UNK if a == 'lcnt' else 0))], np.int64)]
           for a in FEATS}
    words, off = [], 1
    for p in parts:
        for a in FEATS:
            out[a].append(p[a])
        words += [(st + off, n, t, w, k) for st, n, t, w, k in p['words']]
        off += len(p['tok'])
    d = {a: np.concatenate(v) for a, v in out.items()}
    d['words'] = words
    return d

class EpisodeSampler:
    """Episode = original rows of ONE machine, random subset & order (no synthetic data).
    T-like regime (p_tlike): 4-8 long rows as support, short rows as queries. General regime: 5..n-1 random rows as
    support, remaining rows as queries. Query rows: last word absent from the support (as in test)."""
    def __init__(self, rows_by_task, seed=0, p_tlike=0.5, max_queries=5, w_prev=0.5):
        self.tasks = sorted(rows_by_task); self.rows = rows_by_task
        self.rng = np.random.RandomState(seed); self.p_tlike = p_tlike; self.max_queries = max_queries; self.w_prev = w_prev
        self.cache_f, self.cache_q = {}, {}
        self.pending = None
    def _full(self, t, r, I, O):
        if (t, r) not in self.cache_f:
            self.cache_f[(t, r)] = encode_full(I, O)
        return self.cache_f[(t, r)]
    def _qry(self, t, r, I, O):
        if (t, r) not in self.cache_q:
            self.cache_q[(t, r)] = encode_query(I, O, w_prev=self.w_prev)
        return self.cache_q[(t, r)]
    def sample(self):
        if self.pending is not None:
            e, self.pending = self.pending, None
            return e
        rng = self.rng
        t = self.tasks[rng.randint(len(self.tasks))]
        rows = self.rows[t]; n = len(rows)
        long_i = [i for i, x in enumerate(rows) if x[0] < 8]; short_i = [i for i, x in enumerate(rows) if x[0] >= 8]
        if rng.rand() < self.p_tlike and len(long_i) >= 4 and short_i:
            sup_i = list(rng.choice(long_i, rng.randint(4, min(8, len(long_i)) + 1), replace=False)); pool = short_i
        else:
            perm = list(rng.permutation(n)); k = rng.randint(min(5, n - 1), n); sup_i, pool = perm[:k], perm[k:]
        sw = set(w for i in sup_i for w in rows[i][1])
        cand = [i for i in pool if rows[i][1][-1] not in sw]
        nq = min(len(cand), rng.randint(1, self.max_queries + 1))
        if nq == 0:
            return self.sample()
        q_i = list(rng.choice(cand, nq, replace=False))
        return join_parts([self._full(t, *rows[i]) for i in sup_i] + [self._qry(t, *rows[i]) for i in q_i])

def collate(eps, mult=8, targets=True):
    L = (max(len(e['tok']) for e in eps) + mult - 1) // mult * mult
    B = len(eps)
    out = {a: np.full((B, L), SPOS_UNK if a == 'spos' else (LC_UNK if a == 'lcnt' else 0), np.int64) for a in FEATS}
    lens = np.zeros(B, np.int64)
    words = []
    for b, e in enumerate(eps):
        n = len(e['tok']); lens[b] = n
        for a in FEATS:
            out[a][b, :n] = e[a]
        words += [(b, *w) for w in e['words']]
    S = max(w[2] for w in words)
    idx = np.zeros((len(words), S), np.int64); sl = np.zeros(len(words), np.int64)
    for i, (b, st, n, *_ ) in enumerate(words):
        idx[i, :n] = b * L + st + np.arange(n); idx[i, n:] = b * L + st; sl[i] = n
    out.update(lens=lens, slot_idx=idx, slot_len=sl)
    if targets:
        out['tgt'] = np.array([ord(c) - 96 for w in words for c in w[3]], np.int64)
        out['tgt_len'] = np.array([len(w[3]) for w in words], np.int64)
        out['w'] = np.array([w[4] for w in words], np.float32)
    return out, [w[5] for w in words]

def get_batch(sampler, budget):
    eps = [sampler.sample()]; mx = len(eps[0]['tok'])
    while True:
        e = sampler.sample(); m = max(mx, len(e['tok']))
        if (len(eps) + 1) * m > budget:
            sampler.pending = e
            return eps
        eps.append(e); mx = m

def to_dev(d):
    return {k: torch.from_numpy(v).to(DEVICE, non_blocking=True) for k, v in d.items()}

_s = EpisodeSampler(TRAIN_ROWS, seed=0)
_e = _s.sample()
_names = ['<pad>', '<bos>', ' <s> ', ' </s> ', ' > ', ' | ', ' <q> ', '#']
print('example episode length', len(_e['tok']), '| CTC words', len(_e['words']), '| last tokens:',
      ''.join(CHARS[t - C0] if t >= C0 else _names[t] for t in _e['tok'][-90:]))

# %% [markdown]
# ## 5. Model: transformer ENCODER-ONLY char-level + head CTC (dari nol)
# Embedding = token + tipe + indeks kata + posisi huruf + indeks huruf dalam kalimat + hitungan huruf, lalu N blok
# pre-norm (RMSNorm → self-attention **dua arah** dengan RoPE, hanya mask padding → SwiGLU). Head linear 27 kelas
# (blank + 26 huruf) hanya dibaca di posisi slot.

# %%
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight

def rope_cache(max_len, dim, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    f = torch.outer(torch.arange(max_len).float(), inv)
    return torch.cos(f), torch.sin(f)

def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)

class SelfAttention(nn.Module):
    def __init__(self, d, h, dropout=0.0):
        super().__init__()
        self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False); self.o = nn.Linear(d, d, bias=False); self.dropout = dropout
    def forward(self, x, cos, sin, key_mask):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask, dropout_p=self.dropout if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, L, D))

class MLP(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False); self.w3 = nn.Linear(d, hidden, bias=False); self.w2 = nn.Linear(hidden, d, bias=False)
    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class EncoderBlock(nn.Module):
    def __init__(self, d, h, hidden, dropout=0.0):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = SelfAttention(d, h, dropout); self.mlp = MLP(d, hidden); self.drop = nn.Dropout(dropout)
    def forward(self, x, cos, sin, key_mask):
        x = x + self.drop(self.attn(self.n1(x), cos, sin, key_mask))
        return x + self.drop(self.mlp(self.n2(x)))

class EncoderCTC(nn.Module):
    arch = 'encoder_only_ctc'
    def __init__(self, d_model=512, n_layers=8, n_heads=8, mlp_hidden=None, max_len=4096, dropout=0.0):
        super().__init__()
        self.cfg = dict(d_model=d_model, n_layers=n_layers, n_heads=n_heads, mlp_hidden=mlp_hidden, max_len=max_len, dropout=dropout)
        hidden = mlp_hidden or int(math.ceil(d_model * 8 / 3 / 64) * 64)
        self.tok = nn.Embedding(VOCAB, d_model); self.typ = nn.Embedding(N_TYPES, d_model)
        self.widx = nn.Embedding(MAX_WIDX + 1, d_model); self.cpos = nn.Embedding(MAX_CPOS + 1, d_model)
        self.spos = nn.Embedding(MAX_SPOS + 1, d_model); self.lcnt = nn.Embedding(MAX_LC + 1, d_model)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, hidden, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, N_CTC, bias=False)
        cos, sin = rope_cache(max_len, d_model // n_heads)
        self.register_buffer('cos', cos, persistent=False); self.register_buffer('sin', sin, persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for n, p in self.named_parameters():
            if n.endswith('o.weight') or n.endswith('w2.weight'):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layers))

    def encode(self, b):
        L = b['tok'].shape[1]
        x = sum(getattr(self, a)(b[a]) for a in FEATS)
        key_mask = (torch.arange(L, device=x.device)[None, :] < b['lens'][:, None])[:, None, None, :]
        cos, sin = self.cos[:L], self.sin[:L]
        for blk in self.blocks:
            x = blk(x, cos, sin, key_mask)
        return self.norm(x)

    def slot_logp(self, b):
        h = self.encode(b)
        hs = h.reshape(-1, h.shape[-1])[b['slot_idx']]
        return F.log_softmax(self.head(hs).float(), -1)   # [W, S, 27]

    def loss(self, b):
        lp = self.slot_logp(b)
        ce = F.ctc_loss(lp.transpose(0, 1), b['tgt'], b['slot_len'], b['tgt_len'], blank=BLANK, reduction='none', zero_infinity=True)
        ce = ce / b['tgt_len'].clamp_min(1)
        return (ce * b['w']).sum() / b['w'].sum(), lp

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

def amp_ctx():
    return torch.autocast('cuda', dtype=AMP)

def greedy_ctc(lp_row, n):
    a = lp_row[:n].argmax(-1).tolist(); out, prev = [], BLANK
    for c in a:
        if c != BLANK and c != prev:
            out.append(CHARS[c - 1])
        prev = c
    return ''.join(out)

_m = EncoderCTC(BASE_CFG['d_model'], BASE_CFG['n_layers'], BASE_CFG['n_heads'])
print(f"EncoderCTC: {_m.n_params() / 1e6:.1f}M parameters | decoder modules: "
      f"{[n for n, m in _m.named_modules() if 'decoder' in type(m).__name__.lower()]}")
del _m

# %% [markdown]
# ## 6. Inferensi: satu forward pass + CTC prefix beam search + skor ensemble
# Untuk setiap anggota ensemble × urutan support (`n_perm`): satu forward pass encoder per episode (semua query
# sekaligus) → distribusi slot kata terakhir. Kandidat = gabungan top-k CTC prefix beam search; skor kandidat =
# log rata-rata likelihood CTC eksak atas semua run. Sandi tidak pernah sama dengan kata input (fakta train), jadi
# kandidat identitas dibuang. pred_1/pred_2 = dua skor tertinggi.

# %%
def _lae(a, b):
    if a == -math.inf: return b
    if b == -math.inf: return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))

def ctc_prefix_beam(lp, beam=16, top_chars=6, min_lp=-9.0):
    """lp: numpy [S, 27] log-probs of one word's slots -> list of (string, log-prob) best first."""
    NEG = -math.inf
    beams = {'': (0.0, NEG)}
    for t in range(lp.shape[0]):
        row = lp[t]
        cs = [int(c) for c in np.argsort(-row[1:])[:top_chars] + 1 if row[c] > min_lp]
        nb = defaultdict(lambda: [NEG, NEG])
        for pre, (pb, pnb) in beams.items():
            tot = _lae(pb, pnb)
            e = nb[pre]; e[0] = _lae(e[0], tot + row[BLANK])
            last = pre[-1] if pre else None
            for c in cs:
                ch = CHARS[c - 1]; lc = row[c]
                if ch == last:
                    e[1] = _lae(e[1], pnb + lc)
                    e2 = nb[pre + ch]; e2[1] = _lae(e2[1], pb + lc)
                else:
                    e2 = nb[pre + ch]; e2[1] = _lae(e2[1], tot + lc)
        beams = dict(sorted(nb.items(), key=lambda kv: -_lae(*kv[1]))[:beam])
    return sorted(((p, _lae(*v)) for p, v in beams.items()), key=lambda x: -x[1])

def ctc_score(lps, cands):
    """lps: list of [S, 27] tensors (runs), cands: strings -> [R, C] exact CTC log-likelihoods (CPU, deterministic)."""
    R, C = len(lps), len(cands)
    lp = torch.stack(lps).cpu()                                     # [R, S, 27]
    S = lp.shape[1]
    lpx = lp[:, None].expand(R, C, S, N_CTC).reshape(R * C, S, N_CTC).transpose(0, 1)
    tg = [torch.tensor([ord(c) - 96 for c in w]) for w in cands] * R
    tl = torch.tensor([len(w) for w in cands] * R)
    il = torch.full((R * C,), S, dtype=torch.long)
    nll = F.ctc_loss(lpx, torch.cat(tg), il, tl, blank=BLANK, reduction='none', zero_infinity=False)
    return (-nll).view(R, C)

@torch.no_grad()
def episode_runs(models, eps, n_perm=1, budget=None, seed=0):
    """-> qid -> list of slot log-prob tensors [S, 27] of the query's last word (one per model x support order)."""
    budget = budget or BASE_CFG['tokens_per_batch'] * 2
    rng = np.random.RandomState(seed)
    items = []
    for e in eps:
        qparts = [encode_query(q['input'], key=q['qid'], last_only=True) for q in e['queries']]
        for p in range(n_perm):
            order = list(range(len(e['support']))) if p == 0 else list(rng.permutation(len(e['support'])))
            items.append(join_parts([encode_full(*e['support'][i]) for i in order] + qparts))
    order = np.argsort([len(x['tok']) for x in items])
    out = defaultdict(list)
    for m in models:
        m.eval()
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and (j - i + 1) * len(items[order[j]]['tok']) <= budget:
                j += 1
            batch, keys = collate([items[k] for k in order[i:j]], targets=False)
            with amp_ctx():
                lp = m.slot_logp(to_dev(batch)).float().cpu()
            for w, key in enumerate(keys):
                out[key].append(lp[w, :batch['slot_len'][w]])
            i = j
    return out

def run_inference(models, eps, n_perm=1, beam=16, topk=8, seed=0):
    models = models if isinstance(models, (list, tuple)) else [models]
    runs = episode_runs(models, eps, n_perm=n_perm, seed=seed)
    preds = {}
    for e in eps:
        for q in e['queries']:
            w_in = q['input'][-1]; lps = runs[q['qid']]
            cands = []
            for lp in lps:
                for s, _ in ctc_prefix_beam(lp.numpy(), beam=beam)[:topk]:
                    if s and s != w_in and s not in cands:
                        cands.append(s)
            if cands:
                sc = torch.logsumexp(ctc_score(lps, cands), 0).tolist()
                ranked = [c for _, c in sorted(zip(sc, cands), key=lambda x: -x[0])]
            else:
                ranked = []
            fb = [charsub_predict(e['support'], q['input']), w_in + 'a']
            ranked = (ranked + [x for x in fb if x not in ranked])[:2]
            preds[q['qid']] = ranked
    return preds

# %% [markdown]
# ## 7. Training (checkpoint tiap 15 menit + resume otomatis)
# * `last.pt` berisi model, optimizer, scaler, step, RNG, dan riwayat. `best.pt` (bobot saja) disimpan bila CV subset holdout naik.
# * `total_steps` ditentukan sekali dari benchmark kecepatan GPU agar jadwal cosine selesai dalam `hours`.

# %%
def lr_at(step, total):
    if step < CFG['warmup']:
        return CFG['lr'] * (step + 1) / CFG['warmup']
    p = min(1.0, (step - CFG['warmup']) / max(1, total - CFG['warmup']))
    return CFG['lr'] * (CFG['min_lr_ratio'] + (1 - CFG['min_lr_ratio']) * 0.5 * (1 + math.cos(math.pi * p)))

def make_opt(model):
    dec = [p for n, p in model.named_parameters() if p.dim() >= 2 and not n.startswith(FEATS)]
    ids = set(id(p) for p in dec)
    nod = [p for p in model.parameters() if id(p) not in ids]
    return torch.optim.AdamW([{'params': dec, 'weight_decay': CFG['wd']}, {'params': nod, 'weight_decay': 0.0}],
                             lr=CFG['lr'], betas=(0.9, 0.95), fused=True)

def new_model(cfg):
    return EncoderCTC(cfg['d_model'], cfg['n_layers'], cfg['n_heads'], dropout=cfg.get('dropout', 0.0)).to(DEVICE)

def train_step(model, opt, scaler, sampler, step, total, want_acc=False):
    for g in opt.param_groups:
        g['lr'] = lr_at(step, total)
    batch, _ = collate(get_batch(sampler, CFG['tokens_per_batch']))
    b = to_dev(batch)
    with amp_ctx():
        loss, lp = model.loss(b)
    opt.zero_grad(set_to_none=True)
    if scaler:
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip']); scaler.step(opt); scaler.update()
    else:
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip']); opt.step()
    acc = float('nan')
    if want_acc:
        lpc = lp.detach().float().cpu(); tl = batch['tgt_len']; offs = np.concatenate([[0], np.cumsum(tl)])
        hits = [greedy_ctc(lpc[i], batch['slot_len'][i]) == ''.join(CHARS[c - 1] for c in batch['tgt'][offs[i]:offs[i + 1]])
                for i in range(len(tl))]
        acc = float(np.mean(hits))
    return loss.item(), acc, int(batch['lens'].sum())

def benchmark_sec_per_step(n=20, warm=5):
    seed_everything(SEED)
    model = new_model(CFG); opt = make_opt(model)
    scaler = torch.amp.GradScaler('cuda') if AMP == torch.float16 else None
    sampler = EpisodeSampler(TRAIN_ROWS, seed=999, max_queries=CFG['max_queries'], w_prev=CFG['w_prev'])
    for i in range(n + warm):
        if i == warm:
            torch.cuda.synchronize(); t0 = time.time()
        train_step(model, opt, scaler, sampler, 100, 10**6)
    torch.cuda.synchronize(); sps = (time.time() - t0) / n
    del model, opt; torch.cuda.empty_cache()
    return sps

def save_ckpt(path, model, opt=None, scaler=None, sampler=None, state=None):
    st = dict(model=model.state_dict(), model_cfg=model.cfg, arch=model.arch, state=state)
    if opt is not None:
        st.update(opt=opt.state_dict(), scaler=scaler.state_dict() if scaler else None,
                  rng=dict(py=random.getstate(), np=np.random.get_state(), sampler=sampler.rng.get_state(),
                           torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()))
    torch.save(st, path + '.tmp'); os.replace(path + '.tmp', path)

def plot_progress(hist, show=False):
    tr = pd.DataFrame(hist['train']); ev = pd.DataFrame(hist['eval'])
    if len(tr):
        save_plot_data(f'{EXP}_train_loss', tr)
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        ax[0].plot(tr.step, tr.loss, lw=.8, alpha=.5, label='train CTC loss')
        ax[0].plot(tr.step, tr.loss.rolling(20, min_periods=1).mean(), lw=1.5, label='smoothed')
        if len(ev):
            ax[0].plot(ev.step, ev.val_loss, 'o-', label='val loss (holdout)')
        ax[0].set_yscale('log'); ax[0].set_xlabel('step'); ax[0].legend(); ax[0].set_title('train/val CTC loss')
        ax[1].plot(tr.step, tr.word_acc); ax[1].set_xlabel('step'); ax[1].set_title('greedy word accuracy (train batch)')
        save_plot(f'{EXP}_train_loss_curve', fig, show)
    if len(ev):
        save_plot_data(f'{EXP}_cv_vs_step', ev)
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        for c, l in (('acc_T', 'CV-T'), ('acc_TR', 'CV-TR'), ('cv', 'CV combined')):
            ax.plot(ev.step, ev[c], 'o-', label=l)
        ax.set_xlabel('step'); ax.set_ylabel('Acc@2'); ax.set_title('holdout CV during training'); ax.legend()
        save_plot(f'{EXP}_cv_acc2_vs_step', fig, show)

@torch.no_grad()
def val_loss(model, sampler, n=10):
    model.eval(); tot = 0.0
    for _ in range(n):
        b = to_dev(collate(get_batch(sampler, CFG['tokens_per_batch']))[0])
        with amp_ctx():
            tot += model.loss(b)[0].item()
    model.train()
    return tot / n

def load_weights(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    assert ck.get('arch') == EncoderCTC.arch, f'{path} is not an encoder-only checkpoint'
    m = EncoderCTC(**ck['model_cfg']).to(DEVICE); m.load_state_dict(ck['model'])
    return m, ck

def stage_done(exp):
    d = f'{WORK_DIR}/ckpt/{exp}'
    if not os.path.exists(f'{d}/last.pt'):
        return os.path.exists(f'{d}/best.pt')
    st = torch.load(f'{d}/last.pt', map_location='cpu', weights_only=False)['state']
    return st['step'] >= st['total_steps']

def train(stage):
    global CFG, EXP
    CFG, EXP = stage_cfg(stage), stage['exp']
    ckd = f'{WORK_DIR}/ckpt/{EXP}'; os.makedirs(ckd, exist_ok=True)
    last, best_p = f'{ckd}/last.pt', f'{ckd}/best.pt'
    log(f'=== STAGE {EXP}: {CFG}')
    sseed = SEED + 1000 * STAGES.index(stage)
    model = new_model(CFG)
    scaler = torch.amp.GradScaler('cuda') if AMP == torch.float16 else None
    sampler = EpisodeSampler(TRAIN_ROWS, seed=sseed, p_tlike=CFG['p_tlike'], max_queries=CFG['max_queries'], w_prev=CFG['w_prev'])
    vs = EpisodeSampler({t: [(r, i, o) for r, (i, o) in enumerate(M[t])] for t in SPLIT['holdout'][:CFG['eval_T']]},
                        seed=123, p_tlike=1.0, max_queries=5, w_prev=CFG['w_prev'])
    eval_eps = val_episodes(0, CFG['eval_T'], CFG['eval_TR'])
    if os.path.exists(last):
        st = torch.load(last, map_location=DEVICE, weights_only=False)
        model.load_state_dict(st['model']); opt = make_opt(model); opt.load_state_dict(st['opt'])
        if scaler and st['scaler']:
            scaler.load_state_dict(st['scaler'])
        S = st['state']
        random.setstate(st['rng']['py']); np.random.set_state(st['rng']['np']); sampler.rng.set_state(st['rng']['sampler'])
        torch.set_rng_state(st['rng']['torch'].cpu()); torch.cuda.set_rng_state_all([s.cpu() for s in st['rng']['cuda']])
        log(f"RESUME from step {S['step']} / {S['total_steps']} (best CV {S['best']:.4f})")
    else:
        sps = benchmark_sec_per_step()
        total = int(CFG['hours'] * 3600 * 0.92 / sps)
        S = dict(step=0, total_steps=total, best=-1.0, hist=dict(train=[], eval=[]), cfg=CFG, train_sec=0.0)
        log(f"benchmark {sps:.3f}s/step -> total_steps {total} for {CFG['hours']}h")
        seed_everything(sseed)
        model = new_model(CFG); opt = make_opt(model)
        log(f'model: {model.n_params() / 1e6:.1f}M parameters (encoder-only, CTC head)')
    if S['step'] >= S['total_steps']:
        log('training already complete'); return S
    model.train(); t_ck = t_log = time.time(); run = [0.0, [], 0, 0]
    t_sess = time.time()

    def evaluate():
        vl = val_loss(model, vs)
        preds = run_inference(model, eval_eps, n_perm=1, beam=8, topk=6)
        r, _ = score(preds, eval_eps); model.train()
        S['hist']['eval'].append(dict(step=S['step'], val_loss=vl, **r))
        log(f"EVAL step {S['step']}: val_loss {vl:.4f} | CV-T {r['acc_T']:.4f} CV-TR {r['acc_TR']:.4f} CV {r['cv']:.4f}")
        if r['cv'] > S['best']:
            S['best'] = r['cv']; save_ckpt(best_p, model, state=dict(S, hist=None))
            save_ckpt(last, model, opt, scaler, sampler, S)
            log(f'  new best -> {best_p}')

    while S['step'] < S['total_steps']:
        loss, acc, ntok = train_step(model, opt, scaler, sampler, S['step'], S['total_steps'], want_acc=S['step'] % 10 == 0)
        S['step'] += 1; run[0] += loss; run[2] += ntok; run[3] += 1
        if acc == acc:
            run[1].append(acc)
        if S['step'] % 200 == 0:
            dt = time.time() - t_log
            S['hist']['train'].append(dict(step=S['step'], loss=run[0] / run[3], word_acc=float(np.mean(run[1])) if run[1] else 0.0))
            log(f"step {S['step']}/{S['total_steps']} loss {run[0] / run[3]:.4f} word_acc {S['hist']['train'][-1]['word_acc']:.4f} "
                f"lr {lr_at(S['step'], S['total_steps']):.2e} {run[2] / dt / 1e3:.1f}k tok/s")
            run = [0.0, [], 0, 0]; t_log = time.time()
        if S['step'] % CFG['eval_every'] == 0 or S['step'] == S['total_steps']:
            evaluate()
        if (time.time() - t_ck) / 60 > CFG['ckpt_minutes'] or S['step'] == S['total_steps']:
            S['train_sec'] += time.time() - t_sess; t_sess = time.time()
            save_ckpt(last, model, opt, scaler, sampler, S); plot_progress(S['hist']); t_ck = time.time()
            log(f"checkpoint step {S['step']} ({S['train_sec'] / 3600:.2f}h trained)")
    return S

import subprocess, zlib, base64
def run_workers(jobs, poll_min=10):
    """Run this notebook's code as a script in parallel worker processes (one GPU each) and wait for all of them."""
    src = f'{WORK_DIR}/kb_worker_enc.py'
    with open(src, 'w', encoding='utf-8') as f:
        f.write(zlib.decompress(base64.b64decode(KB_SRC_B64)).decode('utf-8'))
    procs = []
    for k, extra in enumerate(jobs):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k % max(1, torch.cuda.device_count())), MPLBACKEND='Agg',
                   TASK3_DATA_DIR=DATA_DIR, KB_NGPU='1', OMP_NUM_THREADS='2', **extra)
        out = open(f"{WORK_DIR}/logs/enc_worker_{extra['KB_CHILD']}_{extra['KB_TAG']}.out", 'w')
        procs.append((subprocess.Popen([sys.executable, src], env=env, cwd=os.getcwd(), stdout=out, stderr=subprocess.STDOUT),
                      out, extra))
        log(f'  worker {k} started on GPU {env["CUDA_VISIBLE_DEVICES"]}: {extra}')
    last = time.time()
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(20)
        if time.time() - last > poll_min * 60:
            last = time.time()
            for p, out, extra in procs:
                lf = f"{WORK_DIR}/logs/enc_run_{extra['KB_CHILD']}_{extra['KB_TAG']}.log"
                tail = open(lf, encoding='utf-8').read().strip().splitlines()[-1:] if os.path.exists(lf) else []
                log(f"  [{extra['KB_TAG']}] {'running' if p.poll() is None else 'exit ' + str(p.returncode)} | {tail[0] if tail else '-'}")
    for p, out, extra in procs:
        out.close()
        msg = f"  worker {extra['KB_TAG']} finished with exit code {p.returncode}"
        if p.returncode != 0:
            msg += ' -> FAILED, last output:\n' + ''.join(open(out.name, encoding='utf-8', errors='replace').readlines()[-25:])
        log(msg)
    return [p.returncode for p, _, _ in procs]

if INFERENCE_ONLY:
    log(f'INFERENCE ONLY: using saved weights {BEST_PT} (no training)')
else:
    _todo = [s for s in STAGES if (TRAIN_ONLY is None or s['exp'] in TRAIN_ONLY) and not stage_done(s['exp'])]
    if TRAIN_ONLY is not None:
        _todo.sort(key=lambda s: TRAIN_ONLY.index(s['exp']))
    if CHILD is None and _todo:
        _par = N_GPU >= 2 and KB_SRC_B64
        while _todo:
            _round = _todo[:N_GPU] if _par else _todo[:1]
            _need = max(s['hours'] for s in _round) * 1.1 + 0.1
            _used = (time.time() - SESSION_T0) / 3600
            if _used + _need > TRAIN_BUDGET_H:
                log(f"training budget: {_used:.2f} h used, next round needs {_need:.2f} h > {TRAIN_BUDGET_H} h -> stop "
                    f"(not trained: {[s['exp'] for s in _todo]})"); break
            _names = [s['exp'] for s in _round]
            log(f"training round on {len(_round)} GPU(s): {_names} ({_used:.2f} h used of {TRAIN_BUDGET_H} h)")
            if _par:
                run_workers([dict(KB_CHILD='train', KB_TAG=e, KB_TRAIN_ONLY=e) for e in _names])
            else:
                train(_round[0])
            _todo = _todo[len(_round):]
        TRAIN_ONLY = []
    for _stage in STAGES:
        if stage_done(_stage['exp']):
            log(f"stage {_stage['exp']} already done -> skipped")
        elif TRAIN_ONLY is not None and _stage['exp'] not in TRAIN_ONLY:
            log(f"stage {_stage['exp']} not trained in this run (TRAIN_ONLY) -> used only if its weights exist")
        else:
            train(_stage)
    CFG, EXP = stage_cfg(STAGES[-1]), FINAL_EXP
    if CHILD == 'train':
        log('training worker done'); sys.exit(0)
for _stage in STAGES:
    _lp = f"{WORK_DIR}/ckpt/{_stage['exp']}/last.pt"
    if os.path.exists(_lp):
        EXP = _stage['exp']
        plot_progress(torch.load(_lp, map_location='cpu', weights_only=False)['state']['hist'], show=True)
EXP = FINAL_EXP

# %% [markdown]
# ## 8. Muat ensemble model encoder
# Mode `train`: `best.pt` tiap stage dikumpulkan menjadi **satu file** `work/kebersamaan_Task3_model_enc.pt`, yaitu file
# yang dikumpulkan ke panitia. Mode `infer`: hanya file itu yang dimuat. Setiap anggota diverifikasi sebagai encoder-only.

# %%
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.benchmark = False
seed_everything(SEED)
BUNDLE = f'{WORK_DIR}/{BUNDLE_NAME}'

def make_bundle(path):
    models = []
    for s in STAGES:
        fp = f"{WORK_DIR}/ckpt/{s['exp']}/best.pt"
        if s['exp'] in ENSEMBLE_EXCLUDE or not os.path.exists(fp):
            log(f'  ensemble member skipped: {fp}'); continue
        ck = torch.load(fp, map_location='cpu', weights_only=False)
        assert ck.get('arch') == EncoderCTC.arch
        models.append(dict(name=s['exp'], arch=ck['arch'], model=ck['model'], model_cfg=ck['model_cfg'],
                           step=ck['state']['step'], subset_cv=ck['state']['best']))
    assert models, 'no trained encoder model found'
    torch.save(dict(models=models), path + '.tmp'); os.replace(path + '.tmp', path)
    return path

def load_bundle(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    out = []
    for it in ck['models']:
        assert it['arch'] == EncoderCTC.arch, f"{it['name']}: not an encoder-only model"
        m = EncoderCTC(**it['model_cfg']).to(DEVICE); m.load_state_dict(it['model']); m.eval(); out.append(m)
        log(f"  loaded {it['name']}: step {it['step']} | subset CV {it['subset_cv']:.4f}")
    return out

if not INFERENCE_ONLY:
    BEST_PT = make_bundle(BUNDLE)
MODELS = load_bundle(BEST_PT)
assert all(isinstance(m, EncoderCTC) for m in MODELS)
assert not any('decoder' in type(mod).__name__.lower() for m in MODELS for mod in m.modules())
log(f'ensemble of {len(MODELS)} encoder-only model(s) from {BEST_PT} | inference settings {INFER}')

# %% [markdown]
# ## 9. Laporan CV dengan pengaturan terpilih (holdout 300-399 + TR-sim 300-399)

# %%
REPORT_EPS = val_episodes(300, 100, 100) if not SMOKE else val_episodes(30, 10, 10)
t0 = time.time()
p = run_inference(MODELS, REPORT_EPS, **INFER)
REPORT, qrep = score(p, REPORT_EPS)
log(f"REPORT CV: T {REPORT['acc_T']:.4f} | TR {REPORT['acc_TR']:.4f} | combined {REPORT['cv']:.4f} ({time.time() - t0:.0f}s)")
save_plot_data('enc_cv_report_queries', qrep)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].bar(['CV-T', 'CV-TR', 'CV'], [REPORT['acc_T'], REPORT['acc_TR'], REPORT['cv']], color=['C0', 'C1', 'C2'])
ax[0].set_ylabel('Acc@2'); ax[0].set_title('CV per tipe (T vs TR)')
bn = qrep.groupby('n_words').hit.mean(); ax[1].bar(bn.index, bn.values); ax[1].set_xlabel('words in query'); ax[1].set_title('CV per panjang query')
save_plot('enc_cv_per_type', fig)

# %% [markdown]
# ## 10. Inferensi test → `submission.csv`

# %%
TEST_EPS = test_episodes()
log(f'test: {len(TEST_EPS)} machines, {sum(len(e["queries"]) for e in TEST_EPS)} queries, settings {INFER}')
t0 = time.time()
preds = run_inference(MODELS, TEST_EPS, **INFER)
log(f'test inference done in {(time.time() - t0) / 60:.1f} min')

sub = pd.DataFrame({'row_id': sample_sub.row_id})
sub['pred_1'] = [preds[r][0] for r in sub.row_id]
sub['pred_2'] = [preds[r][1] for r in sub.row_id]
assert list(sub.columns) == ['row_id', 'pred_1', 'pred_2'] and sub.row_id.is_unique and len(sub) == len(sample_sub)
assert set(sub.row_id) == set(sample_sub.row_id)
assert (sub.pred_1.str.strip() != '').all() and (sub.pred_2.str.strip() != '').all()
out = f'{WORK_DIR}/submission_enc.csv'
sub.to_csv(out, index=False)
if IN_KAGGLE:
    sub.to_csv('/kaggle/working/submission.csv', index=False)
_tag = f"enc_m{len(MODELS)}_p{INFER['n_perm']}"
sub.to_csv(f"{WORK_DIR}/submissions/submission_{datetime.date.today().isoformat()}_{_tag}.csv", index=False)
json.dump(dict(model_file=BEST_PT, n_models=len(MODELS), arch=EncoderCTC.arch, infer=INFER, cv=REPORT, date=str(datetime.datetime.now())),
          open(f"{WORK_DIR}/submissions/submission_{datetime.date.today().isoformat()}_{_tag}.json", 'w'), indent=1)
log(f'SAVED {out} | rows {len(sub)} | format OK | local CV {REPORT["cv"]:.4f}')
sub.head()
