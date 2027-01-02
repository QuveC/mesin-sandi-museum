# %% [markdown]
# # kebersamaan — Task 3 "Mesin Sandi Museum" (Datavidia ARKAV 11.0)
#
# **Satu notebook, end-to-end di Google Colab (T4):** setup → data → validasi → training transformer
# (checkpoint + resume otomatis) → inferensi + test-time training → **`submission.csv`**.
#
# ### Cara menjalankan
# 1. Letakkan `train.csv`, `test.csv`, `sample_submission.csv` di `MyDrive/task-3/`.
# 2. Runtime → Change runtime type → **T4 GPU**. Lalu **Run all**.
# 3. Jika Colab terputus, **Run all lagi**. Training lanjut dari `last.pt` dan inferensi lanjut dari prediksi
#    yang sudah tersimpan. Semua state disimpan di `MyDrive/task-3/work/`.
# 4. Hasil akhir: `MyDrive/task-3/work/submission.csv` (format `row_id,pred_1,pred_2`).
# 5. **Tanpa train ulang (untuk juri):** cukup sediakan file model yang dikumpulkan (`best.pt` atau
#    `kebersamaan_Task3_model.pt`) di samping notebook / di folder data, atau isi `MODEL_PATH`. Bila hanya bobot itu yang ada
#    (tanpa `last.pt`), notebook otomatis masuk mode **inference-only** dan tidak melatih ulang.
#
# ### Ringkasan pendekatan
# * **Temuan data (EDA hanya pada train):** setiap mesin adalah *transducer kausal deterministik*. Sandi kata ke-j hanya
#   bergantung pada kata 0..j kalimat itu (konsisten 100% pada 32k grup prefiks), dan state di-reset tiap kalimat.
#   Baris 00-07 = kalimat panjang (seperti support test), baris 08-12 = kalimat pendek (seperti query test).
#   Di train, kata terakhir baris pendek **tidak pernah** muncul di baris panjang mesin yang sama (0%), jadi model harus menggeneralisasi
#   aturan mesin ke kata baru. Baseline lookup = 0,00 dan substitusi huruf = 0,10 (CV lokal).
# * **Model:** transformer decoder-only char-level (RoPE, RMSNorm, SwiGLU) dilatih **dari nol** sebagai *in-context learner*.
#   Satu episode = baris-baris asli satu mesin dalam format **interleaved** `kata_in > kata_out |` (alignment per kata gratis)
#   plus baris query `<q> w1 , w2 , ... wn > sandi_wn |`. Loss pada semua huruf output (setiap baris dikondisikan pada
#   baris sebelumnya) dan sandi kata terakhir query.
# * **Augmentasi:** hanya resampling subset dan urutan baris **asli** dalam satu `task_id`. Tidak ada data sintetis atau eksternal.
# * **Inferensi:** beam search untuk sandi kata terakhir, self-consistency atas beberapa urutan support, dan
#   **test-time training** (fine-tune singkat per mesin pada episode leave-one-out dari baris support mesin itu sendiri,
#   lalu bobot dikembalikan). Semua otomatis, seed tetap, prosedur identik untuk setiap mesin.
#   Pengaturan dipilih dengan **CV lokal**, bukan leaderboard.
# * **Validasi:** 1.500 mesin holdout tidak pernah dilatih (T-sim: 6 baris panjang sebagai support, 5 baris pendek sebagai query)
#   dan 1.500 baris TR-sim dikeluarkan dari training (mesin dikenal, kalimat baru). CV = (4250·T + 450·TR)/4700.
#
# ### Kepatuhan aturan
# Prediksi hanya dari model/kode. Tidak ada aturan per `task_id`, tidak ada inspeksi manual test, tidak ada LLM/AutoML,
# dan model dilatih dari nol. EDA hanya pada train. Dari test hanya dipakai daftar `task_id` TR (agar mesin itu tetap
# di training) dan baris support sebagai input inferensi/TTT. Seed dipakai untuk semua randomness.
#
# ### Referensi
# Vaswani et al. 2017 (Transformer) · Su et al. 2021 RoPE (arXiv:2104.09864) · Shazeer 2020 GLU variants (arXiv:2002.05202) ·
# Zhang & Sennrich 2019 RMSNorm · Akyürek et al. 2024 Test-Time Training for abstract reasoning (arXiv:2411.07279) ·
# Wang et al. 2022 Self-Consistency (arXiv:2203.11171). Seluruh kode ditulis sendiri dengan PyTorch.

# %% [markdown]
# ## 0. Setup: Drive, path, salin data ke disk lokal, seed

# %%
import os, sys, json, math, time, random, shutil, datetime, collections
from collections import Counter, defaultdict
from contextlib import nullcontext
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # deterministic cuBLAS (must be set before CUDA starts)

try:
    from google.colab import drive  # type: ignore
    drive.mount('/content/drive')
    DATA_DIR = '/content/drive/MyDrive/task-3'
    IN_COLAB = True
except ImportError:  # local / Kaggle run: find the folder that contains train.csv
    import glob
    IN_COLAB = False
    _cands = ([os.environ.get('TASK3_DATA_DIR')]
              + [os.path.abspath(os.path.join(os.getcwd(), *(['..'] * k))) for k in range(5)]
              + [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)])
    DATA_DIR = next(p for p in _cands if p and os.path.exists(os.path.join(p, 'train.csv')))
WORK_DIR = f'{DATA_DIR}/work'
try:
    os.makedirs(WORK_DIR, exist_ok=True); open(f'{WORK_DIR}/.write_test', 'w').close()
except OSError:  # read-only data folder (e.g. /kaggle/input) -> write outputs next to the notebook
    WORK_DIR = os.path.abspath('work')
for d in ('', '/plots', '/plots/data', '/ckpt', '/logs', '/submissions'):
    os.makedirs(WORK_DIR + d, exist_ok=True)
LOCAL = '/content/data' if IN_COLAB else DATA_DIR
if IN_COLAB:
    os.makedirs(LOCAL, exist_ok=True)
    for f in ('train.csv', 'test.csv', 'sample_submission.csv'):
        if not os.path.exists(f'{LOCAL}/{f}'):
            shutil.copy(f'{DATA_DIR}/{f}', f'{LOCAL}/{f}')
SMOKE = os.environ.get('KB_SMOKE') == '1'   # tiny local pipeline test only; never set on Colab
print('DATA_DIR', DATA_DIR, '| WORK_DIR', WORK_DIR, '| SMOKE', SMOKE)

# %%
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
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
AMP = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16   # T4 -> fp16 + GradScaler
torch.backends.cuda.matmul.allow_tf32 = True
print(f'GPU {GPU} ({GPU_MEM:.0f} GB) | AMP {AMP} | torch {torch.__version__}')

PLOT_DIR = f'{WORK_DIR}/plots'
def save_plot(name, fig=None, show=True):
    """Simpan figure ke Drive (PNG 150 dpi + PDF), lalu tampilkan & tutup."""
    fig = fig or plt.gcf()
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{PLOT_DIR}/{name}.{ext}', dpi=150, bbox_inches='tight')
    if show: plt.show()
    plt.close(fig)

def save_plot_data(name, df):
    df.to_csv(f'{PLOT_DIR}/data/{name}.csv', index=False)

LOG_FILE = f'{WORK_DIR}/logs/notebook_run.log'
def log(msg):
    line = f"{datetime.datetime.now().strftime('%m-%d %H:%M:%S')} | {msg}"
    print(line, flush=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

# %% [markdown]
# ## 1. Konfigurasi
# Semua angka di bawah dipilih berdasarkan CV lokal. `TRAIN_HOURS` adalah anggaran training total. Saat resume, jadwal LR
# tetap sama karena `total_steps` disimpan di checkpoint.

# %%
EXP = 'kebersamaan_v1'
TRAIN_HOURS = 6.0            # total training budget on T4 (resumable across sessions)
SKIP_TRAINING = False        # True = never train, only load best.pt (inference-only run)
MODEL_PATH = None            # path to the submitted .pt -> inference only. None = WORK_DIR/ckpt/<EXP>/best.pt (or auto-found)
CFG = dict(
    d_model=512, n_layers=8, n_heads=8,                    # ~26M parameters
    lr=5e-4, min_lr_ratio=0.05, wd=0.1, warmup=1000, grad_clip=1.0,
    tokens_per_batch=24000 if GPU_MEM > 12 else 12000,     # tokens per optimizer step (dynamic padding)
    p_tlike=0.5, max_queries=3,                            # episode sampling regimes
    eval_every=2000, eval_T=200, eval_TR=200, eval_beam=4, ckpt_minutes=15,
)
# Inference settings chosen on local CV (holdout, 100 T-sim + 100 TR-sim machines):
#   beam 2 -> 4: +2.5 pts | test-time training 20 steps lr 1e-4: +4.2 pts (lr 3e-4 was worse)
#   deterministic TTT keeps the gain (TR-sim 0.363 -> 0.450); capping TTT episodes at 7 rows: same 0.450, faster
INFER = dict(beam=4, n_perm=1, ttt_steps=20, ttt_lr=1e-4, ttt_batch=8, ttt_max_rows=7)
AUTO_TUNE = False            # True = re-check n_perm / TTT steps on a holdout subset (costs ~30 min of T4)
INFER_BUDGET_HOURS = 2.0     # max time allowed for the 1000 test machines
if SMOKE:
    CFG.update(d_model=128, n_layers=2, n_heads=2, tokens_per_batch=6000, warmup=20, eval_every=100,
               eval_T=20, eval_TR=20, ckpt_minutes=1)
    TRAIN_HOURS, EXP = 0.03, 'smoke_nb'
    INFER.update(ttt_steps=2)
CKPT_DIR = f'{WORK_DIR}/ckpt/{EXP}'
os.makedirs(CKPT_DIR, exist_ok=True)
LAST_PT = f'{CKPT_DIR}/last.pt'
if MODEL_PATH is None and not os.path.exists(f'{CKPT_DIR}/best.pt'):
    import glob
    _found = [p for p in ['best.pt', 'kebersamaan_Task3_model.pt', f'{DATA_DIR}/best.pt', f'{DATA_DIR}/kebersamaan_Task3_model.pt']
              + glob.glob('/kaggle/input/**/best.pt', recursive=True) + glob.glob('/kaggle/input/**/kebersamaan_Task3_model.pt', recursive=True)
              if os.path.exists(p)]
    MODEL_PATH = _found[0] if _found else None
BEST_PT = MODEL_PATH or f'{CKPT_DIR}/best.pt'
# Never retrain when only the submitted weights are present (no training state last.pt) -> inference only.
INFERENCE_ONLY = SKIP_TRAINING or MODEL_PATH is not None or (os.path.exists(BEST_PT) and not os.path.exists(LAST_PT))
print(EXP, CFG, INFER, '| INFERENCE_ONLY =', INFERENCE_ONLY, '| model:', BEST_PT)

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
    """Short rows whose last word never appears in the other rows (as in the test design)."""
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
# ### Plot EDA ringkas (hanya train): panjang kalimat per kelompok baris

# %%
nw = train_df.input.str.split().str.len(); ri = train_df.row_id.str[-2:].astype(int)
dist = pd.DataFrame({
    'train rows 00-07 (long)': nw[ri < 8].value_counts(normalize=True),
    'train rows 08-12 (short)': nw[ri >= 8].value_counts(normalize=True),
}).fillna(0).sort_index()
save_plot_data('nb_eda_sentence_words', dist.reset_index())
ax = dist.plot.bar(figsize=(9, 3.5), width=0.8); ax.set_xlabel('words per sentence'); ax.set_ylabel('fraction')
ax.set_title('Train: rows 00-07 are long (5-8 words), rows 08-12 are short (1-7 words)')
save_plot('nb_eda_sentence_words', ax.figure)
wl = np.array([len(w) for x in train_df.input for w in x.split()]); ol = np.array([len(w) for x in train_df.output for w in x.split()])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.3))
ax[0].hist(wl, bins=np.arange(0.5, 22), alpha=.6, density=True, label='input'); ax[0].hist(ol, bins=np.arange(0.5, 22), alpha=.6, density=True, label='output')
ax[0].legend(); ax[0].set_title('word length'); ax[1].hist(ol / wl, bins=np.linspace(0, 3.5, 71), color='C2'); ax[1].set_yscale('log')
ax[1].set_title(f'len(out)/len(in): {np.mean(ol == wl):.1%} same length')
save_plot('nb_eda_len_ratio_hist', fig)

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
    """Fallback only: context-free letter substitution learned from same-length support words."""
    m = defaultdict(Counter)
    for I, O in support:
        for a, b in zip(I, O):
            if len(a) == len(b):
                for x, y in zip(a, b):
                    m[x][y] += 1
    w = query_words[-1]
    return ''.join(m[c].most_common(1)[0][0] if c in m else c for c in w)

# %% [markdown]
# ## 4. Tokenisasi & episode
# ```
# FULL  : <s> k i w o > k r w r | n u d a m > n j d j m | ... </s>      (support; target = huruf output dan '|')
# QUERY : <q> n i p u , o r a , e s k u n l a > n s o k o d n l d |     (target = sandi kata terakhir)
# ```
# Fitur per token: tipe (huruf input / `>` / huruf output / `|`), indeks kata dalam kalimat, posisi huruf dalam kata.

# %%
PAD, BOS, SOS, EOS, GT, BAR, QS, COMMA = range(8)
C0 = 8
CHARS = 'abcdefghijklmnopqrstuvwxyz'
VOCAB = C0 + 26
T_SPEC, T_IN, T_GT, T_OUT, T_BAR = range(5)
MAX_WIDX, MAX_CPOS = 15, 31
OUT_TOKENS = np.array([C0 + i for i in range(26)] + [BAR])
BAR_IDX = 26

class Seq:
    __slots__ = ('tok', 'typ', 'widx', 'cpos', 'tgt')
    def __init__(self):
        self.tok, self.typ, self.widx, self.cpos, self.tgt = [], [], [], [], []
    def add(self, tok, typ, widx, cpos, tgt=False):
        self.tok.append(tok); self.typ.append(typ); self.widx.append(min(widx, MAX_WIDX))
        self.cpos.append(min(cpos, MAX_CPOS)); self.tgt.append(tgt)
    def extend(self, o):
        for a in ('tok', 'typ', 'widx', 'cpos', 'tgt'):
            getattr(self, a).extend(getattr(o, a))
    def arrays(self):
        return tuple(np.array(getattr(self, a), np.int64) for a in ('tok', 'typ', 'widx', 'cpos')) + (np.array(self.tgt, bool),)

def add_in(s, w, j):
    for i, c in enumerate(w):
        s.add(C0 + ord(c) - 97, T_IN, j + 1, i)

def add_out(s, o, j, tgt=True, close=True):
    for i, c in enumerate(o):
        s.add(C0 + ord(c) - 97, T_OUT, j + 1, i, tgt)
    if close:
        s.add(BAR, T_BAR, j + 1, len(o), tgt)

def encode_full(I, O, tgt=True):
    s = Seq(); s.add(SOS, T_SPEC, 0, 0)
    for j, (a, b) in enumerate(zip(I, O)):
        add_in(s, a, j); s.add(GT, T_GT, j + 1, len(a)); add_out(s, b, j, tgt)
    s.add(EOS, T_SPEC, 0, 0)
    return s

def encode_query_prefix(I):
    s = Seq(); s.add(QS, T_SPEC, 0, 0); n = len(I)
    for j, a in enumerate(I):
        add_in(s, a, j)
        if j < n - 1:
            s.add(COMMA, T_SPEC, j + 1, len(a))
    s.add(GT, T_GT, n, len(I[-1]))
    return s

def encode_query(I, last_out, tgt=True):
    s = encode_query_prefix(I); add_out(s, last_out, len(I) - 1, tgt)
    return s

def encode_support_prefix(support):
    s = Seq(); s.add(BOS, T_SPEC, 0, 0)
    for I, O in support:
        s.extend(encode_full(I, O, tgt=False))
    return s

def join_parts(parts):
    s = Seq(); s.add(BOS, T_SPEC, 0, 0)
    for p in parts:
        s.extend(p)
    return s.arrays()

class EpisodeSampler:
    """Episode = original rows of ONE machine, random subset & order (no synthetic data).
    T-like regime (p_tlike): 4-8 long rows as FULL support, short rows as QUERY rows.
    General regime: 5..n-1 random rows as support, remaining rows as queries.
    Query rows are restricted to rows whose last word is absent from the support (as in test)."""
    def __init__(self, rows_by_task, seed=0, p_tlike=0.5, max_queries=3):
        self.tasks = sorted(rows_by_task); self.rows = rows_by_task
        self.rng = np.random.RandomState(seed); self.p_tlike = p_tlike; self.max_queries = max_queries
        self.cache_f, self.cache_q = {}, {}
        self.pending = None
    def _full(self, t, r, I, O):
        if (t, r) not in self.cache_f:
            self.cache_f[(t, r)] = encode_full(I, O)
        return self.cache_f[(t, r)]
    def _qry(self, t, r, I, O):
        if (t, r) not in self.cache_q:
            self.cache_q[(t, r)] = encode_query(I, O[-1])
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
        q_i = list(rng.choice(cand, nq, replace=False)) if nq else []
        parts = [self._full(t, *rows[i]) for i in sup_i] + [self._qry(t, *rows[i]) for i in q_i]
        return join_parts(parts)

def collate(eps, mult=8):
    L = (max(len(e[0]) for e in eps) + mult - 1) // mult * mult
    B = len(eps)
    out = [np.zeros((B, L), np.int64) for _ in range(4)]
    lab = np.full((B, L), -100, np.int64)
    for b, (tk, ty, wi, cp, tg) in enumerate(eps):
        n = len(tk)
        for k, a in enumerate((tk, ty, wi, cp)):
            out[k][b, :n] = a
        lab[b, :n - 1] = np.where(tg[1:], tk[1:], -100)   # predict next token where it is a target
    return out + [lab]

def get_batch(sampler, budget):
    eps = [sampler.sample()]; mx = len(eps[0][0])
    while True:
        e = sampler.sample(); m = max(mx, len(e[0]))
        if (len(eps) + 1) * m > budget:
            sampler.pending = e
            return eps
        eps.append(e); mx = m

_s = EpisodeSampler(TRAIN_ROWS, seed=0)
_e = _s.sample()
print('example episode length', len(_e[0]), '| first tokens:',
      ''.join(CHARS[t - C0] if t >= C0 else ['<pad>', '<bos>', ' <s> ', ' </s> ', ' > ', ' | ', ' <q> ', ' , '][t] for t in _e[0][:80]))

# %% [markdown]
# ## 5. Model: transformer decoder-only char-level (dari nol)
# Embedding = token + tipe + indeks kata + posisi huruf, lalu N blok pre-norm (RMSNorm → attention RoPE kausal → SwiGLU).
# Saat inferensi, blok support di-encode sekali (prefix KV-cache) lalu dipakai ulang oleh semua query × beam.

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

class Attention(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False); self.o = nn.Linear(d, d, bias=False)
    def _qkv(self, x, cos, sin):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v
    def forward(self, x, cos, sin, return_kv=False):
        B, L, D = x.shape
        q, k, v = self._qkv(x, cos, sin)
        y = self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, L, D))
        return (y, (k, v)) if return_kv else y
    def forward_cont(self, x, cos, sin, pk, pv):
        N, Lq, D = x.shape
        q, k, v = self._qkv(x, cos, sin); Lp = pk.shape[2]
        K = torch.cat([pk.expand(N, -1, -1, -1), k], 2); V_ = torch.cat([pv.expand(N, -1, -1, -1), v], 2)
        mask = torch.ones(Lq, Lp + Lq, dtype=torch.bool, device=x.device)
        mask[:, Lp:] = torch.tril(torch.ones(Lq, Lq, dtype=torch.bool, device=x.device))
        return self.o(F.scaled_dot_product_attention(q, K, V_, attn_mask=mask).transpose(1, 2).reshape(N, Lq, D))

class Block(nn.Module):
    def __init__(self, d, h, hidden):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d); self.attn = Attention(d, h)
        self.w1 = nn.Linear(d, hidden, bias=False); self.w3 = nn.Linear(d, hidden, bias=False); self.w2 = nn.Linear(hidden, d, bias=False)
    def mlp(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
    def forward(self, x, cos, sin, return_kv=False):
        if return_kv:
            a, kv = self.attn(self.n1(x), cos, sin, True); x = x + a
            return x + self.mlp(self.n2(x)), kv
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.mlp(self.n2(x))
    def forward_cont(self, x, cos, sin, pk, pv):
        x = x + self.attn.forward_cont(self.n1(x), cos, sin, pk, pv)
        return x + self.mlp(self.n2(x))

class CipherLM(nn.Module):
    def __init__(self, d_model=512, n_layers=8, n_heads=8, max_len=4096):
        super().__init__()
        self.cfg = dict(d_model=d_model, n_layers=n_layers, n_heads=n_heads, max_len=max_len)
        hidden = int(math.ceil(d_model * 8 / 3 / 64) * 64)
        self.tok = nn.Embedding(VOCAB, d_model); self.typ = nn.Embedding(5, d_model)
        self.widx = nn.Embedding(MAX_WIDX + 1, d_model); self.cpos = nn.Embedding(MAX_CPOS + 1, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, hidden) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model); self.head = nn.Linear(d_model, VOCAB, bias=False)
        cos, sin = rope_cache(max_len, d_model // n_heads)
        self.register_buffer('cos', cos, persistent=False); self.register_buffer('sin', sin, persistent=False)
        for n, p in self.named_parameters():
            if p.dim() >= 2:
                std = 0.02 / math.sqrt(2 * n_layers) if n.endswith(('o.weight', 'w2.weight')) else 0.02
                nn.init.normal_(p, std=std)
    def embed(self, tk, ty, wi, cp):
        return self.tok(tk) + self.typ(ty) + self.widx(wi) + self.cpos(cp)
    def forward(self, tk, ty, wi, cp, labels):
        L = tk.shape[1]; x = self.embed(tk, ty, wi, cp)
        for b in self.blocks:
            x = b(x, self.cos[:L], self.sin[:L])
        x = self.norm(x); sel = labels >= 0
        logits = self.head(x[sel]).float(); tgt = labels[sel]
        return F.cross_entropy(logits, tgt), (logits.argmax(-1) == tgt).float().mean()
    @torch.no_grad()
    def prefix_kv(self, tk, ty, wi, cp):
        L = tk.shape[1]; x = self.embed(tk, ty, wi, cp); kvs = []
        for b in self.blocks:
            x, kv = b(x, self.cos[:L], self.sin[:L], True); kvs.append(kv)
        return kvs
    @torch.no_grad()
    def forward_cont(self, kvs, tk, ty, wi, cp):
        Lp, Lq = kvs[0][0].shape[2], tk.shape[1]; x = self.embed(tk, ty, wi, cp)
        for b, (pk, pv) in zip(self.blocks, kvs):
            x = b.forward_cont(x, self.cos[Lp:Lp + Lq], self.sin[Lp:Lp + Lq], pk, pv)
        return self.head(self.norm(x))

def amp_ctx():
    return torch.autocast('cuda', dtype=AMP)

_m = CipherLM(CFG['d_model'], CFG['n_layers'], CFG['n_heads'])
print(f"parameters: {sum(p.numel() for p in _m.parameters()) / 1e6:.2f}M"); del _m

# %% [markdown]
# ## 6. Decoding: beam search sandi kata terakhir + self-consistency + top-2
# Untuk setiap query, prefix `<q> w1 , ... wn >` diberikan, lalu beam search menghasilkan sandi kata terakhir.
# Self-consistency: probabilitas kandidat dirata-rata atas `n_perm` urutan support. Top-2 diambil dari kandidat unik.
# Aturan umum dari statistik train: target tidak pernah sama dengan kata input, jadi kandidat identitas diturunkan ke belakang.

# %%
OUT_TOK_T = torch.tensor(OUT_TOKENS)

def _pad(rows):
    L = max(len(r[0]) for r in rows); N = len(rows)
    out = [np.zeros((N, L), np.int64) for _ in range(4)]; lens = np.zeros(N, np.int64)
    for n, r in enumerate(rows):
        lens[n] = len(r[0])
        for k in range(4):
            out[k][n, :len(r[0])] = r[k]
    return [torch.from_numpy(x).to(DEVICE) for x in out], torch.from_numpy(lens).to(DEVICE)

@torch.no_grad()
def beam_last_word(model, kvs, qps, beam=4, max_len=24):
    Q = len(qps); out_tok = OUT_TOK_T.to(DEVICE)
    hyps = [[((), 0.0)] for _ in range(Q)]; fin = [[] for _ in range(Q)]
    for step in range(max_len + 1):
        batch = [(qi, g, sc) for qi in range(Q) for g, sc in hyps[qi]]
        if not batch:
            break
        rows = []
        for qi, g, sc in batch:
            b = qps[qi]; j = b.widx[-1]; n = len(g)
            rows.append((b.tok + list(g), b.typ + [T_OUT] * n, b.widx + [j] * n, b.cpos + [min(i, MAX_CPOS) for i in range(n)]))
        (tk, ty, wi, cp), lens = _pad(rows)
        logits = model.forward_cont(kvs, tk, ty, wi, cp)
        lp = F.log_softmax(logits[torch.arange(len(rows), device=DEVICE), lens - 1].float()[:, out_tok], -1)
        if step == 0:
            lp[:, BAR_IDX] = -1e9
        if step == max_len:
            lp[:, :BAR_IDX] = -1e9
        tv, ti = lp.topk(beam, -1); tv, ti = tv.cpu().numpy(), ti.cpu().numpy()
        new = [[] for _ in range(Q)]
        for n, (qi, g, sc) in enumerate(batch):
            for v, i in zip(tv[n], ti[n]):
                if i == BAR_IDX:
                    if g:
                        fin[qi].append((g, sc + float(v)))
                else:
                    new[qi].append((g + (int(OUT_TOKENS[i]),), sc + float(v)))
        for qi in range(Q):
            cand = sorted(new[qi], key=lambda x: -x[1])[:beam]; f = sorted(fin[qi], key=lambda x: -x[1])
            if len(f) >= beam and cand and cand[0][1] < f[beam - 1][1]:
                cand = []
            hyps[qi] = cand
    res = []
    for qi in range(Q):
        best = {}
        for g, s in fin[qi]:
            w = ''.join(CHARS[t - C0] for t in g); best[w] = max(best.get(w, -1e18), s)
        res.append(sorted(best.items(), key=lambda x: -x[1]))
    return res

def _dev(seq):
    return [torch.from_numpy(a[None]).to(DEVICE) for a in seq.arrays()[:4]]

@torch.no_grad()
def predict_episode(model, ep, beam=4, n_perm=1, rng=None):
    sup = ep['support']; agg = defaultdict(lambda: defaultdict(float))
    qps = [encode_query_prefix(q['input']) for q in ep['queries']]
    for p in range(n_perm):
        order = list(range(len(sup))) if p == 0 else list(rng.permutation(len(sup)))
        with amp_ctx():
            kvs = model.prefix_kv(*_dev(encode_support_prefix([sup[i] for i in order])))
            res = beam_last_word(model, kvs, qps, beam=beam)
        for q, r in zip(ep['queries'], res):
            for w, s in r:
                agg[q['qid']][w] += math.exp(s) / n_perm
    return {k: sorted(v.items(), key=lambda x: -x[1]) for k, v in agg.items()}

def top2(cands, query_words, support):
    w_in = query_words[-1]
    words = [w for w, _ in cands if w.strip()]
    words = [w for w in words if w != w_in] + [w for w in words if w == w_in]
    for f in (charsub_predict(support, query_words), w_in):
        if f not in words:
            words.append(f)
    p1 = words[0]
    return p1, next((w for w in words[1:] if w != p1), p1)

# %% [markdown]
# ## 7. Test-time training (TTT)
# Per mesin: bobot di-reset ke checkpoint, lalu fine-tune `steps` langkah pada episode leave-one-out yang dibentuk
# **hanya dari baris support mesin itu**. Baris yang ditahan diformat sebagai QUERY dan, bila mungkin, kata terakhirnya
# tidak muncul di baris lain, sama seperti test. Setelah itu query mesin diprediksi. Seed per mesin = f(SEED, indeks).

# %%
def loo_episodes(support, rng, n, max_queries=2, max_rows=None):
    out = []; S = len(support)
    for _ in range(n):
        perm = list(rng.permutation(S))
        if max_rows and S > max_rows:   # long supports (TR: 13 rows) -> random subset of original rows
            perm = perm[:max_rows]
        nq = rng.randint(1, max_queries + 1)
        sup_i, q_i = perm[:-nq], perm[-nq:]
        sw = set(w for k in sup_i for w in support[k][0])
        q_i = [k for k in q_i if support[k][0][-1] not in sw] or q_i[:1]
        out.append(join_parts([encode_full(*support[k]) for k in sup_i] + [encode_query(support[k][0], support[k][1][-1]) for k in q_i]))
    return out

class TTT:
    def __init__(self, model):
        self.model = model
        self.base = {k: v.detach().clone() for k, v in model.state_dict().items()}
    def reset(self):
        self.model.load_state_dict(self.base)
    def adapt(self, support, steps, lr, batch, seed, micro=2, max_rows=None):
        if steps <= 0:
            return
        rng = np.random.RandomState(seed); torch.manual_seed(seed)
        m = self.model; m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024.0) if AMP == torch.float16 else None
        for st in range(steps):
            eps = loo_episodes(support, rng, batch, max_rows=max_rows)
            chunks = [collate(eps[i:i + micro]) for i in range(0, len(eps), micro)]   # micro-batches (memory)
            n_tot = sum(int((c[4] >= 0).sum()) for c in chunks)
            for g in opt.param_groups:
                g['lr'] = lr * min(1.0, (st + 1) / max(1, steps // 5))
            opt.zero_grad(set_to_none=True)
            for c in chunks:   # gradient accumulation == one full batch of `batch` episodes
                tk, ty, wi, cp, lab = [torch.from_numpy(x).to(DEVICE) for x in c]
                w = int((c[4] >= 0).sum()) / n_tot
                # MATH attention backend = deterministic backward (fused kernels use atomics -> run-to-run noise)
                with amp_ctx(), sdpa_kernel(SDPBackend.MATH):
                    loss, _ = m(tk, ty, wi, cp, lab)
                    (scaler.scale(loss * w) if scaler else loss * w).backward()
            if scaler:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()

def run_inference(model, eps, beam=4, n_perm=1, ttt_steps=0, ttt_lr=1e-4, ttt_batch=8, ttt_max_rows=None, seed=SEED,
                  cache_path=None, progress_every=0):
    """Predict every query of `eps` -> {qid: (pred_1, pred_2)}. Optional on-disk cache makes it resumable."""
    done = {}
    if cache_path and os.path.exists(cache_path):
        done = json.load(open(cache_path))
    ttt = TTT(model) if ttt_steps > 0 else None
    model.eval(); t0 = time.time(); new = 0
    for i, ep in enumerate(eps):
        if all(q['qid'] in done for q in ep['queries']):
            continue
        if ttt:
            ttt.reset(); ttt.adapt(ep['support'], ttt_steps, ttt_lr, ttt_batch, seed * 100003 + i, max_rows=ttt_max_rows)
        c = predict_episode(model, ep, beam=beam, n_perm=n_perm, rng=np.random.RandomState(seed * 7919 + i))
        for q in ep['queries']:
            done[q['qid']] = list(top2(c.get(q['qid'], []), q['input'], ep['support']))
        new += 1
        if cache_path and new % 50 == 0:
            json.dump(done, open(cache_path + '.tmp', 'w')); os.replace(cache_path + '.tmp', cache_path)
        if progress_every and new % progress_every == 0:
            el = time.time() - t0
            log(f'  inference {i + 1}/{len(eps)} | {el / new:.2f}s/machine | ETA {(len(eps) - i - 1) * el / new / 60:.1f} min')
    if ttt:
        ttt.reset()
    if cache_path:
        json.dump(done, open(cache_path + '.tmp', 'w')); os.replace(cache_path + '.tmp', cache_path)
    return done

# %% [markdown]
# ## 8. Training (checkpoint tiap 15 menit + resume otomatis)
# * `last.pt` berisi model, optimizer, scaler, step, RNG, dan riwayat. `best.pt` (bobot saja) disimpan bila CV subset holdout naik.
# * `total_steps` ditentukan sekali dari benchmark kecepatan GPU agar jadwal cosine selesai dalam `TRAIN_HOURS`.
# * Kurva loss dan CV diperbarui di Drive setiap checkpoint.

# %%
def lr_at(step, total):
    if step < CFG['warmup']:
        return CFG['lr'] * (step + 1) / CFG['warmup']
    p = min(1.0, (step - CFG['warmup']) / max(1, total - CFG['warmup']))
    return CFG['lr'] * (CFG['min_lr_ratio'] + (1 - CFG['min_lr_ratio']) * 0.5 * (1 + math.cos(math.pi * p)))

def make_opt(model):
    dec = [p for n, p in model.named_parameters() if p.dim() >= 2 and not n.startswith(('tok.', 'typ.', 'widx.', 'cpos.'))]
    ids = set(id(p) for p in dec)
    nod = [p for p in model.parameters() if id(p) not in ids]
    return torch.optim.AdamW([{'params': dec, 'weight_decay': CFG['wd']}, {'params': nod, 'weight_decay': 0.0}],
                             lr=CFG['lr'], betas=(0.9, 0.95), fused=True)

def train_step(model, opt, scaler, sampler, step, total):
    for g in opt.param_groups:
        g['lr'] = lr_at(step, total)
    tk, ty, wi, cp, lab = [torch.from_numpy(x).to(DEVICE, non_blocking=True) for x in collate(get_batch(sampler, CFG['tokens_per_batch']))]
    with amp_ctx():
        loss, acc = model(tk, ty, wi, cp, lab)
    opt.zero_grad(set_to_none=True)
    if scaler:
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip']); scaler.step(opt); scaler.update()
    else:
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip']); opt.step()
    return loss.item(), acc.item(), int((tk != PAD).sum())

def benchmark_sec_per_step(n=20, warm=5):
    seed_everything(SEED)
    model = CipherLM(CFG['d_model'], CFG['n_layers'], CFG['n_heads']).to(DEVICE); opt = make_opt(model)
    scaler = torch.amp.GradScaler('cuda') if AMP == torch.float16 else None
    sampler = EpisodeSampler(TRAIN_ROWS, seed=999)
    for i in range(n + warm):
        if i == warm:
            torch.cuda.synchronize(); t0 = time.time()
        train_step(model, opt, scaler, sampler, 100, 10**6)
    torch.cuda.synchronize(); sps = (time.time() - t0) / n
    del model, opt; torch.cuda.empty_cache()
    return sps

def save_ckpt(path, model, opt=None, scaler=None, sampler=None, state=None):
    st = dict(model=model.state_dict(), model_cfg=model.cfg, state=state)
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
        ax[0].plot(tr.step, tr.loss, lw=.8, alpha=.5, label='train loss')
        ax[0].plot(tr.step, tr.loss.rolling(20, min_periods=1).mean(), lw=1.5, label='smoothed')
        if len(ev):
            ax[0].plot(ev.step, ev.val_loss, 'o-', label='val loss (holdout)')
        ax[0].set_yscale('log'); ax[0].set_xlabel('step'); ax[0].legend(); ax[0].set_title('train/val loss')
        ax[1].plot(tr.step, tr.tok_acc); ax[1].set_xlabel('step'); ax[1].set_title('token accuracy on targets')
        save_plot(f'{EXP}_train_loss_curve', fig, show)
    if len(ev):
        save_plot_data(f'{EXP}_cv_vs_step', ev)
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        for c, l in (('acc_T', 'CV-T'), ('acc_TR', 'CV-TR'), ('cv', 'CV combined')):
            ax.plot(ev.step, ev[c], 'o-', label=l)
        ax.set_xlabel('step'); ax.set_ylabel('Acc@2'); ax.set_title('holdout CV during training (beam, no TTT)'); ax.legend()
        save_plot(f'{EXP}_cv_acc2_vs_step', fig, show)

@torch.no_grad()
def val_loss(model, sampler, n=10):
    model.eval(); tot = 0.0
    for _ in range(n):
        tk, ty, wi, cp, lab = [torch.from_numpy(x).to(DEVICE) for x in collate(get_batch(sampler, CFG['tokens_per_batch']))]
        with amp_ctx():
            tot += model(tk, ty, wi, cp, lab)[0].item()
    model.train()
    return tot / n

def train():
    last, best_p = f'{CKPT_DIR}/last.pt', f'{CKPT_DIR}/best.pt'
    model = CipherLM(CFG['d_model'], CFG['n_layers'], CFG['n_heads']).to(DEVICE); opt = make_opt(model)
    scaler = torch.amp.GradScaler('cuda') if AMP == torch.float16 else None
    sampler = EpisodeSampler(TRAIN_ROWS, seed=SEED, p_tlike=CFG['p_tlike'], max_queries=CFG['max_queries'])
    vs = EpisodeSampler({t: [(r, i, o) for r, (i, o) in enumerate(M[t])] for t in SPLIT['holdout'][:CFG['eval_T']]}, seed=123, p_tlike=1.0)
    eval_eps = val_episodes(0, CFG['eval_T'], CFG['eval_TR'])
    if os.path.exists(last):
        st = torch.load(last, map_location=DEVICE, weights_only=False)
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt'])
        if scaler and st['scaler']:
            scaler.load_state_dict(st['scaler'])
        S = st['state']
        random.setstate(st['rng']['py']); np.random.set_state(st['rng']['np']); sampler.rng.set_state(st['rng']['sampler'])
        torch.set_rng_state(st['rng']['torch'].cpu()); torch.cuda.set_rng_state_all([s.cpu() for s in st['rng']['cuda']])
        log(f"RESUME from step {S['step']} / {S['total_steps']} (best CV {S['best']:.4f})")
    else:
        sps = benchmark_sec_per_step()
        total = int(TRAIN_HOURS * 3600 * 0.92 / sps)
        S = dict(step=0, total_steps=total, best=-1.0, hist=dict(train=[], eval=[]), cfg=CFG, train_sec=0.0)
        log(f'benchmark {sps:.3f}s/step -> total_steps {total} for {TRAIN_HOURS}h')
        seed_everything(SEED)
    if S['step'] >= S['total_steps']:
        log('training already complete'); return S
    model.train(); t_ck = t_log = time.time(); run = [0.0, 0.0, 0, 0]
    t_sess = time.time()

    def evaluate():
        vl = val_loss(model, vs)
        preds = run_inference(model, eval_eps, beam=CFG['eval_beam'])
        r, _ = score(preds, eval_eps); model.train()
        S['hist']['eval'].append(dict(step=S['step'], val_loss=vl, **r))
        log(f"EVAL step {S['step']}: val_loss {vl:.4f} | CV-T {r['acc_T']:.4f} CV-TR {r['acc_TR']:.4f} CV {r['cv']:.4f}")
        if r['cv'] > S['best']:
            S['best'] = r['cv']; save_ckpt(best_p, model, state=dict(S, hist=None))
            save_ckpt(last, model, opt, scaler, sampler, S)   # keep last.pt alongside best.pt (resume-safe)
            log(f'  new best -> {best_p}')

    while S['step'] < S['total_steps']:
        loss, acc, ntok = train_step(model, opt, scaler, sampler, S['step'], S['total_steps'])
        S['step'] += 1; run[0] += loss; run[1] += acc; run[2] += ntok; run[3] += 1
        if S['step'] % 200 == 0:
            dt = time.time() - t_log
            S['hist']['train'].append(dict(step=S['step'], loss=run[0] / run[3], tok_acc=run[1] / run[3]))
            log(f"step {S['step']}/{S['total_steps']} loss {run[0] / run[3]:.4f} acc {run[1] / run[3]:.4f} "
                f"lr {lr_at(S['step'], S['total_steps']):.2e} {run[2] / dt / 1e3:.1f}k tok/s")
            run = [0.0, 0.0, 0, 0]; t_log = time.time()
        if S['step'] % CFG['eval_every'] == 0 or S['step'] == S['total_steps']:
            evaluate()
        if (time.time() - t_ck) / 60 > CFG['ckpt_minutes'] or S['step'] == S['total_steps']:
            S['train_sec'] += time.time() - t_sess; t_sess = time.time()
            save_ckpt(last, model, opt, scaler, sampler, S); plot_progress(S['hist']); t_ck = time.time()
            log(f"checkpoint step {S['step']} ({S['train_sec'] / 3600:.2f}h trained)")
    return S

if INFERENCE_ONLY:
    log(f'INFERENCE ONLY: using saved weights {BEST_PT} (no training)')
else:
    STATE = train()
plot_progress(torch.load(f'{CKPT_DIR}/last.pt', map_location='cpu', weights_only=False)['state']['hist'], show=True) \
    if os.path.exists(f'{CKPT_DIR}/last.pt') else None

# %% [markdown]
# ## 9. Muat `best.pt` dan pilih pengaturan inferensi berdasarkan CV
# Subset pemilihan memakai mesin holdout 200-299 dan TR-sim 200-299, terpisah dari subset yang dipakai memilih checkpoint.
# Kandidat dievaluasi lalu dipilih CV tertinggi yang estimasi waktu 1.000 mesin test-nya ≤ `INFER_BUDGET_HOURS`.

# %%
# Inference + TTT must be reproducible (competition rule: seeded notebook must reproduce the Kaggle score)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.benchmark = False
seed_everything(SEED)
ck = torch.load(BEST_PT, map_location=DEVICE, weights_only=False)
model = CipherLM(**ck['model_cfg']).to(DEVICE); model.load_state_dict(ck['model']); model.eval()
log(f"loaded best.pt: step {ck['state']['step']} | subset CV {ck['state']['best']:.4f}")

TUNE_EPS = val_episodes(200, 100, 100) if not SMOKE else val_episodes(20, 10, 10)
tune = []
if AUTO_TUNE:
    for n_perm, steps in [(1, 0), (1, 20), (1, 40), (4, 20)]:
        t0 = time.time()
        p = run_inference(model, TUNE_EPS, beam=INFER['beam'], n_perm=n_perm, ttt_steps=steps, ttt_lr=INFER['ttt_lr'],
                          ttt_batch=INFER['ttt_batch'], ttt_max_rows=INFER['ttt_max_rows'])
        r, _ = score(p, TUNE_EPS); spm = (time.time() - t0) / len(TUNE_EPS)
        tune.append(dict(n_perm=n_perm, ttt_steps=steps, **r, sec_per_machine=spm, est_test_hours=spm * 1000 / 3600 * 1.1))
        log(f'tune n_perm={n_perm} ttt={steps}: CV {r["cv"]:.4f} (T {r["acc_T"]:.4f} TR {r["acc_TR"]:.4f}) {spm:.2f}s/machine')
    tune = pd.DataFrame(tune); save_plot_data('nb_infer_tuning', tune)
    ok = tune[tune.est_test_hours <= INFER_BUDGET_HOURS]
    if len(ok):
        b = ok.loc[ok.cv.idxmax()]; INFER.update(n_perm=int(b.n_perm), ttt_steps=int(b.ttt_steps))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar([f'perm{r.n_perm}/ttt{r.ttt_steps}' for r in tune.itertuples()], tune.cv, color='C0')
    for i, v in enumerate(tune.cv):
        ax.text(i, v, f'{v:.3f}', ha='center', va='bottom')
    ax.set_ylabel('CV Acc@2'); ax.set_title('inference settings (holdout subset)')
    save_plot('nb_infer_tuning', fig)
log(f'chosen inference settings: {INFER}')

# %% [markdown]
# ## 10. Laporan CV dengan pengaturan terpilih (holdout 300+, tidak dipakai untuk memilih apa pun)

# %%
REPORT_EPS = val_episodes(300, 100, 100) if not SMOKE else val_episodes(30, 10, 10)
t0 = time.time()
p = run_inference(model, REPORT_EPS, beam=INFER['beam'], n_perm=INFER['n_perm'], ttt_steps=INFER['ttt_steps'],
                  ttt_lr=INFER['ttt_lr'], ttt_batch=INFER['ttt_batch'], ttt_max_rows=INFER['ttt_max_rows'])
REPORT, qrep = score(p, REPORT_EPS)
log(f"REPORT CV: T {REPORT['acc_T']:.4f} | TR {REPORT['acc_TR']:.4f} | combined {REPORT['cv']:.4f} ({time.time() - t0:.0f}s)")
save_plot_data('nb_cv_report_queries', qrep)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].bar(['CV-T', 'CV-TR', 'CV'], [REPORT['acc_T'], REPORT['acc_TR'], REPORT['cv']], color=['C0', 'C1', 'C2'])
ax[0].set_ylabel('Acc@2'); ax[0].set_title('CV per tipe (T vs TR)')
bn = qrep.groupby('n_words').hit.mean(); ax[1].bar(bn.index, bn.values); ax[1].set_xlabel('words in query'); ax[1].set_title('CV per panjang query')
save_plot('nb_cv_per_type', fig)

# %% [markdown]
# ## 11. Inferensi test → `submission.csv`
# Prediksi disimpan bertahap (`work/ckpt/<exp>/test_preds_*.json`). Bila Colab terputus, Run all akan melanjutkan.

# %%
TEST_EPS = test_episodes()
# 'det' = deterministic TTT (new cache name: never reuses predictions made by an older, non-deterministic version)
tag = f"b{INFER['beam']}p{INFER['n_perm']}t{INFER['ttt_steps']}r{INFER['ttt_max_rows'] or 0}det"
cache = f'{CKPT_DIR}/test_preds_{tag}.json'
log(f'test: {len(TEST_EPS)} machines, {sum(len(e["queries"]) for e in TEST_EPS)} queries, settings {INFER}')
t0 = time.time()
preds = run_inference(model, TEST_EPS, beam=INFER['beam'], n_perm=INFER['n_perm'], ttt_steps=INFER['ttt_steps'],
                      ttt_lr=INFER['ttt_lr'], ttt_batch=INFER['ttt_batch'], ttt_max_rows=INFER['ttt_max_rows'],
                      cache_path=cache, progress_every=100)
log(f'test inference done in {(time.time() - t0) / 60:.1f} min')

sub = pd.DataFrame({'row_id': sample_sub.row_id})
sub['pred_1'] = [preds[r][0] for r in sub.row_id]
sub['pred_2'] = [preds[r][1] for r in sub.row_id]
assert list(sub.columns) == ['row_id', 'pred_1', 'pred_2'] and sub.row_id.is_unique and len(sub) == len(sample_sub)
assert set(sub.row_id) == set(sample_sub.row_id)
assert (sub.pred_1.str.strip() != '').all() and (sub.pred_2.str.strip() != '').all()
out = f'{WORK_DIR}/submission.csv'
sub.to_csv(out, index=False)
sub.to_csv(f"{WORK_DIR}/submissions/submission_{datetime.date.today().isoformat()}_{EXP}_{tag}.csv", index=False)
json.dump(dict(exp=EXP, ckpt_step=ck['state']['step'], infer=INFER, cv=REPORT, date=str(datetime.datetime.now())),
          open(f"{WORK_DIR}/submissions/submission_{datetime.date.today().isoformat()}_{EXP}_{tag}.json", 'w'), indent=1)
log(f'SAVED {out} | rows {len(sub)} | format OK | local CV {REPORT["cv"]:.4f}')
sub.head()
