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
#    yang sudah tersimpan. Tahap training yang sudah selesai dilewati. Semua state disimpan di `MyDrive/task-3/work/`.
# 4. Hasil akhir: `MyDrive/task-3/work/submission.csv` (format `row_id,pred_1,pred_2`).
# 5. **Tanpa train ulang (untuk juri):** set `RUN_MODE = 'infer'` lalu sediakan file model yang dikumpulkan (`best.pt` atau
#    `kebersamaan_Task3_model.pt`) di samping notebook / di folder data, atau isi `MODEL_PATH`.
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
#   baris sebelumnya) dan sandi kata terakhir query. Training 2 tahap: tahap 1 dari nol (6 jam T4), tahap 2 melanjutkan
#   bobot terbaik tahap 1 dengan jadwal LR baru (warmup ulang + cosine). `best.pt` tahap 2 hanya diganti bila CV subset
#   holdout melampaui bobot awalnya.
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

IN_KAGGLE = os.path.exists('/kaggle/input')   # checked first: Kaggle images also ship the google.colab package
IN_COLAB = False
if not IN_KAGGLE:
    try:
        from google.colab import drive  # type: ignore
        drive.mount('/content/drive')
        DATA_DIR = '/content/drive/MyDrive/task-3'
        IN_COLAB = True
    except (ImportError, NotImplementedError):
        IN_COLAB = False
if not IN_COLAB:  # local / Kaggle run: find the folder that contains train.csv
    import glob
    _cands = ([os.environ.get('TASK3_DATA_DIR')]
              + [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)]
              + [os.path.abspath(os.path.join(os.getcwd(), *(['..'] * k))) for k in range(5)])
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
print('DATA_DIR', DATA_DIR, '| WORK_DIR', WORK_DIR, '| Colab', IN_COLAB, '| Kaggle', IN_KAGGLE, '| SMOKE', SMOKE)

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

_wk = os.environ.get('KB_CHILD')   # parallel worker processes write their own log file
LOG_FILE = f"{WORK_DIR}/logs/notebook_run{'_' + _wk + '_' + os.environ.get('KB_TAG', '') if _wk else ''}.log"
def log(msg):
    line = f"{datetime.datetime.now().strftime('%m-%d %H:%M:%S')} | {msg}"
    print(line, flush=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

# %% [markdown]
# ## 1. Konfigurasi
# Training berjalan dalam **tahap** (stage). Tahap 1 (`kebersamaan_v1`) melatih model dari nol. Tahap 2 (`kebersamaan_v2`)
# melanjutkan dari bobot terbaik tahap 1 dengan jadwal LR baru (warmup ulang lalu cosine). Tahap yang sudah selesai
# (ada `last.pt` lengkap, atau hanya `best.pt`) dilewati otomatis. Saat resume, jadwal LR tetap sama karena `total_steps`
# disimpan di checkpoint.
#
# `RUN_MODE = 'infer'` → **tanpa training**: hanya memuat file model yang dikumpulkan lalu membuat `submission.csv`.

# %%
RUN_MODE = os.environ.get('KB_RUN_MODE', 'train')   # 'train' = run/resume all training stages, then predict | 'infer' = submitted weights only
MODEL_PATH = os.environ.get('KB_MODEL_PATH')   # infer mode: path to the submitted .pt (None = auto-search next to the notebook / data / Kaggle input)
BASE_CFG = dict(
    d_model=512, n_heads=8,
    wd=0.1, grad_clip=1.0,
    tokens_per_batch=24000 if GPU_MEM > 12 else 12000,     # tokens per optimizer step (dynamic padding)
    p_tlike=0.5, max_queries=3,                            # episode sampling regimes
    eval_every=2000, eval_T=200, eval_TR=200, eval_beam=4, ckpt_minutes=15,
)
STAGES = [
    # model 1: from scratch, d512 x 8 layers (~26M parameters), 6 h on T4. Holdout CV plateaued after ~20k steps
    # (train loss kept falling, val loss flat = overfitting: every train machine is seen ~35x)
    dict(exp='kebersamaan_v1', hours=6.0, n_layers=8, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None),
    # model 2: independent second model for the ensemble: deeper (12 layers) + dropout 0.1 against the overfitting
    dict(exp='kebersamaan_m2', hours=7.0, n_layers=12, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None),
    # Ensemble v1 best/last + m2 best/last (4 models, A+B): REPORT CV 0.795 -> public LB 0.801 (single v1: LB 0.739).
    # Single models plateau at ~0.72 (overfitting), but independent models make different mistakes -> more members.
    # Holdout CV of v1/m2 reaches ~0.71 at HALF of the schedule -> several shorter independent runs (2.75 h each,
    # cosine schedule compressed) give more ensemble members than a few long ones.
    dict(exp='kebersamaan_m3', hours=2.0, n_layers=8, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None),
    dict(exp='kebersamaan_m4', hours=2.0, n_layers=8, dropout=0.0, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None),
    dict(exp='kebersamaan_m5', hours=2.75, n_layers=10, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None),
    dict(exp='kebersamaan_m6', hours=2.75, n_layers=8, d_model=640, n_heads=10, dropout=0.1, lr=4e-4, min_lr_ratio=0.05,
         warmup=1000, init=None),
    # m7, m8: trained on Colab in parallel with the Kaggle run (weights imported into the final Kaggle run)
    dict(exp='kebersamaan_m7', hours=2.75, n_layers=8, dropout=0.05, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None),
    dict(exp='kebersamaan_m8', hours=2.75, n_layers=10, dropout=0.0, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None),
    # m9: trained on the team's local GPU (RTX 4050, 12k tokens/step) in parallel; weights imported into the final run
    dict(exp='kebersamaan_m9', hours=5.0, n_layers=8, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None),
    dict(exp='kebersamaan_m10', hours=5.0, n_layers=10, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None),
    dict(exp='kebersamaan_m11', hours=5.0, n_layers=8, dropout=0.0, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None),
    dict(exp='kebersamaan_m12', hours=5.0, n_layers=8, d_model=640, n_heads=10, dropout=0.1, lr=4e-4, min_lr_ratio=0.05,
         warmup=1000, init=None),
    # f1: identical to m9 + sentence-level position features (A/B test on the same local GPU), f2..: more feature models
    dict(exp='kebersamaan_f1', hours=5.0, n_layers=8, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None, feats=True),
    dict(exp='kebersamaan_f2', hours=2.0, n_layers=8, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None, feats=2),
    dict(exp='kebersamaan_f3', hours=2.0, n_layers=10, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None, feats=2),
    dict(exp='kebersamaan_f4', hours=2.75, n_layers=8, dropout=0.0, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None, feats=2),
    dict(exp='kebersamaan_f5', hours=2.75, n_layers=8, d_model=640, n_heads=10, dropout=0.1, lr=4e-4, min_lr_ratio=0.05,
         warmup=1000, init=None, feats=2),
    # existing plain models fine-tuned into feature models (zero-init feature embeddings, short schedule)
    dict(exp='kebersamaan_v1f', hours=1.5, n_layers=8, dropout=0.0, lr=2e-4, min_lr_ratio=0.05, warmup=300,
         init='kebersamaan_v1', feats=2),
    dict(exp='kebersamaan_m2f', hours=1.5, n_layers=12, dropout=0.1, lr=2e-4, min_lr_ratio=0.05, warmup=300,
         init='kebersamaan_m2', feats=True),
    # overnight local runs (chosen automatically after the A/B test: feature models if they win, plain otherwise)
    dict(exp='kebersamaan_f6', hours=5.0, n_layers=8, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None, feats=2),
    dict(exp='kebersamaan_f7', hours=5.0, n_layers=10, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None, feats=2),
    # control for v1f: the same continued training WITHOUT features (isolates the effect of the features)
    dict(exp='kebersamaan_v1c', hours=1.5, n_layers=8, dropout=0.0, lr=2e-4, min_lr_ratio=0.05, warmup=300,
         init='kebersamaan_v1'),
]
# Which stages THIS run may train (None = all). Stages not listed are never trained here; their weights are used only if
# present (trained in an earlier run or imported, see below). Lets Colab and Kaggle train different models in parallel.
# Kaggle (T4 x2): round 1 = m3 + f2, round 2 = m4 + f3 (plain + feature models in each round = hedge); Colab: f4, m7
TRAIN_ONLY = os.environ.get('KB_TRAIN_ONLY', 'kebersamaan_f4,kebersamaan_m7' if IN_COLAB else
                            'kebersamaan_m3,kebersamaan_f2,kebersamaan_m4,kebersamaan_f3').split(',')
# Wall-clock budget for training in THIS session (Kaggle sessions stop at 12 h; inference of the ensemble needs ~2-3 h).
# Stages are trained in rounds (N_GPU in parallel) as long as a full round still fits into the budget.
TRAIN_BUDGET_H = float(os.environ.get('KB_TRAIN_BUDGET_H', 5.0))
SESSION_T0 = time.time()
# Weights trained elsewhere are imported automatically from /kaggle/input/** or <DATA_DIR>/imports/ when named
# <exp>_best.pt / <exp>_last.pt (e.g. kebersamaan_v1_best.pt) or stored as .../ckpt/<exp>/{best,last}.pt
# (e.g. the output of an earlier Kaggle run added as notebook input).
IMPORT_DIRS = ['/kaggle/input', f'{DATA_DIR}/imports']
# Ensemble members (checkpoint files of the stages); all are packed into ONE submitted file kebersamaan_Task3_model.pt.
# Measured on holdout 400-599 (A+B): v1 best 0.755 | v1 best+last 0.771 | v1 best + m2 best 0.790 | v1 b+l + m2 b+l 0.801
# -> independent runs matter, last.pt of the same run adds little: new runs contribute best.pt only (faster inference).
ENSEMBLE = [(s['exp'], f) for s in STAGES for f in (('best.pt', 'last.pt') if s['exp'] in ('kebersamaan_v1', 'kebersamaan_m2')
                                                     else ('best.pt',))]   # missing members are skipped
# Parallel workers: with >= 2 GPUs (Kaggle "GPU T4 x2") pending stages train side by side (one GPU each) and test
# inference is split over the GPUs. Workers run this same code as a script (KB_CHILD = 'train' | 'infer').
N_GPU = int(os.environ.get('KB_NGPU', torch.cuda.device_count()))
CHILD = os.environ.get('KB_CHILD')
SHARD = (int(os.environ.get('KB_SHARD', 0)), int(os.environ.get('KB_NSHARD', 1)))
KB_SRC_B64 = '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'   # filled at build time with this notebook's code (zlib + base64) -> lets the notebook start workers
# Inference settings chosen on local CV (holdout machines 400-599 + TR-sim 400-599, no TTT):
#   v1 best.pt: mode B beam 8: 0.720 | mode A beam 4: 0.733 | A+B: 0.755 | A+B x 4 support orders: 0.761 (2x slower)
#   v1 best.pt + last.pt, A+B: 0.765   -> more models is better value than more support orders (n_perm=1)
# Mode A weighted in the A+B mixture (holdout 400-599): v1 best+last wA 1/2/4 -> 0.765/0.771/0.775;
# v1 b+l + m2 b+l wA 1/2/4 -> 0.792/0.794/0.801
INFER = dict(modes='AB', beam=8, beam_A=4, n_perm=1, ttt_steps=0, ttt_lr=1e-4, ttt_batch=8, ttt_max_rows=7, wA=4.0)
if SMOKE:
    BASE_CFG.update(d_model=128, n_heads=2, tokens_per_batch=6000, eval_every=100, eval_T=20, eval_TR=20, ckpt_minutes=1)
    STAGES = [dict(exp='smoke_s1', hours=0.03, n_layers=2, lr=5e-4, min_lr_ratio=0.05, warmup=20, init=None),
              dict(exp='smoke_s2', hours=0.03, n_layers=3, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=20, init=None),
              dict(exp='smoke_s3', hours=0.02, n_layers=2, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=20, init=None, feats=True)]
    ENSEMBLE = [(s['exp'], f) for s in STAGES for f in ('best.pt', 'last.pt')]
    TRAIN_ONLY = os.environ['KB_TRAIN_ONLY'].split(',') if os.environ.get('KB_TRAIN_ONLY') else None
    INFER.update(n_perm=1, ttt_steps=2)

def stage_cfg(stage):
    return {**BASE_CFG, **stage}

FINAL_EXP = 'ensemble' if not SMOKE else 'smoke_ens'
CFG = stage_cfg(STAGES[-1]); EXP = FINAL_EXP

import glob
for _st in STAGES:   # import weights trained elsewhere (Kaggle dataset / imports folder)
    _d = f"{WORK_DIR}/ckpt/{_st['exp']}"
    for _f in ('best', 'last'):
        _src = [p for d in IMPORT_DIRS for pat in (f"{d}/**/{_st['exp']}_{_f}.pt", f"{d}/**/ckpt/{_st['exp']}/{_f}.pt")
                for p in glob.glob(pat, recursive=True)]
        if _src and not os.path.exists(f'{_d}/{_f}.pt'):
            os.makedirs(_d, exist_ok=True); shutil.copy(_src[0], f'{_d}/{_f}.pt'); print('imported', _src[0])
CKPT_DIR = f'{WORK_DIR}/ckpt/{EXP}'
os.makedirs(CKPT_DIR, exist_ok=True)
if RUN_MODE == 'infer' and MODEL_PATH is None:
    import glob
    _found = [p for p in ['kebersamaan_Task3_model.pt', f'{WORK_DIR}/kebersamaan_Task3_model.pt', f'{DATA_DIR}/kebersamaan_Task3_model.pt',
                          'best.pt', f'{DATA_DIR}/best.pt']
              + glob.glob('/kaggle/input/**/kebersamaan_Task3_model.pt', recursive=True) + glob.glob('/kaggle/input/**/best.pt', recursive=True)
              if os.path.exists(p)]
    assert _found, 'infer mode: model file not found (set MODEL_PATH)'
    MODEL_PATH = _found[0]
BEST_PT = MODEL_PATH or f'{WORK_DIR}/kebersamaan_Task3_model.pt'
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

# Sentence-level position features (used by models with feats=True; older models ignore them), packed in `ext`:
#   ipos = index of the input char in its sentence (for other tokens: input chars so far),
#   opos = index of the output char in its sentence (outputs so far; 255 = unknown, e.g. earlier words of a QUERY row),
#   lcnt = earlier occurrences of the same letter in the sentence's input (input chars) / output (output chars), 15 = unknown,
#   vcnt / ccnt = vowels / consonants so far in the sentence (input side for input chars, output side for output chars),
#   rpos = position of an input char counted from the end of its word (31 = n/a).
# Why: the machines' stateful 'noise' follows counters over the sentence (TR22770: every 5th o/e gets another shift,
# TR08504: every 5th vowel -> 'q'), which a transformer cannot count across interleaved word pairs on its own.
UNK_OPOS, UNK_LC, UNK_VC, NA_RP = 255, 15, 63, 31
_VOW = [ch in 'aeiou' for ch in 'abcdefghijklmnopqrstuvwxyz']
def _ext(ipos, opos, lc, vc=0, cc=0, rp=NA_RP):
    return ((min(ipos, 255) << 12) | (min(opos, 255) << 4) | min(lc, 15) | (min(vc, 63) << 20) | (min(cc, 63) << 26)
            | (min(rp, 31) << 32))

class Ctr:
    __slots__ = ('ni', 'no', 'ci', 'co', 'vi', 'vo')
    def __init__(self, ni=0):
        self.ni, self.no, self.ci, self.co, self.vi, self.vo = ni, 0, [0] * 26, [0] * 26, 0, 0

class Seq:
    __slots__ = ('tok', 'typ', 'widx', 'cpos', 'ext', 'tgt')
    def __init__(self):
        self.tok, self.typ, self.widx, self.cpos, self.ext, self.tgt = [], [], [], [], [], []
    def add(self, tok, typ, widx, cpos, tgt=False, ext=0):
        self.tok.append(tok); self.typ.append(typ); self.widx.append(min(widx, MAX_WIDX))
        self.cpos.append(min(cpos, MAX_CPOS)); self.ext.append(ext); self.tgt.append(tgt)
    def extend(self, o):
        for a in ('tok', 'typ', 'widx', 'cpos', 'ext', 'tgt'):
            getattr(self, a).extend(getattr(o, a))
    def arrays(self):
        return tuple(np.array(getattr(self, a), np.int64) for a in ('tok', 'typ', 'widx', 'cpos', 'ext')) + (np.array(self.tgt, bool),)

def add_in(s, w, j, c, unk_out=False):
    n = len(w)
    for i, ch in enumerate(w):
        k = ord(ch) - 97
        s.add(C0 + k, T_IN, j + 1, i, False,
              _ext(c.ni, UNK_OPOS if unk_out else c.no, c.ci[k], c.vi, c.ni - c.vi, n - 1 - i))
        c.ni += 1; c.ci[k] += 1; c.vi += _VOW[k]

def _gt_ext(c, unknown=False):
    return _ext(c.ni, UNK_OPOS, UNK_LC, c.vi, c.ni - c.vi) if unknown else _ext(c.ni, c.no, 0, c.vi, c.ni - c.vi)

def add_out(s, o, j, c, tgt=True, close=True, unknown=False):
    for i, ch in enumerate(o):
        k = ord(ch) - 97
        s.add(C0 + k, T_OUT, j + 1, i, tgt,
              _ext(c.ni, UNK_OPOS, UNK_LC, UNK_VC, UNK_VC) if unknown else _ext(c.ni, c.no, c.co[k], c.vo, c.no - c.vo))
        if not unknown:
            c.no += 1; c.co[k] += 1; c.vo += _VOW[k]
    if close:
        s.add(BAR, T_BAR, j + 1, len(o), tgt,
              _ext(c.ni, UNK_OPOS, UNK_LC, UNK_VC, UNK_VC) if unknown else _ext(c.ni, c.no, 0, c.vo, c.no - c.vo))

def encode_full(I, O, tgt=True):
    s = Seq(); s.add(SOS, T_SPEC, 0, 0); c = Ctr()
    for j, (a, b) in enumerate(zip(I, O)):
        add_in(s, a, j, c); s.add(GT, T_GT, j + 1, len(a), False, _gt_ext(c)); add_out(s, b, j, c, tgt)
    s.add(EOS, T_SPEC, 0, 0)
    return s

def encode_query_prefix(I):
    s = Seq(); s.add(QS, T_SPEC, 0, 0); n = len(I); c = Ctr()
    for j, a in enumerate(I):
        add_in(s, a, j, c, unk_out=True)
        if j < n - 1:
            s.add(COMMA, T_SPEC, j + 1, len(a), False, _gt_ext(c, True))
    s.add(GT, T_GT, n, len(I[-1]), False, _gt_ext(c, True))
    return s

def query_out_ext(I):
    """ext of the generated chars of a QUERY row (earlier outputs unknown)."""
    return _ext(sum(map(len, I)), UNK_OPOS, UNK_LC, UNK_VC, UNK_VC)

def encode_query(I, last_out, tgt=True):
    s = encode_query_prefix(I); add_out(s, last_out, len(I) - 1, Ctr(sum(map(len, I))), tgt, unknown=True)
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
    na = len(eps[0]) - 1   # token arrays (tok, typ, widx, cpos, ext) + target mask
    out = [np.zeros((B, L), np.int64) for _ in range(na)]
    lab = np.full((B, L), -100, np.int64)
    for b, e in enumerate(eps):
        tk, tg = e[0], e[-1]; n = len(tk)
        for k in range(na):
            out[k][b, :n] = e[k]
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
    def __init__(self, d, h, hidden, dropout=0.0):
        super().__init__(); self.p = dropout
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d); self.attn = Attention(d, h)
        self.w1 = nn.Linear(d, hidden, bias=False); self.w3 = nn.Linear(d, hidden, bias=False); self.w2 = nn.Linear(hidden, d, bias=False)
    def mlp(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
    def forward(self, x, cos, sin, return_kv=False):
        if return_kv:
            a, kv = self.attn(self.n1(x), cos, sin, True); x = x + a
            return x + self.mlp(self.n2(x)), kv
        x = x + F.dropout(self.attn(self.n1(x), cos, sin), self.p, self.training)   # residual dropout (training only)
        return x + F.dropout(self.mlp(self.n2(x)), self.p, self.training)
    def forward_cont(self, x, cos, sin, pk, pv):
        x = x + self.attn.forward_cont(self.n1(x), cos, sin, pk, pv)
        return x + self.mlp(self.n2(x))

HIST_MODS = (2, 3, 4, 5, 6, 7)
def sentence_hist_feats(tk, ty):
    """Running letter histograms of the current sentence (input letters and output letters separately, counts up to and
    including the token), as [count/8, cos(2pi c/k), sin(2pi c/k) for k in HIST_MODS]. A sentence starts at <s> or <q>.
    Lets the model compute 'n-th occurrence of any letter set mod k' (e.g. TR22770: every 5th o/e)."""
    B, L = tk.shape
    pos = torch.arange(L, device=tk.device).expand(B, L)
    start = (tk == SOS) | (tk == QS)
    last = torch.cummax(torch.where(start, pos, torch.zeros_like(pos)), dim=1).values.unsqueeze(-1).expand(B, L, 26)
    oh = F.one_hot((tk - C0).clamp(0, 25), 26).float() * (tk >= C0).unsqueeze(-1).float()
    out = []
    for t in (T_IN, T_OUT):
        c = torch.cumsum(oh * (ty == t).unsqueeze(-1).float(), dim=1)
        c = c - c.gather(1, last)
        out.append(c / 8.0)
        for k in HIST_MODS:
            a = c * (2 * math.pi / k)
            out.append(torch.cos(a)); out.append(torch.sin(a))
    return torch.cat(out, -1)

class CipherLM(nn.Module):
    def __init__(self, d_model=512, n_layers=8, n_heads=8, max_len=4096, dropout=0.0, feats=False):
        super().__init__()
        self.cfg = dict(d_model=d_model, n_layers=n_layers, n_heads=n_heads, max_len=max_len, dropout=dropout)
        if feats:
            self.cfg['feats'] = int(feats)   # 1: sentence-level position features in `ext`; 2: + running letter histograms
            self.ipos = nn.Embedding(256, d_model); self.opos = nn.Embedding(256, d_model); self.lcnt = nn.Embedding(16, d_model)
            self.vcnt = nn.Embedding(64, d_model); self.ccnt = nn.Embedding(64, d_model); self.rpos = nn.Embedding(32, d_model)
        if int(feats) >= 2:
            self.hist = nn.Linear(2 * 26 * (1 + 2 * len(HIST_MODS)), d_model, bias=False)
        hidden = int(math.ceil(d_model * 8 / 3 / 64) * 64)
        self.tok = nn.Embedding(VOCAB, d_model); self.typ = nn.Embedding(5, d_model)
        self.widx = nn.Embedding(MAX_WIDX + 1, d_model); self.cpos = nn.Embedding(MAX_CPOS + 1, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, hidden, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model); self.head = nn.Linear(d_model, VOCAB, bias=False)
        cos, sin = rope_cache(max_len, d_model // n_heads)
        self.register_buffer('cos', cos, persistent=False); self.register_buffer('sin', sin, persistent=False)
        for n, p in self.named_parameters():
            if p.dim() >= 2:
                std = 0.02 / math.sqrt(2 * n_layers) if n.endswith(('o.weight', 'w2.weight')) else 0.02
                nn.init.normal_(p, std=std)
        for n in ('ipos', 'opos', 'lcnt', 'vcnt', 'ccnt', 'rpos', 'hist'):   # feature inputs start at zero: the model starts
            if hasattr(self, n):                                           # as a plain model and learns to use them
                nn.init.zeros_(getattr(self, n).weight)
    def embed(self, tk, ty, wi, cp, ex=None):
        x = self.tok(tk) + self.typ(ty) + self.widx(wi) + self.cpos(cp)
        if self.cfg.get('feats') and ex is not None:
            x = (x + self.ipos((ex >> 12) & 255) + self.opos((ex >> 4) & 255) + self.lcnt(ex & 15) + self.vcnt((ex >> 20) & 63)
                 + self.ccnt((ex >> 26) & 63) + self.rpos((ex >> 32) & 31))
        if self.cfg.get('feats', 0) >= 2:
            x = x + self.hist(sentence_hist_feats(tk, ty)).to(x.dtype)
        return x
    def forward(self, tk, ty, wi, cp, labels, ex=None):
        L = tk.shape[1]; x = F.dropout(self.embed(tk, ty, wi, cp, ex), self.cfg['dropout'], self.training)
        for b in self.blocks:
            x = b(x, self.cos[:L], self.sin[:L])
        x = self.norm(x); sel = labels >= 0
        logits = self.head(x[sel]).float(); tgt = labels[sel]
        return F.cross_entropy(logits, tgt), (logits.argmax(-1) == tgt).float().mean()
    @torch.no_grad()
    def prefix_kv(self, tk, ty, wi, cp, ex=None):
        L = tk.shape[1]; x = self.embed(tk, ty, wi, cp, ex); kvs = []
        for b in self.blocks:
            x, kv = b(x, self.cos[:L], self.sin[:L], True); kvs.append(kv)
        return kvs
    @torch.no_grad()
    def forward_cont(self, kvs, tk, ty, wi, cp, ex=None):
        Lp, Lq = kvs[0][0].shape[2], tk.shape[1]; x = self.embed(tk, ty, wi, cp, ex)
        for b, (pk, pv) in zip(self.blocks, kvs):
            x = b.forward_cont(x, self.cos[Lp:Lp + Lq], self.sin[Lp:Lp + Lq], pk, pv)
        return self.head(self.norm(x))

def amp_ctx():
    return torch.autocast('cuda', dtype=AMP)

_m = CipherLM(CFG['d_model'], CFG['n_layers'], CFG['n_heads'])
print(f"parameters: {sum(p.numel() for p in _m.parameters()) / 1e6:.2f}M"); del _m

# %% [markdown]
# ## 6. Decoding: dua cara membaca query + self-consistency + top-2
# * **Mode B** (format QUERY): prefix `<q> w1 , ... wn >` diberikan, beam search langsung menghasilkan sandi kata terakhir.
# * **Mode A** (format FULL, seperti baris support): `<s> w1 > ? | w2 > ? | ...`. Model menulis sandi **semua** kata query
#   satu per satu (kata input dipaksa), sehingga state mesin setelah kata-kata sebelumnya ikut tertulis. Probabilitas kata
#   terakhir dijumlahkan atas semua jalur beam.
# * Distribusi kandidat dirata-rata atas mode A dan B, atas `n_perm` urutan support, dan atas semua model ensemble.
#   Top-2 diambil dari kandidat unik.
# Aturan umum dari statistik train: target tidak pernah sama dengan kata input, jadi kandidat identitas diturunkan ke belakang.

# %%
OUT_TOK_T = torch.tensor(OUT_TOKENS)

def _pad(rows):
    L = max(len(r[0]) for r in rows); N = len(rows)
    na = len(rows[0])
    out = [np.zeros((N, L), np.int64) for _ in range(na)]; lens = np.zeros(N, np.int64)
    for n, r in enumerate(rows):
        lens[n] = len(r[0])
        for k in range(na):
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
            b = qps[qi]; j = b.widx[-1]; n = len(g); eq = _ext((b.ext[-1] >> 12) & 255, UNK_OPOS, UNK_LC, UNK_VC, UNK_VC)   # = query_out_ext
            rows.append((b.tok + list(g), b.typ + [T_OUT] * n, b.widx + [j] * n, b.cpos + [min(i, MAX_CPOS) for i in range(n)],
                         b.ext + [eq] * n))
        (tk, ty, wi, cp, ex), lens = _pad(rows)
        logits = model.forward_cont(kvs, tk, ty, wi, cp, ex)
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
    return [torch.from_numpy(a[None]).to(DEVICE) for a in seq.arrays()[:5]]

def _full_rows(I, done, cur):
    """FULL-format query rows for mode A: <s> w1 > o1 | ... wj > cur  (input words forced)."""
    s = Seq(); s.add(SOS, T_SPEC, 0, 0); c = Ctr()
    for k, o in enumerate(done):
        add_in(s, I[k], k, c); s.add(GT, T_GT, k + 1, len(I[k]), False, _gt_ext(c)); add_out(s, o, k, c, tgt=False)
    j = len(done); add_in(s, I[j], j, c); s.add(GT, T_GT, j + 1, len(I[j]), False, _gt_ext(c))
    add_out(s, cur, j, c, tgt=False, close=False)
    return s.tok, s.typ, s.widx, s.cpos, s.ext

@torch.no_grad()
def beam_full(model, kvs, queries, beam=4, max_word=20):
    """Mode A: beam over the cipher of the whole query sentence; P(last word) summed over beam paths."""
    Q = len(queries); out_tok = OUT_TOK_T.to(DEVICE)
    hyps = [[((), '', 0.0)] for _ in range(Q)]; finished = [[] for _ in range(Q)]
    while any(hyps):
        batch = [(qi, d, c, sc) for qi in range(Q) for d, c, sc in hyps[qi]]
        (tk, ty, wi, cp, ex), lens = _pad([_full_rows(queries[qi], d, c) for qi, d, c, sc in batch])
        logits = model.forward_cont(kvs, tk, ty, wi, cp, ex)
        lp = F.log_softmax(logits[torch.arange(len(batch), device=DEVICE), lens - 1].float()[:, out_tok], -1)
        for n, (qi, d, c, sc) in enumerate(batch):
            if len(c) == 0:
                lp[n, BAR_IDX] = -1e9
            elif len(c) >= max_word:
                lp[n, :BAR_IDX] = -1e9
        tv, ti = lp.topk(beam, -1); tv, ti = tv.cpu().numpy(), ti.cpu().numpy()
        new = [[] for _ in range(Q)]
        for n, (qi, d, c, sc) in enumerate(batch):
            for v, i in zip(tv[n], ti[n]):
                s = sc + float(v)
                if s < -1e8:
                    continue
                if i == BAR_IDX:
                    if len(d) + 1 == len(queries[qi]):
                        finished[qi].append((d + (c,), s))       # last word closed -> complete hypothesis
                    else:
                        new[qi].append((d + (c,), '', s))        # next query word
                else:
                    new[qi].append((d, c + CHARS[int(OUT_TOKENS[i]) - C0], s))
        for qi in range(Q):
            cand = sorted(new[qi], key=lambda x: -x[2])[:beam]; fin = sorted(finished[qi], key=lambda x: -x[1])
            if len(fin) >= beam and cand and cand[0][2] < fin[beam - 1][1]:
                cand = []
            hyps[qi] = cand
    res = []
    for qi in range(Q):
        agg = defaultdict(float)
        for d, s in finished[qi]:
            agg[d[-1]] += math.exp(s)
        res.append(sorted(((w, math.log(p)) for w, p in agg.items()), key=lambda x: -x[1]))
    return res

@torch.no_grad()
def predict_episode(model, ep, beam=4, n_perm=1, rng=None, modes='B', beam_A=4, wA=1.0):
    """qid -> [(word, prob)] averaged over n_perm support orders x decoding modes ('A', 'B' or 'AB'); mode A weighted wA."""
    sup = ep['support']; agg = defaultdict(lambda: defaultdict(float)); n = n_perm * sum(wA if m == 'A' else 1.0 for m in modes)
    qps = [encode_query_prefix(q['input']) for q in ep['queries']]; qin = [q['input'] for q in ep['queries']]
    for p in range(n_perm):
        order = list(range(len(sup))) if p == 0 else list(rng.permutation(len(sup)))
        with amp_ctx():
            kvs = model.prefix_kv(*_dev(encode_support_prefix([sup[i] for i in order])))
            for md in modes:
                res = beam_last_word(model, kvs, qps, beam=beam) if md == 'B' else beam_full(model, kvs, qin, beam=beam_A)
                for q, r in zip(ep['queries'], res):
                    for w, s in r:
                        agg[q['qid']][w] += math.exp(s) * (wA if md == 'A' else 1.0) / n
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
            n_tot = sum(int((c[-1] >= 0).sum()) for c in chunks)
            for g in opt.param_groups:
                g['lr'] = lr * min(1.0, (st + 1) / max(1, steps // 5))
            opt.zero_grad(set_to_none=True)
            for c in chunks:   # gradient accumulation == one full batch of `batch` episodes
                tk, ty, wi, cp, ex, lab = [torch.from_numpy(x).to(DEVICE) for x in c]
                w = int((c[-1] >= 0).sum()) / n_tot
                # MATH attention backend = deterministic backward (fused kernels use atomics -> run-to-run noise)
                with amp_ctx(), sdpa_kernel(SDPBackend.MATH):
                    loss, _ = m(tk, ty, wi, cp, lab, ex)
                    (scaler.scale(loss * w) if scaler else loss * w).backward()
            if scaler:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()

def run_inference(models, eps, beam=4, n_perm=1, modes='B', beam_A=4, ttt_steps=0, ttt_lr=1e-4, ttt_batch=8,
                  ttt_max_rows=None, seed=SEED, cache_path=None, progress_every=0, shard=None, wA=1.0):
    """Predict every query of `eps` -> {qid: (pred_1, pred_2)} with an ensemble of models (probabilities averaged).
    Optional on-disk cache makes it resumable."""
    models = models if isinstance(models, (list, tuple)) else [models]
    done = {}
    if cache_path and os.path.exists(cache_path):
        done = json.load(open(cache_path))
    ttts = [TTT(m) for m in models] if ttt_steps > 0 else None
    for m in models:
        m.eval()
    t0 = time.time(); new = 0
    n_todo = len(eps) if shard is None else len(range(shard[0], len(eps), shard[1]))
    for i, ep in enumerate(eps):
        if shard is not None and i % shard[1] != shard[0]:   # parallel worker: only every n-th episode (global index kept)
            continue
        if all(q['qid'] in done for q in ep['queries']):
            continue
        agg = defaultdict(lambda: defaultdict(float))
        for k, m in enumerate(models):
            if ttts:
                ttts[k].reset(); ttts[k].adapt(ep['support'], ttt_steps, ttt_lr, ttt_batch, seed * 100003 + i, max_rows=ttt_max_rows)
            c = predict_episode(m, ep, beam=beam, n_perm=n_perm, rng=np.random.RandomState(seed * 7919 + i), modes=modes, beam_A=beam_A, wA=wA)
            for qid, lst in c.items():
                for w, pr in lst:
                    agg[qid][w] += pr / len(models)
        for q in ep['queries']:
            cands = sorted(agg[q['qid']].items(), key=lambda x: -x[1])
            done[q['qid']] = list(top2(cands, q['input'], ep['support']))
        new += 1
        if cache_path and new % 50 == 0:
            json.dump(done, open(cache_path + '.tmp', 'w')); os.replace(cache_path + '.tmp', cache_path)
        if progress_every and new % progress_every == 0:
            el = time.time() - t0
            log(f'  inference {new}/{n_todo} | {el / new:.2f}s/machine | ETA {(n_todo - new) * el / new / 60:.1f} min')
    if ttts:
        for t in ttts:
            t.reset()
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
    dec = [p for n, p in model.named_parameters() if p.dim() >= 2 and not n.startswith(('tok.', 'typ.', 'widx.', 'cpos.', 'ipos.', 'opos.', 'lcnt.', 'vcnt.', 'ccnt.', 'rpos.', 'hist.'))]
    ids = set(id(p) for p in dec)
    nod = [p for p in model.parameters() if id(p) not in ids]
    return torch.optim.AdamW([{'params': dec, 'weight_decay': CFG['wd']}, {'params': nod, 'weight_decay': 0.0}],
                             lr=CFG['lr'], betas=(0.9, 0.95), fused=True)

def train_step(model, opt, scaler, sampler, step, total):
    for g in opt.param_groups:
        g['lr'] = lr_at(step, total)
    tk, ty, wi, cp, ex, lab = [torch.from_numpy(x).to(DEVICE, non_blocking=True) for x in collate(get_batch(sampler, CFG['tokens_per_batch']))]
    with amp_ctx():
        loss, acc = model(tk, ty, wi, cp, lab, ex)
    opt.zero_grad(set_to_none=True)
    if scaler:
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip']); scaler.step(opt); scaler.update()
    else:
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip']); opt.step()
    return loss.item(), acc.item(), int((tk != PAD).sum())

def benchmark_sec_per_step(n=20, warm=5):
    seed_everything(SEED)
    model = CipherLM(CFG['d_model'], CFG['n_layers'], CFG['n_heads'], dropout=CFG.get('dropout', 0.0),
                     feats=CFG.get('feats', False)).to(DEVICE); opt = make_opt(model)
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
        tk, ty, wi, cp, ex, lab = [torch.from_numpy(x).to(DEVICE) for x in collate(get_batch(sampler, CFG['tokens_per_batch']))]
        with amp_ctx():
            tot += model(tk, ty, wi, cp, lab, ex)[0].item()
    model.train()
    return tot / n

def expand_depth(model, n_layers):
    """Function-preserving depth growth: new blocks are inserted evenly; each copies the block before it but its
    output projections (attention `o`, MLP `w2`) are zero, so the new block is an exact identity at the start."""
    old = list(model.blocks); L0 = len(old)
    if n_layers == L0:
        return model
    c = model.cfg
    new = CipherLM(c['d_model'], n_layers, c['n_heads'], c['max_len'], c.get('dropout', 0.0)).to(next(model.parameters()).device)
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith('blocks.')}
    after = {int((k + 1) * L0 / (n_layers - L0)) - 1 for k in range(n_layers - L0)}   # e.g. 8->12: after 1,3,5,7
    j = 0
    for i, b in enumerate(old):
        for k, v in b.state_dict().items():
            sd[f'blocks.{j}.{k}'] = v.clone()
        j += 1
        if i in after:
            for k, v in b.state_dict().items():
                sd[f'blocks.{j}.{k}'] = torch.zeros_like(v) if k in ('attn.o.weight', 'w2.weight') else v.clone()
            j += 1
    assert j == n_layers
    new.load_state_dict(sd)
    return new

def load_weights(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    m = CipherLM(**ck['model_cfg']).to(DEVICE); m.load_state_dict(ck['model'])
    return m, ck

def stage_done(exp):
    """A stage counts as done if its last.pt finished the schedule, or if only its weights (best.pt) are present."""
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
    model = CipherLM(CFG['d_model'], CFG['n_layers'], CFG['n_heads'], dropout=CFG.get('dropout', 0.0), feats=CFG.get('feats', False)).to(DEVICE)
    scaler = torch.amp.GradScaler('cuda') if AMP == torch.float16 else None
    sampler = EpisodeSampler(TRAIN_ROWS, seed=SEED + 1000 * STAGES.index(stage), p_tlike=CFG['p_tlike'], max_queries=CFG['max_queries'])
    vs = EpisodeSampler({t: [(r, i, o) for r, (i, o) in enumerate(M[t])] for t in SPLIT['holdout'][:CFG['eval_T']]}, seed=123, p_tlike=1.0)
    eval_eps = val_episodes(0, CFG['eval_T'], CFG['eval_TR'])
    fresh = not os.path.exists(last)
    if not fresh:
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
        seed_everything(SEED + 1000 * STAGES.index(stage))
        model = CipherLM(CFG['d_model'], CFG['n_layers'], CFG['n_heads'], dropout=CFG.get('dropout', 0.0), feats=CFG.get('feats', False)).to(DEVICE)
        if stage['init']:
            src = f"{WORK_DIR}/ckpt/{stage['init']}/{stage.get('init_file', 'best.pt')}"
            init_model, _ = load_weights(src)
            if CFG.get('feats') and not init_model.cfg.get('feats'):
                # plain model -> feature model: same weights, sentence-level feature embeddings start at zero
                # (function-preserving), then continued training teaches the model to use them
                model = CipherLM(**{**init_model.cfg, 'dropout': CFG.get('dropout', 0.0)}, feats=CFG['feats']).to(DEVICE)
                missing, unexpected = model.load_state_dict(init_model.state_dict(), strict=False)
                assert not unexpected and all(k.split('.')[0] in ('ipos', 'opos', 'lcnt', 'vcnt', 'ccnt', 'rpos', 'hist') for k in missing)
                for emb in (model.ipos, model.opos, model.lcnt, model.vcnt, model.ccnt, model.rpos) + ((model.hist,) if CFG.get('feats') >= 2 else ()):
                    nn.init.zeros_(emb.weight)
                log(f"init from {src} + zero-initialised sentence-level feature embeddings ({len(missing)} new tensors)")
            else:
                model = expand_depth(init_model, CFG['n_layers'])
                log(f"init from {src} ({len(model.blocks)} layers)")
            del init_model
        opt = make_opt(model)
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

    if fresh and stage['init']:
        evaluate()   # baseline = the initial weights; best.pt is only replaced when continued training beats them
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

import subprocess, zlib, base64
def run_workers(jobs, poll_min=10):
    """Run this notebook's code as a script in parallel worker processes (one GPU each) and wait for all of them.
    jobs: list of env-var dicts (KB_CHILD, KB_TAG, ...). Progress = last line of each worker's log every `poll_min` min."""
    src = f'{WORK_DIR}/kb_worker.py'
    with open(src, 'w', encoding='utf-8') as f:
        f.write(zlib.decompress(base64.b64decode(KB_SRC_B64)).decode('utf-8'))
    procs = []
    for k, extra in enumerate(jobs):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k % max(1, torch.cuda.device_count())), MPLBACKEND='Agg',
                   TASK3_DATA_DIR=DATA_DIR, KB_NGPU='1', OMP_NUM_THREADS='2', **extra)
        out = open(f"{WORK_DIR}/logs/worker_{extra['KB_CHILD']}_{extra['KB_TAG']}.out", 'w')
        procs.append((subprocess.Popen([sys.executable, src], env=env, cwd=os.getcwd(), stdout=out, stderr=subprocess.STDOUT),
                      out, extra))
        log(f'  worker {k} started on GPU {env["CUDA_VISIBLE_DEVICES"]}: {extra}')
    last = time.time()
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(20)
        if time.time() - last > poll_min * 60:
            last = time.time()
            for p, out, extra in procs:
                lf = f"{WORK_DIR}/logs/notebook_run_{extra['KB_CHILD']}_{extra['KB_TAG']}.log"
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
        _todo.sort(key=lambda s: TRAIN_ONLY.index(s['exp']))   # rounds follow the TRAIN_ONLY order
    if CHILD is None and _todo:
        _par = N_GPU >= 2 and KB_SRC_B64
        _done_here = []
        while _todo:
            _round = _todo[:N_GPU] if _par else _todo[:1]
            _need = max(s['hours'] for s in _round) * 1.12 + 0.1          # schedule + eval/checkpoint overhead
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
            _done_here += _names; _todo = _todo[len(_round):]
        TRAIN_ONLY = []   # everything this session may train was handled above (unfinished stages still contribute best/last)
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
for _stage in (STAGES if CHILD is None else []):
    _lp = f"{WORK_DIR}/ckpt/{_stage['exp']}/last.pt"
    if os.path.exists(_lp):
        EXP = _stage['exp']
        plot_progress(torch.load(_lp, map_location='cpu', weights_only=False)['state']['hist'], show=True)
EXP = FINAL_EXP

# %% [markdown]
# ## 9. Muat ensemble model
# Mode `train`: bobot `best.pt` dan `last.pt` tiap tahap training dikumpulkan menjadi **satu file**
# `work/kebersamaan_Task3_model.pt`, yaitu file yang dikumpulkan ke panitia. Mode `infer`: hanya file itu yang dimuat.
# Ensemble = rata-rata distribusi kandidat semua model.

# %%
# Inference + TTT must be reproducible (competition rule: seeded notebook must reproduce the Kaggle score)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.benchmark = False
seed_everything(SEED)
BUNDLE = f'{WORK_DIR}/kebersamaan_Task3_model.pt'

def make_bundle(entries, path):
    models = []
    for exp, f in entries:
        fp = f'{WORK_DIR}/ckpt/{exp}/{f}'
        if not os.path.exists(fp):
            log(f'  ensemble member missing, skipped: {fp}'); continue
        ck = torch.load(fp, map_location='cpu', weights_only=False)
        models.append(dict(name=f'{exp}/{f}', model=ck['model'], model_cfg=ck['model_cfg'], step=ck['state']['step'],
                           subset_cv=ck['state']['best'] if f == 'best.pt' else None))
    assert models, 'no trained model found'
    torch.save(dict(models=models), path + '.tmp'); os.replace(path + '.tmp', path)
    return path

def load_bundle(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    items = ck['models'] if 'models' in ck else [dict(name=os.path.basename(path), model=ck['model'], model_cfg=ck['model_cfg'],
                                                       step=ck['state']['step'], subset_cv=ck['state']['best'])]
    out = []
    for it in items:
        m = CipherLM(**it['model_cfg']).to(DEVICE); m.load_state_dict(it['model']); m.eval(); out.append(m)
        cv = '' if it['subset_cv'] is None else f" | subset CV (mode B, no TTT) {it['subset_cv']:.4f}"
        log(f"  loaded {it['name']}: step {it['step']}{cv}")
    return out

if not INFERENCE_ONLY:
    BEST_PT = make_bundle(ENSEMBLE, BUNDLE)
import hashlib
MODEL_FP = hashlib.md5(open(BEST_PT, 'rb').read()).hexdigest()[:8]   # prediction caches are only reused by the same weights
TAG = (f"{INFER['modes']}b{INFER['beam']}a{INFER['beam_A']}p{INFER['n_perm']}t{INFER['ttt_steps']}"
       f"r{INFER['ttt_max_rows'] or 0}w{INFER.get('wA', 1.0):g}_{MODEL_FP}")
REPORT_CACHE, TEST_CACHE = f'{CKPT_DIR}/report_preds_{TAG}.json', f'{CKPT_DIR}/test_preds_{TAG}.json'
SHARD_ARG = SHARD if CHILD == 'infer' else None
def merge_shards(path, n):
    done = json.load(open(path)) if os.path.exists(path) else {}
    for k in range(n):
        if os.path.exists(f'{path}.shard{k}'):
            done.update(json.load(open(f'{path}.shard{k}')))
    json.dump(done, open(path, 'w'))
if CHILD is None and N_GPU >= 2 and KB_SRC_B64:
    log(f'parallel inference on {N_GPU} GPUs (report + test machines split by index)')
    run_workers([dict(KB_CHILD='infer', KB_TAG=f'infer{k}', KB_RUN_MODE='infer', KB_MODEL_PATH=BEST_PT,
                      KB_SHARD=str(k), KB_NSHARD=str(N_GPU)) for k in range(N_GPU)])
    for _c in (REPORT_CACHE, TEST_CACHE):
        merge_shards(_c, N_GPU)
MODELS = load_bundle(BEST_PT)
log(f'ensemble of {len(MODELS)} model(s) from {BEST_PT} | inference settings {INFER}')

# %% [markdown]
# ## 10. Laporan CV dengan pengaturan terpilih (holdout 300-399 + TR-sim 300-399, tidak dipakai untuk memilih apa pun)

# %%
REPORT_EPS = val_episodes(300, 100, 100) if not SMOKE else val_episodes(30, 10, 10)
t0 = time.time()
p = run_inference(MODELS, REPORT_EPS, cache_path=REPORT_CACHE + (f'.shard{SHARD[0]}' if SHARD_ARG else ''), shard=SHARD_ARG, **INFER)
if CHILD == 'infer':   # worker: only its share of the episodes; the main process scores the merged predictions
    p = {q['qid']: p.get(q['qid'], ['', '']) for e in REPORT_EPS for q in e['queries']}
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
if SMOKE:   # local pipeline test only: predict 40 machines, the rest gets the non-neural fallback
    _rest = TEST_EPS[40:]; TEST_EPS = TEST_EPS[:40]
tag = f'{TAG}_m{len(MODELS)}'
log(f'test: {len(TEST_EPS)} machines, {sum(len(e["queries"]) for e in TEST_EPS)} queries, settings {INFER}')
t0 = time.time()
preds = run_inference(MODELS, TEST_EPS, cache_path=TEST_CACHE + (f'.shard{SHARD[0]}' if SHARD_ARG else ''), shard=SHARD_ARG,
                      progress_every=50 if SHARD_ARG else 100, **INFER)
log(f'test inference done in {(time.time() - t0) / 60:.1f} min')
if CHILD == 'infer':
    log('inference worker done'); sys.exit(0)
if SMOKE:
    preds.update({q['qid']: [charsub_predict(e['support'], q['input']), q['input'][-1]] for e in _rest for q in e['queries']})

sub = pd.DataFrame({'row_id': sample_sub.row_id})
sub['pred_1'] = [preds[r][0] for r in sub.row_id]
sub['pred_2'] = [preds[r][1] for r in sub.row_id]
assert list(sub.columns) == ['row_id', 'pred_1', 'pred_2'] and sub.row_id.is_unique and len(sub) == len(sample_sub)
assert set(sub.row_id) == set(sample_sub.row_id)
assert (sub.pred_1.str.strip() != '').all() and (sub.pred_2.str.strip() != '').all()
out = f'{WORK_DIR}/submission.csv'
sub.to_csv(out, index=False)
if IN_KAGGLE:
    sub.to_csv('/kaggle/working/submission.csv', index=False)   # file picked up by "Submit to competition"
sub.to_csv(f"{WORK_DIR}/submissions/submission_{datetime.date.today().isoformat()}_{EXP}_{tag}.csv", index=False)
json.dump(dict(exp=EXP, model_file=BEST_PT, n_models=len(MODELS), infer=INFER, cv=REPORT, date=str(datetime.datetime.now())),
          open(f"{WORK_DIR}/submissions/submission_{datetime.date.today().isoformat()}_{EXP}_{tag}.json", 'w'), indent=1)
log(f'SAVED {out} | rows {len(sub)} | format OK | local CV {REPORT["cv"]:.4f}')
sub.head()
