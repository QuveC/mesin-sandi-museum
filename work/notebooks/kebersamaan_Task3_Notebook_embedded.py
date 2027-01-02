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
    dict(exp='kebersamaan_m3', hours=2.75, n_layers=8, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None),
    dict(exp='kebersamaan_m4', hours=2.75, n_layers=8, dropout=0.0, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None),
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
    dict(exp='kebersamaan_f2', hours=2.75, n_layers=8, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None, feats=2),
    dict(exp='kebersamaan_f3', hours=2.75, n_layers=10, dropout=0.1, lr=5e-4, min_lr_ratio=0.05, warmup=1000, init=None, feats=2),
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
TRAIN_BUDGET_H = float(os.environ.get('KB_TRAIN_BUDGET_H', 6.6))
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
