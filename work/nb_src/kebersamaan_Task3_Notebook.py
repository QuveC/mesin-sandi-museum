# %% [markdown]
# # kebersamaan — Task 3 "Mesin Sandi Museum" (Datavidia ARKAV 11.0)
#
# **Satu notebook, end-to-end (Kaggle GPU T4 x2 atau Google Colab T4):** setup → data → validasi → training beberapa
# transformer (checkpoint + resume otomatis, paralel di 2 GPU) → inferensi ensemble → **`submission.csv`**.
#
# ### Cara menjalankan
# * **Kaggle:** Add Input = data kompetisi (+ dataset bobot yang sudah dilatih, opsional) → Accelerator **GPU T4 x2** →
#   Save & Run All. Stage yang bobotnya sudah ada (diimpor dari input) dilewati; stage di `TRAIN_ONLY` dilatih paralel
#   (satu per GPU). Hasil: `/kaggle/working/submission.csv`.
# * **Colab:** letakkan `train.csv`, `test.csv`, `sample_submission.csv` di `MyDrive/task-3/`, runtime **T4 GPU**, Run all.
#   Jika terputus, Run all lagi: training lanjut dari `last.pt`, inferensi lanjut dari prediksi yang tersimpan.
# * **Tanpa train ulang (untuk juri):** set `RUN_MODE = 'infer'` (atau env `KB_RUN_MODE=infer`) dan sediakan file model
#   `kebersamaan_Task3_model.pt` (bundel semua anggota ensemble) di samping notebook / di input, atau isi `MODEL_PATH`.
#
# ### Ringkasan pendekatan
# * **Temuan data (EDA hanya pada train):** setiap mesin adalah *transducer kausal deterministik*. Sandi kata ke-j hanya
#   bergantung pada kata 0..j kalimat itu (konsisten 100% pada grup prefiks yang sama), dan state di-reset tiap kalimat.
#   State itu kuat: dua kemunculan kata yang sama di posisi >=2 dalam satu mesin hanya 37,8% memiliki sandi sama.
#   Sebagian state berupa *counter* sepanjang kalimat, contoh TR22770: setiap kemunculan ke-5 huruf {o,e} digeser +10
#   (bukan +4); TR08504: setiap vokal ke-5 menjadi 'q'. Sebagian besar lainnya mekanisme seperti rotor yang lebih kompleks.
#   Baris 00-07 = kalimat panjang (seperti support test), 08-12 = pendek (seperti query); kata terakhir query tidak pernah
#   muncul di support, jadi model harus menggeneralisasi aturan mesin ke kata baru. Baseline lookup 0,00; substitusi huruf 0,10.
# * **Model:** transformer decoder-only char-level (RoPE, RMSNorm, SwiGLU) dilatih **dari nol** sebagai *in-context learner*
#   pada format **interleaved** `kata_in > kata_out |` (alignment per kata gratis) plus baris query `<q> w1 , ... wn > sandi |`.
#   Sebagian anggota ensemble memakai **fitur posisi tingkat kalimat** (indeks huruf input/output dalam kalimat, hitungan
#   kemunculan huruf, hitungan vokal/konsonan, posisi dari akhir kata, histogram huruf berjalan + fase mod 2..7) agar model
#   bisa "menghitung" seperti counter mesin; embedding fitur mulai dari nol (model mulai identik dengan model tanpa fitur).
# * **Training bertahap (stage):** beberapa model independen (seed, kedalaman, lebar, dropout, fitur berbeda) dilatih
#   paralel di 2 GPU; checkpoint tiap 15 menit + resume otomatis. Ensemble run independen jauh lebih kuat daripada satu model
#   (holdout: 1 run 0,77 -> 2 run 0,80).
# * **Augmentasi:** hanya resampling subset dan urutan baris **asli** dalam satu `task_id`. Tidak ada data sintetis atau eksternal.
# * **Inferensi:** beam search mode A (seluruh kalimat query, state eksplisit) + mode B (langsung kata terakhir), distribusi
#   kandidat dirata-rata atas semua anggota ensemble dengan bobot mode A 4x (dipilih dengan CV holdout). Opsi prior bigram
#   alfabet sandi dan TTT khusus mesin TR hanya dinyalakan bila lolos validasi pada potongan holdout yang belum dipakai.
#   Semua otomatis, seed tetap, prosedur identik untuk setiap mesin. Pengaturan dipilih dengan **CV lokal**, bukan leaderboard.
# * **Validasi:** 1.500 mesin holdout tidak pernah dilatih (T-sim: 6 baris panjang sebagai support, 5 baris pendek sebagai query)
#   dan 1.500 baris TR-sim dikeluarkan dari training (mesin dikenal, kalimat baru). CV = (4250*T + 450*TR)/4700.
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
ENSEMBLE_EXCLUDE = [e for e in os.environ.get('KB_EXCLUDE', '').split(',') if e]   # stages to leave out of the ensemble
ENSEMBLE = [(s['exp'], f) for s in STAGES for f in (('best.pt', 'last.pt') if s['exp'] in ('kebersamaan_v1', 'kebersamaan_m2')
                                                     else ('best.pt',))]   # missing members are skipped
# Parallel workers: with >= 2 GPUs (Kaggle "GPU T4 x2") pending stages train side by side (one GPU each) and test
# inference is split over the GPUs. Workers run this same code as a script (KB_CHILD = 'train' | 'infer').
N_GPU = int(os.environ.get('KB_NGPU', torch.cuda.device_count()))
CHILD = os.environ.get('KB_CHILD')
SHARD = (int(os.environ.get('KB_SHARD', 0)), int(os.environ.get('KB_NSHARD', 1)))
KB_SRC_B64 = None   # filled at build time with this notebook's code (zlib + base64) -> lets the notebook start workers
# Inference settings chosen on local CV (holdout machines 400-599 + TR-sim 400-599, no TTT):
#   v1 best.pt: mode B beam 8: 0.720 | mode A beam 4: 0.733 | A+B: 0.755 | A+B x 4 support orders: 0.761 (2x slower)
#   v1 best.pt + last.pt, A+B: 0.765   -> more models is better value than more support orders (n_perm=1)
# Mode A weighted in the A+B mixture (holdout 400-599): v1 best+last wA 1/2/4 -> 0.765/0.771/0.775;
# v1 b+l + m2 b+l wA 1/2/4 -> 0.792/0.794/0.801
# prior_bigram / ttt_only (TTT for TR machines only) stay off until validated on a fresh holdout slice
INFER = dict(modes='AB', beam=8, beam_A=4, n_perm=1, ttt_steps=0, ttt_lr=1e-4, ttt_batch=8, ttt_max_rows=7, wA=4.0,
             prior_bigram=0.0, ttt_only=None)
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

def bigram_prior(support):
    """Share of a candidate's letter bigrams that occur in the support outputs of the machine (its 'cipher alphabet')."""
    bigs = set(w[k:k + 2] for I, O in support for w in O for k in range(len(w) - 1))
    return lambda c: (sum(c[k:k + 2] in bigs for k in range(len(c) - 1)) / (len(c) - 1)) if len(c) > 1 else 1.0

def run_inference(models, eps, beam=4, n_perm=1, modes='B', beam_A=4, ttt_steps=0, ttt_lr=1e-4, ttt_batch=8,
                  ttt_max_rows=None, seed=SEED, cache_path=None, progress_every=0, shard=None, wA=1.0,
                  prior_bigram=0.0, ttt_only=None):
    """Predict every query of `eps` -> {qid: (pred_1, pred_2)} with an ensemble of models (probabilities averaged).
    prior_bigram > 0: rank by log(prob) + prior_bigram * bigram_prior(candidate). ttt_only='TR': TTT only for TR machines.
    Optional on-disk cache makes it resumable; the top-12 candidates of every query are kept in <cache>_cands.json."""
    models = models if isinstance(models, (list, tuple)) else [models]
    done = {}
    if cache_path and os.path.exists(cache_path):
        done = json.load(open(cache_path))
    # x.json -> x_cands.json ; x.json.shard0 -> x_cands.json.shard0 (merged like the prediction caches)
    cand_path = (cache_path.replace('.json', '_cands.json', 1) if '.json' in cache_path else cache_path + '_cands') if cache_path else None
    cands_store = json.load(open(cand_path)) if cand_path and os.path.exists(cand_path) else {}
    ttts = [TTT(m) for m in models] if ttt_steps > 0 else None
    adapted = [False] * len(models)
    ttt_kinds = (ttt_only,) if isinstance(ttt_only, str) else ttt_only   # 'TR' -> ('TR',)  (a plain 'T' in 'TR' is True!)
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
            if ttts and (ttt_kinds is None or ep['kind'] in ttt_kinds):
                ttts[k].reset(); ttts[k].adapt(ep['support'], ttt_steps, ttt_lr, ttt_batch, seed * 100003 + i, max_rows=ttt_max_rows)
                adapted[k] = True
            elif ttts and adapted[k]:
                ttts[k].reset(); adapted[k] = False
            c = predict_episode(m, ep, beam=beam, n_perm=n_perm, rng=np.random.RandomState(seed * 7919 + i), modes=modes, beam_A=beam_A, wA=wA)
            for qid, lst in c.items():
                for w, pr in lst:
                    agg[qid][w] += pr / len(models)
        prior = bigram_prior(ep['support']) if prior_bigram else None
        for q in ep['queries']:
            cands = sorted(agg[q['qid']].items(), key=lambda x: -x[1])
            cands_store[q['qid']] = [[w, float(pr)] for w, pr in cands[:12]]
            if prior:
                cands = sorted(((w, math.log(pr + 1e-12) + prior_bigram * prior(w)) for w, pr in cands), key=lambda x: -x[1])
            done[q['qid']] = list(top2(cands, q['input'], ep['support']))
        new += 1
        if cache_path and new % 50 == 0:
            json.dump(done, open(cache_path + '.tmp', 'w')); os.replace(cache_path + '.tmp', cache_path)
            json.dump(cands_store, open(cand_path + '.tmp', 'w')); os.replace(cand_path + '.tmp', cand_path)
        if progress_every and new % progress_every == 0:
            el = time.time() - t0
            log(f'  inference {new}/{n_todo} | {el / new:.2f}s/machine | ETA {(n_todo - new) * el / new / 60:.1f} min')
    if ttts:
        for t in ttts:
            t.reset()
    if cache_path:
        json.dump(done, open(cache_path + '.tmp', 'w')); os.replace(cache_path + '.tmp', cache_path)
        json.dump(cands_store, open(cand_path + '.tmp', 'w')); os.replace(cand_path + '.tmp', cand_path)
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
        if exp in ENSEMBLE_EXCLUDE:
            log(f'  ensemble member excluded by ENSEMBLE_EXCLUDE: {exp}/{f}'); continue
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
TAG = (f"{INFER['modes']}b{INFER['beam']}a{INFER['beam_A']}p{INFER['n_perm']}t{INFER['ttt_steps']}{INFER.get('ttt_only') or ''}"
       f"r{INFER['ttt_max_rows'] or 0}w{INFER.get('wA', 1.0):g}g{INFER.get('prior_bigram', 0.0):g}_{MODEL_FP}")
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
    for _c in (REPORT_CACHE, TEST_CACHE, REPORT_CACHE[:-5] + '_cands.json', TEST_CACHE[:-5] + '_cands.json'):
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
