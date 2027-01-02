# %% [markdown]
# # 02 — Training transformer meta-learning (char-level, in-context) dengan checkpoint & resume otomatis
#
# **Model:** decoder-only transformer char-level (RoPE, RMSNorm, SwiGLU, SDPA), ±26M parameter (konfigurasi T4).
#
# **Format episode** (satu barisan token per mesin):
# ```
# <bos> <s> kiwo > krwr | nudam > njdjm | ... </s>   <s> ... </s>   (k baris support, format FULL)
#       <q> nipu , ora , eskunla > nsokodnld |                     (1-3 baris, format QUERY)
# ```
# * Alignment per kata gratis (jumlah kata in = out), jadi setiap kata output ditulis tepat setelah kata inputnya.
#   Ini cocok dengan sifat mesin yang **kausal** (EDA: sandi kata ke-j hanya bergantung pada kata 0..j).
# * Embedding: token + tipe (huruf input / `>` / huruf output / `|`) + **indeks kata dalam kalimat** + **posisi huruf dalam kata**.
# * **Loss** pada semua huruf output dan `|`. Setiap kalimat support memprediksi sandinya dengan kalimat-kalimat sebelumnya
#   sebagai konteks (supervisi 13× lebih padat), ditambah baris QUERY yang memprediksi sandi kata terakhir saja.
# * **Augmentasi** hanya berupa resampling subset dan urutan baris asli dalam satu `task_id` (on-the-fly), tanpa data sintetis.
#   Regime "T-like" (50%): 4-8 baris panjang sebagai support dan baris pendek sebagai query.
#   Regime umum: 5-12 baris acak. Kata terakhir query dijaga agar tidak muncul di support, sama seperti test.
# * Holdout 1.500 mesin **tidak pernah** dilatih. 1.500 baris TR-sim dikeluarkan dari training.
#
# **Ketahanan Colab:** `last.pt` disimpan setiap 15 menit (model, optimizer, scaler, step, RNG, history, best CV) ke Drive,
# `best.pt` disimpan saat CV naik, plot loss dan CV diperbarui di Drive setiap checkpoint, dan log ditulis ke
# `WORK_DIR/logs/<exp>.log`. **Jalankan ulang notebook ini setelah disconnect: training otomatis lanjut dari `last.pt`.**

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
os.chdir(WORK_DIR)

# %%
# Dependencies: Colab already ships torch / numpy / pandas / matplotlib. Pinned versions are in requirements.txt.
import json, subprocess, time
import torch
from src import common, train as TRN
P = common.get_paths(DATA_DIR)
common.local_data_dir(P)   # copy CSVs to local disk once
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout[:1200])
print('torch', torch.__version__, '| cuda', torch.cuda.is_available())

# %% [markdown]
# ## 1. Konfigurasi otomatis sesuai GPU
# T4 tidak mendukung bf16 secara efisien, jadi dipakai fp16 + GradScaler. L4/A100 memakai bf16. Ukuran model dan batch
# (dalam token) disesuaikan dengan VRAM. `total_steps` dihitung dari benchmark kecepatan agar jadwal cosine selesai dalam `HOURS`.

# %%
EXP = 'e1'            # experiment name -> WORK_DIR/ckpt/e1/
HOURS = 7.0           # training budget for this run (<= ~11h Colab session); resume continues the same schedule
name = torch.cuda.get_device_name(0)
mem = torch.cuda.get_device_properties(0).total_memory / 1e9
if any(g in name for g in ('A100', 'H100')):
    CFG = dict(d_model=512, n_layers=10, n_heads=8, tokens_per_batch=48000, lr=6e-4)
elif 'L4' in name or mem > 20:
    CFG = dict(d_model=512, n_layers=8, n_heads=8, tokens_per_batch=32000, lr=5e-4)
else:  # T4 16GB (or smaller)
    CFG = dict(d_model=512, n_layers=8, n_heads=8, tokens_per_batch=24000 if mem > 12 else 12000, lr=5e-4)
CFG.update(exp=EXP, eval_every=2000, eval_T_machines=300, eval_TR_machines=300, ckpt_minutes=15.0,
           max_hours=min(HOURS + 0.5, 11.3), warmup=1000)
print(name, f'{mem:.0f}GB ->', CFG)

# %%
ckpt_last = f"{P['CKPT_DIR']}/{EXP}/last.pt"
if os.path.exists(ckpt_last):
    print('last.pt found -> training will RESUME with its saved config (schedule unchanged).')
    CFG['total_steps'] = json.load(open(f"{P['CKPT_DIR']}/{EXP}/config.json"))['total_steps']
else:
    b = TRN.bench(CFG, n_steps=25)
    print('benchmark:', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items()})
    eval_overhead = 0.08   # periodic holdout evaluation + checkpoints
    CFG['total_steps'] = int(HOURS * 3600 * (1 - eval_overhead) / b['sec_per_step'])
print('total_steps =', CFG['total_steps'])

# %% [markdown]
# ## 2. Training
# Proses dijalankan sebagai subprocess agar log langsung mengalir. Log juga ditulis ke Drive (`logs/<exp>.log`).
# Jika Colab terputus, jalankan ulang semua sel. Sel ini akan melanjutkan dari `last.pt`.

# %%
args = ' '.join(f'{k}={v}' for k, v in CFG.items())
t0 = time.time()
!cd "{WORK_DIR}" && python -u -m src.train {args} 2>&1 | grep --line-buffered -v -i warning
print(f'session wall time: {(time.time() - t0) / 3600:.2f} h')

# %% [markdown]
# ## 3. Hasil: kurva loss dan CV vs step (dibaca ulang dari Drive)

# %%
from IPython.display import Image, display
for f in (f'02_{EXP}_train_loss_curve.png', f'02_{EXP}_cv_acc2_vs_step.png'):
    p = f"{P['PLOT_DIR']}/{f}"
    if os.path.exists(p):
        display(Image(p))

# %%
import pandas as pd, datetime
st = torch.load(f"{P['CKPT_DIR']}/{EXP}/best.pt", map_location='cpu', weights_only=False)
ev = pd.DataFrame(st['hist']['eval'])
print(ev.tail(10).round(4).to_string(index=False))
best = ev.loc[ev.cv.idxmax()]
hrs = pd.DataFrame(torch.load(ckpt_last, map_location='cpu', weights_only=False)['hist']['train'])['hours'].max()
common.append_experiment(WORK_DIR, dict(
    date=datetime.date.today().isoformat(), exp=EXP,
    config=f"d{st['model_cfg']['d_model']} L{st['model_cfg']['n_layers']} tok{CFG['tokens_per_batch']} lr{CFG['lr']} steps{CFG['total_steps']}",
    cv_T=float(best.acc_T), cv_TR=float(best.acc_TR), cv=float(best.cv), train_time=f'{hrs:.1f}h',
    notes=f"subset eval (300 T-sim + 300 TR-sim), mode B beam2, best step {int(best.step)}"))
print(open(f'{WORK_DIR}/experiments.md', encoding='utf-8').read())
