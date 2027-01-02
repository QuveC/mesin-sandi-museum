"""Shared utilities: environment/paths, seeding, plotting, logging.

Works both on Google Colab (Drive mounted at /content/drive) and locally
(searches upward from the CWD for train.csv, or uses $TASK3_DATA_DIR).
"""
import os
import sys
import json
import time
import random
import shutil
import logging

import numpy as np


# ----------------------------------------------------------------------------- env / paths
def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def find_data_dir() -> str:
    env = os.environ.get('TASK3_DATA_DIR')
    if env:
        return env
    if in_colab():
        return '/content/drive/MyDrive/task-3'
    p = os.path.abspath(os.getcwd())
    for _ in range(6):
        if os.path.exists(os.path.join(p, 'train.csv')):
            return p
        p = os.path.dirname(p)
    raise FileNotFoundError('train.csv not found upward from CWD; set $TASK3_DATA_DIR')


def get_paths(data_dir: str = None) -> dict:
    data_dir = data_dir or find_data_dir()
    work = os.path.join(data_dir, 'work')
    P = dict(
        DATA_DIR=data_dir,
        WORK_DIR=work,
        SRC_DIR=os.path.join(work, 'src'),
        NB_DIR=os.path.join(work, 'notebooks'),
        PLOT_DIR=os.path.join(work, 'plots'),
        PLOT_DATA_DIR=os.path.join(work, 'plots', 'data'),
        CKPT_DIR=os.path.join(work, 'ckpt'),
        LOG_DIR=os.path.join(work, 'logs'),
        SPLIT_DIR=os.path.join(work, 'splits'),
        SUB_DIR=os.path.join(work, 'submissions'),
    )
    for k, v in P.items():
        if k != 'DATA_DIR':
            os.makedirs(v, exist_ok=True)
    return P


def local_data_dir(P: dict) -> str:
    """On Colab copy the CSVs from Drive to local disk (/content/data) once; locally use DATA_DIR."""
    if not in_colab():
        return P['DATA_DIR']
    dst = '/content/data'
    os.makedirs(dst, exist_ok=True)
    for f in ('train.csv', 'test.csv', 'sample_submission.csv'):
        s, d = os.path.join(P['DATA_DIR'], f), os.path.join(dst, f)
        if not os.path.exists(d) or os.path.getsize(d) != os.path.getsize(s):
            shutil.copy(s, d)
    return dst


# ----------------------------------------------------------------------------- seeding
def seed_everything(seed: int = 42, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ----------------------------------------------------------------------------- plotting
_PLOT_DIR = None


def set_plot_dir(d: str):
    global _PLOT_DIR
    _PLOT_DIR = d
    os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(d, 'data'), exist_ok=True)


def save_plot(name, fig=None, show=True, plot_dir=None):
    """Save figure to Drive (PNG 150 dpi + PDF), then show & close."""
    import matplotlib.pyplot as plt
    d = plot_dir or _PLOT_DIR
    assert d is not None, 'call set_plot_dir() first'
    fig = fig or plt.gcf()
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(d, f'{name}.{ext}'), dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)


def save_plot_data(name, df, plot_dir=None):
    """Save the raw data behind a plot as CSV (PLOT_DIR/data/<name>.csv)."""
    d = plot_dir or _PLOT_DIR
    df.to_csv(os.path.join(d, 'data', f'{name}.csv'), index=False)


# ----------------------------------------------------------------------------- logging
def get_logger(name: str, logfile: str = None) -> logging.Logger:
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    if not lg.handlers:
        fmt = logging.Formatter('%(asctime)s | %(message)s', '%m-%d %H:%M:%S')
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        lg.addHandler(sh)
        if logfile:
            os.makedirs(os.path.dirname(logfile), exist_ok=True)
            fh = logging.FileHandler(logfile, encoding='utf-8')
            fh.setFormatter(fmt)
            lg.addHandler(fh)
    return lg


def append_experiment(work_dir: str, row: dict):
    """Append one experiment record to experiments.md (markdown table) + experiments.jsonl."""
    with open(os.path.join(work_dir, 'experiments.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    md = os.path.join(work_dir, 'experiments.md')
    cols = ['date', 'exp', 'config', 'cv_T', 'cv_TR', 'cv', 'train_time', 'notes']
    new = not os.path.exists(md)
    with open(md, 'a', encoding='utf-8') as f:
        if new:
            f.write('# Experiments log\n\nCV = (4250*CV_T + 450*CV_TR)/4700, Acc@2, local holdout.\n\n')
            f.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
        vals = []
        for c in cols:
            v = row.get(c, '')
            vals.append(f'{v:.4f}' if isinstance(v, float) else str(v).replace('|', '/'))
        f.write('| ' + ' | '.join(vals) + ' |\n')


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self):
        return time.time() - self.t0
