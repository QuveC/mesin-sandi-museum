"""Data loading, task-level split and validation episodes that mimic the test set.

Facts used (verified on train.csv only):
  * every train machine has 13 rows; rows 00-07 are long (5-8 words, like test
    `support`), rows 08-12 are short (1-7 words, like test `query`).
  * the cipher is a causal, deterministic transducer per sentence: the output of
    word j depends only on input words 0..j (100% consistent on 32k prefix groups).

Validation (never uses test content, only test task_id list to protect TR ids):
  * T-sim  : holdout machines (never trained on). support = 6 random rows of 00-07,
             queries = rows 08-12 (5 queries)  -> mirrors the 850 `T.....` machines.
  * TR-sim : machines that ARE trained on, but one short row (08-12) is removed from
             training and used as query; support = the other 12 rows
             -> mirrors the 150 `TR.....` machines (new sentence of a known machine).
  * CV = (4250*acc_T + 450*acc_TR) / 4700.
"""
import os
import json
from collections import defaultdict

import numpy as np
import pandas as pd

LONG_ROWS = tuple(range(0, 8))
SHORT_ROWS = tuple(range(8, 13))


# ----------------------------------------------------------------------------- loading
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def train_machines(df: pd.DataFrame) -> dict:
    """task_id -> list of 13 rows [(in_words, out_words)] in row order."""
    df = df.sort_values(['task_id', 'row_id'])
    M = {}
    for tid, g in df.groupby('task_id', sort=True):
        M[tid] = [(i.split(), o.split()) for i, o in zip(g['input'], g['output'])]
    return M


def test_episodes(test_df: pd.DataFrame, train_M: dict) -> list:
    """Build inference episodes from test.csv.

    T machines : support = their 6 support rows (file order).
    TR machines: support = all 13 rows of the same machine in train.csv.
    Queries keep row_id; the target word is the cipher of the LAST input word.
    """
    eps = []
    for tid, g in test_df.groupby('task_id', sort=False):
        sup = g[g['role'] == 'support']
        qry = g[g['role'] == 'query']
        if len(sup) > 0:
            support = [(i.split(), o.split()) for i, o in zip(sup['input'], sup['output'])]
            kind = 'T'
        else:
            support = list(train_M[tid])
            kind = 'TR'
        queries = [dict(qid=r, input=i.split(), target=None) for r, i in zip(qry['row_id'], qry['input'])]
        eps.append(dict(task_id=tid, kind=kind, support=support, queries=queries))
    return eps


# ----------------------------------------------------------------------------- split
def eligible_query_rows(rows) -> list:
    """Short rows whose LAST word never appears in any other row of the machine.

    Mirrors the test design: in test.csv the last word of every query is absent from
    its support (aggregate check: 0% for T and 0% for TR), and in train the last word
    of rows 08-12 never appears in rows 00-07.
    """
    out = []
    for r in SHORT_ROWS:
        w = rows[r][0][-1]
        if not any(w in rows[k][0] for k in range(len(rows)) if k != r):
            out.append(r)
    return out


def make_split(M: dict, protected_ids=(), n_holdout=1500, n_trsim=1500, seed=2026) -> dict:
    """Task-level split.

    protected_ids: machines that must stay fully in training (the TR ids that appear
    in test.csv: their 13 rows are the test support), so they are never put in
    holdout/TR-sim.
    TR-sim held row = a random short row whose last word is unseen in the other 12 rows.
    """
    rng = np.random.RandomState(seed)
    cand = sorted(set(M) - set(protected_ids))
    perm = rng.permutation(len(cand))
    holdout = sorted(cand[i] for i in perm[:n_holdout])
    trsim = {}
    for i in perm[n_holdout:]:
        if len(trsim) >= n_trsim:
            break
        el = eligible_query_rows(M[cand[i]])
        if el:
            trsim[cand[i]] = int(rng.choice(el))
    trsim = dict(sorted(trsim.items()))
    return dict(seed=seed, n_protected=len(set(protected_ids)), holdout=holdout, trsim=trsim)


def save_split(split: dict, path: str):
    with open(path, 'w') as f:
        json.dump(split, f)


def load_split(path: str) -> dict:
    with open(path) as f:
        s = json.load(f)
    s['trsim'] = {k: int(v) for k, v in s['trsim'].items()}
    return s


def training_rows(M: dict, split: dict) -> dict:
    """Rows usable for training: holdout machines removed, TR-sim held rows removed.

    Returns task_id -> list of (row_idx, in_words, out_words).
    """
    hold = set(split['holdout'])
    out = {}
    for tid, rows in M.items():
        if tid in hold:
            continue
        skip = split['trsim'].get(tid, -1)
        out[tid] = [(r, i, o) for r, (i, o) in enumerate(rows) if r != skip]
    return out


# ----------------------------------------------------------------------------- validation episodes
def build_val_T(M: dict, holdout_ids, seed: int = 0, n_support: int = 6, n_machines: int = None) -> list:
    rng = np.random.RandomState(1000 + seed)
    ids = list(holdout_ids)[:n_machines] if n_machines else list(holdout_ids)
    eps = []
    for tid in ids:
        rows = M[tid]
        sup_idx = rng.choice(LONG_ROWS, size=n_support, replace=False)
        support = [rows[r] for r in sup_idx]
        queries = [dict(qid=f'{tid}_v{seed}_{r:02d}', input=rows[r][0], target=rows[r][1][-1],
                        full_target=rows[r][1], row=r) for r in SHORT_ROWS]
        eps.append(dict(task_id=tid, kind='T', seed=seed, support=support, queries=queries))
    return eps


def build_val_TR(M: dict, trsim: dict, seed: int = 0, n_machines: int = None) -> list:
    rng = np.random.RandomState(2000 + seed)
    ids = sorted(trsim)[:n_machines] if n_machines else sorted(trsim)
    eps = []
    for tid in ids:
        r = trsim[tid]
        rows = M[tid]
        sup_idx = [k for k in range(len(rows)) if k != r]
        rng.shuffle(sup_idx)
        support = [rows[k] for k in sup_idx]
        q = dict(qid=f'{tid}_x_{r:02d}', input=rows[r][0], target=rows[r][1][-1], full_target=rows[r][1], row=r)
        eps.append(dict(task_id=tid, kind='TR', seed=seed, support=support, queries=[q]))
    return eps


def flat_queries(eps: list) -> pd.DataFrame:
    recs = []
    for e in eps:
        for q in e['queries']:
            recs.append(dict(qid=q['qid'], task_id=e['task_id'], kind=e['kind'], seed=e.get('seed', 0),
                             n_words=len(q['input']), last_word=q['input'][-1], target=q.get('target')))
    return pd.DataFrame(recs)
