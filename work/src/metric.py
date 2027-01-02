"""Official metric re-implementation: Accuracy@2, exact match, case-sensitive,
leading/trailing whitespace ignored. Empty prediction = wrong.
"""
import numpy as np
import pandas as pd

W_T, W_TR = 4250, 450  # number of test queries per type


def _norm(x) -> str:
    return '' if x is None else str(x).strip()


def hit_at_2(truth, p1, p2) -> bool:
    t = _norm(truth)
    a, b = _norm(p1), _norm(p2)
    return (a != '' and a == t) or (b != '' and b == t)


def acc_at_2(truth, pred1, pred2) -> float:
    truth, pred1, pred2 = list(truth), list(pred1), list(pred2)
    assert len(truth) == len(pred1) == len(pred2)
    return float(np.mean([hit_at_2(t, a, b) for t, a, b in zip(truth, pred1, pred2)])) if truth else float('nan')


def combined_cv(acc_T: float, acc_TR: float) -> float:
    return (W_T * acc_T + W_TR * acc_TR) / (W_T + W_TR)


def score_predictions(qdf: pd.DataFrame, preds: dict) -> dict:
    """qdf: flat queries (qid, kind, target, ...); preds: qid -> (p1, p2).

    Returns acc per kind, combined CV and the per-query hit column (added to qdf copy).
    """
    q = qdf.copy()
    q['pred_1'] = [preds[i][0] for i in q['qid']]
    q['pred_2'] = [preds[i][1] for i in q['qid']]
    q['hit'] = [hit_at_2(t, a, b) for t, a, b in zip(q['target'], q['pred_1'], q['pred_2'])]
    q['hit1'] = [_norm(a) == _norm(t) and _norm(a) != '' for t, a in zip(q['target'], q['pred_1'])]
    res = {}
    for k in ('T', 'TR'):
        s = q[q['kind'] == k]
        res[f'acc_{k}'] = float(s['hit'].mean()) if len(s) else float('nan')
        res[f'acc1_{k}'] = float(s['hit1'].mean()) if len(s) else float('nan')
        res[f'n_{k}'] = int(len(s))
    if res['n_T'] and res['n_TR']:
        res['cv'] = combined_cv(res['acc_T'], res['acc_TR'])
    else:
        res['cv'] = res['acc_T'] if res['n_T'] else res['acc_TR']
    return res, q


def check_submission(sub: pd.DataFrame, sample: pd.DataFrame):
    """Format validation: same row_ids exactly once, 3 columns, no empty values."""
    assert list(sub.columns) == ['row_id', 'pred_1', 'pred_2'], sub.columns
    assert sub['row_id'].is_unique, 'duplicate row_id'
    assert set(sub['row_id']) == set(sample['row_id']), 'row_id mismatch with sample_submission'
    assert len(sub) == len(sample)
    for c in ('pred_1', 'pred_2'):
        assert sub[c].notna().all() and (sub[c].astype(str).str.strip() != '').all(), f'empty {c}'
    return True
