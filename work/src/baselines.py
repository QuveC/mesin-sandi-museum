"""Lookup baselines (sanity check for the pipeline; generic code, same for every machine).

freq    : last query word seen in support -> its most frequent ciphers.
context : same, but candidates are ranked by how much of the preceding context
          matches (full prefix match is exact because the machine is causal),
          then same word position, then frequency.
Fallback when the word is not in support: the input word itself (never empty).
"""
from collections import Counter


def _occurrences(support, w):
    occ = []
    for I, O in support:
        for j, a in enumerate(I):
            if a == w:
                occ.append((I, j, O[j]))
    return occ


def lookup_predict(support, query_words, mode='freq'):
    w = query_words[-1]
    jq = len(query_words) - 1
    occ = _occurrences(support, w)
    if not occ:
        return [w, w], False
    cnt = Counter(o for _, _, o in occ)
    if mode == 'freq':
        ranked = [o for o, _ in cnt.most_common()]
    else:
        best = {}
        for I, j, o in occ:
            k = 0  # number of matching preceding words (backwards)
            while k < j and k < jq and I[j - 1 - k] == query_words[jq - 1 - k]:
                k += 1
            full = int(j == jq and k == jq)
            key = (full, k, int(j == jq), cnt[o])
            if o not in best or key > best[o]:
                best[o] = key
        ranked = sorted(best, key=lambda o: best[o], reverse=True)
    p1 = ranked[0]
    p2 = ranked[1] if len(ranked) > 1 else (w if w != p1 else p1)
    return [p1, p2], True


def charsub_predict(support, query_words):
    """Context-free char substitution learned from length-preserving support words.

    Each input letter -> its most frequent output letter (position-aligned).
    pred_2 = second best mapping for the most ambiguous letter. Unknown letter -> itself.
    """
    from collections import defaultdict
    m = defaultdict(Counter)
    for I, O in support:
        for a, b in zip(I, O):
            if len(a) == len(b):
                for x, y in zip(a, b):
                    m[x][y] += 1
    w = query_words[-1]
    p1, amb, alt = [], (2.0, -1), None
    for i, ch in enumerate(w):
        mc = m[ch].most_common(2) if ch in m else []
        p1.append(mc[0][0] if mc else ch)
        if len(mc) > 1:
            ratio = mc[1][1] / mc[0][1]
            if -ratio < amb[0]:
                amb, alt = (-ratio, i), mc[1][0]
    p1 = ''.join(p1)
    if alt is not None:
        i = amb[1]
        p2 = p1[:i] + alt + p1[i + 1:]
    else:
        p2 = w if w != p1 else p1
    return [p1, p2]


def run_baseline(episodes, fn):
    return {q['qid']: fn(e['support'], q['input']) for e in episodes for q in e['queries']}


def run_lookup(episodes, mode='freq'):
    preds, covered = {}, {}
    for e in episodes:
        for q in e['queries']:
            p, c = lookup_predict(e['support'], q['input'], mode)
            preds[q['qid']] = p
            covered[q['qid']] = c
    return preds, covered
