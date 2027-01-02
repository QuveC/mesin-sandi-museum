"""Char-level tokenization with explicit word alignment + episode sampling.

Two sentence formats share one vocabulary:

FULL (support rows, also usable for query decoding, "mode A"):
    <s> k i w o > k r w r | n u d a m > n j d j m | ... </s>
    input chars, '>' , output chars, '|' for every word (alignment is free: #words equal).
QUERY ("mode B", predict only the cipher of the LAST word):
    <q> n i p u , o r a , e s k u n l a > n s o k o d n l d |
    all input words (',' separated), then '>' and the last word's cipher.

Targets (loss) = output chars and '|' only. Input tokens are always given.
Per-token features: type, word index in sentence, char position in word.

Augmentation = only resampling / reordering ORIGINAL rows of the same task_id
(random support subsets and orders). No new words/sentences, no alphabet remap.
"""
import numpy as np

PAD, BOS, SOS, EOS, GT, BAR, QS, COMMA = range(8)
C0 = 8
CHARS = 'abcdefghijklmnopqrstuvwxyz'
V = C0 + len(CHARS)
# token types
T_SPEC, T_IN, T_GT, T_OUT, T_BAR = range(5)
N_TYPES = 5
MAX_WIDX = 15
MAX_CPOS = 31
OUT_TOKENS = np.array([C0 + i for i in range(26)] + [BAR])  # allowed generated tokens

ITOS = {PAD: '<pad>', BOS: '<bos>', SOS: '<s>', EOS: '</s>', GT: '>', BAR: '|', QS: '<q>', COMMA: ','}
ITOS.update({C0 + i: c for i, c in enumerate(CHARS)})


def ch(c: str) -> int:
    return C0 + ord(c) - 97


def decode_tokens(ts) -> str:
    return ''.join(ITOS[int(t)] if int(t) >= C0 else f' {ITOS[int(t)]} ' for t in ts)


class Seq:
    """Growable token sequence with features (python lists, cheap to append)."""
    __slots__ = ('tok', 'typ', 'widx', 'cpos', 'tgt')

    def __init__(self):
        self.tok, self.typ, self.widx, self.cpos, self.tgt = [], [], [], [], []

    def add(self, tok, typ, widx, cpos, tgt=False):
        self.tok.append(tok)
        self.typ.append(typ)
        self.widx.append(min(widx, MAX_WIDX))
        self.cpos.append(min(cpos, MAX_CPOS))
        self.tgt.append(tgt)

    def extend(self, other):
        for a in ('tok', 'typ', 'widx', 'cpos', 'tgt'):
            getattr(self, a).extend(getattr(other, a))

    def __len__(self):
        return len(self.tok)

    def arrays(self):
        return (np.array(self.tok, np.int64), np.array(self.typ, np.int64), np.array(self.widx, np.int64),
                np.array(self.cpos, np.int64), np.array(self.tgt, bool))


def add_word_in(s: Seq, w: str, j: int):
    for i, c in enumerate(w):
        s.add(ch(c), T_IN, j + 1, i)


def add_word_out(s: Seq, o: str, j: int, tgt=True, close=True):
    for i, c in enumerate(o):
        s.add(ch(c), T_OUT, j + 1, i, tgt)
    if close:
        s.add(BAR, T_BAR, j + 1, len(o), tgt)


def encode_full(I, O, tgt=True) -> Seq:
    s = Seq()
    s.add(SOS, T_SPEC, 0, 0)
    for j, (a, b) in enumerate(zip(I, O)):
        add_word_in(s, a, j)
        s.add(GT, T_GT, j + 1, len(a))
        add_word_out(s, b, j, tgt)
    s.add(EOS, T_SPEC, 0, 0)
    return s


def encode_query_prefix(I) -> Seq:
    """<q> w1 , w2 , ... wn >   (generation of the last word's cipher starts after '>')."""
    s = Seq()
    s.add(QS, T_SPEC, 0, 0)
    n = len(I)
    for j, a in enumerate(I):
        add_word_in(s, a, j)
        if j < n - 1:
            s.add(COMMA, T_SPEC, j + 1, len(a))
    s.add(GT, T_GT, n, len(I[-1]))
    return s


def encode_query(I, last_out, tgt=True) -> Seq:
    s = encode_query_prefix(I)
    add_word_out(s, last_out, len(I) - 1, tgt)
    return s


def encode_support_prefix(support) -> Seq:
    """<bos> + FULL-format support rows (no loss needed at inference)."""
    s = Seq()
    s.add(BOS, T_SPEC, 0, 0)
    for I, O in support:
        s.extend(encode_full(I, O, tgt=False))
    return s


# ----------------------------------------------------------------------------- training episodes
class EpisodeSampler:
    """Builds training sequences from original rows of one machine.

    Each episode: <bos> + k FULL support rows (loss on all their outputs, every row is
    conditioned on the previous ones) + n_q QUERY rows (loss on the last word only).
    Query rows are chosen so that their last word does not occur in the support rows
    (as in test). Two regimes:
      * T-like  (p_tlike): supports = 4..8 random long rows (00-07), queries = short rows.
      * general          : supports = random subset/order of all remaining rows.
    """

    def __init__(self, rows_by_task: dict, seed=0, p_tlike=0.5, max_queries=3, full_loss_weight=1.0,
                 query_loss_weight=1.0):
        self.tasks = sorted(rows_by_task)
        self.rows = rows_by_task
        self.rng = np.random.RandomState(seed)
        self.p_tlike = p_tlike
        self.max_queries = max_queries
        self.wf = full_loss_weight
        self.wq = query_loss_weight
        # cache encoded rows
        self._full = {}
        self._qry = {}

    def _enc_full(self, tid, k, I, O):
        key = (tid, k)
        if key not in self._full:
            self._full[key] = encode_full(I, O, tgt=True).arrays()
        return self._full[key]

    def _enc_qry(self, tid, k, I, O):
        key = (tid, k)
        if key not in self._qry:
            self._qry[key] = encode_query(I, O[-1], tgt=True).arrays()
        return self._qry[key]

    def sample(self, tid=None):
        rng = self.rng
        if tid is None:
            tid = self.tasks[rng.randint(len(self.tasks))]
        rows = self.rows[tid]  # list of (r, I, O)
        n = len(rows)
        long_i = [i for i, x in enumerate(rows) if x[0] < 8]
        short_i = [i for i, x in enumerate(rows) if x[0] >= 8]
        if rng.rand() < self.p_tlike and len(long_i) >= 4 and short_i:
            k = rng.randint(4, min(8, len(long_i)) + 1)
            sup_i = list(rng.choice(long_i, k, replace=False))
            pool_i = short_i
        else:
            perm = list(rng.permutation(n))
            k = rng.randint(min(5, n - 1), n)  # 5..n-1 supports, at least one row left
            sup_i, pool_i = perm[:k], perm[k:]
        sup = [rows[i] for i in sup_i]
        sup_words = set(w for _, I, _ in sup for w in I)
        cand = [rows[i] for i in pool_i if rows[i][1][-1] not in sup_words]
        nq = min(len(cand), rng.randint(1, self.max_queries + 1))
        qs = [cand[i] for i in rng.choice(len(cand), nq, replace=False)] if nq > 0 else []
        parts = [(np.array([BOS]), np.array([T_SPEC]), np.array([0]), np.array([0]), np.array([False]), 0.0)]
        for r, I, O in sup:
            parts.append(self._enc_full(tid, r, I, O) + (self.wf,))
        for r, I, O in qs:
            parts.append(self._enc_qry(tid, r, I, O) + (self.wq,))
        tok = np.concatenate([p[0] for p in parts])
        typ = np.concatenate([p[1] for p in parts])
        widx = np.concatenate([p[2] for p in parts])
        cpos = np.concatenate([p[3] for p in parts])
        tgt = np.concatenate([p[4] for p in parts])
        w = np.concatenate([np.full(len(p[0]), p[5], np.float32) for p in parts])
        return tok, typ, widx, cpos, tgt, w


def collate(episodes, pad_to_multiple=8):
    """Right-pad; labels[t] = tok[t+1] where tok[t+1] is a target, else -100."""
    L = max(len(e[0]) for e in episodes)
    L = (L + pad_to_multiple - 1) // pad_to_multiple * pad_to_multiple
    B = len(episodes)
    tok = np.full((B, L), PAD, np.int64)
    typ = np.zeros((B, L), np.int64)
    widx = np.zeros((B, L), np.int64)
    cpos = np.zeros((B, L), np.int64)
    lab = np.full((B, L), -100, np.int64)
    lw = np.zeros((B, L), np.float32)
    for b, (t, ty, wi, cp, tg, w) in enumerate(episodes):
        n = len(t)
        tok[b, :n], typ[b, :n], widx[b, :n], cpos[b, :n] = t, ty, wi, cp
        nxt_t = np.where(tg[1:], t[1:], -100)
        lab[b, :n - 1] = nxt_t
        lw[b, :n - 1] = np.where(tg[1:], w[1:], 0.0)
    return tok, typ, widx, cpos, lab, lw
