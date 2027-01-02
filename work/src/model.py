"""Decoder-only char transformer for in-context cipher induction.

Pre-norm (RMSNorm) blocks, RoPE, SwiGLU MLP, PyTorch SDPA attention.
Input embedding = token + type + word-index-in-sentence + char-position-in-word.

Why decoder-only (instead of the 6+6 encoder-decoder first proposed): every output
word of every support row in an episode becomes a training target conditioned on
the previous rows (13x denser supervision per episode), and inference/TTT reuse the
same causal model. Prefix KV-cache: the support block is encoded once per episode
and reused by all queries x beams.

References: Vaswani et al. 2017 (Transformer); Su et al. 2021 (RoPE, arXiv:2104.09864);
Shazeer 2020 (GLU variants, arXiv:2002.05202); Zhang & Sennrich 2019 (RMSNorm).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import tok as T


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope_cache(max_len, dim, base=10000.0, device=None):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(max_len, device=device).float()
    f = torch.outer(t, inv)
    return torch.cos(f), torch.sin(f)  # [L, dim/2]


def apply_rope(x, cos, sin):
    # x: [B, H, L, D]; cos/sin: [L, D/2]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, h, dropout=0.0):
        super().__init__()
        self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.dropout = dropout

    def _qkv(self, x, cos, sin):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def forward(self, x, cos, sin, return_kv=False):
        B, L, D = x.shape
        q, k, v = self._qkv(x, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = self.o(y.transpose(1, 2).reshape(B, L, D))
        return (y, (k, v)) if return_kv else y

    def forward_cont(self, x, cos, sin, pk, pv):
        """x: [N, Lq] continuation tokens attending to a shared prefix (pk/pv: [1,H,Lp,dh])."""
        N, Lq, D = x.shape
        q, k, v = self._qkv(x, cos, sin)
        Lp = pk.shape[2]
        K = torch.cat([pk.expand(N, -1, -1, -1), k], dim=2)
        Vv = torch.cat([pv.expand(N, -1, -1, -1), v], dim=2)
        mask = torch.ones(Lq, Lp + Lq, dtype=torch.bool, device=x.device)
        mask[:, Lp:] = torch.tril(torch.ones(Lq, Lq, dtype=torch.bool, device=x.device))
        y = F.scaled_dot_product_attention(q, K, Vv, attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(N, Lq, D))


class MLP(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, d, h, hidden, dropout=0.0):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = Attention(d, h, dropout)
        self.mlp = MLP(d, hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, return_kv=False):
        if return_kv:
            a, kv = self.attn(self.n1(x), cos, sin, return_kv=True)
        else:
            a = self.attn(self.n1(x), cos, sin)
        x = x + self.drop(a)
        x = x + self.drop(self.mlp(self.n2(x)))
        return (x, kv) if return_kv else x

    def forward_cont(self, x, cos, sin, pk, pv):
        x = x + self.attn.forward_cont(self.n1(x), cos, sin, pk, pv)
        return x + self.mlp(self.n2(x))


class CipherLM(nn.Module):
    def __init__(self, d_model=512, n_layers=8, n_heads=8, mlp_hidden=None, max_len=4096, dropout=0.0,
                 vocab=T.V):
        super().__init__()
        self.cfg = dict(d_model=d_model, n_layers=n_layers, n_heads=n_heads, mlp_hidden=mlp_hidden,
                        max_len=max_len, dropout=dropout, vocab=vocab)
        hidden = mlp_hidden or int(math.ceil(d_model * 8 / 3 / 64) * 64)
        self.tok = nn.Embedding(vocab, d_model)
        self.typ = nn.Embedding(T.N_TYPES, d_model)
        self.widx = nn.Embedding(T.MAX_WIDX + 1, d_model)
        self.cpos = nn.Embedding(T.MAX_CPOS + 1, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, hidden, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        cos, sin = rope_cache(max_len, d_model // n_heads)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith('o.weight') or n.endswith('w2.weight'):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def embed(self, tok, typ, widx, cpos):
        return self.tok(tok) + self.typ(typ) + self.widx(widx) + self.cpos(cpos)

    def forward(self, tok, typ, widx, cpos, labels=None, loss_w=None):
        L = tok.shape[1]
        x = self.embed(tok, typ, widx, cpos)
        cos, sin = self.cos[:L], self.sin[:L]
        for b in self.blocks:
            x = b(x, cos, sin)
        x = self.norm(x)
        if labels is None:
            return self.head(x)
        sel = labels >= 0  # only compute logits on target positions (cheap)
        logits = self.head(x[sel]).float()
        tgt = labels[sel]
        ce = F.cross_entropy(logits, tgt, reduction='none')
        w = loss_w[sel] if loss_w is not None else torch.ones_like(ce)
        loss = (ce * w).sum() / w.sum().clamp_min(1e-6)
        with torch.no_grad():
            acc = (logits.argmax(-1) == tgt).float().mean()
        return loss, acc

    @torch.no_grad()
    def prefix_kv(self, tok, typ, widx, cpos):
        """tok etc: [1, Lp] -> list of (k, v) per layer."""
        L = tok.shape[1]
        x = self.embed(tok, typ, widx, cpos)
        cos, sin = self.cos[:L], self.sin[:L]
        kvs = []
        for b in self.blocks:
            x, kv = b(x, cos, sin, return_kv=True)
            kvs.append(kv)
        return kvs

    @torch.no_grad()
    def forward_cont(self, kvs, tok, typ, widx, cpos):
        """Continuation [N, Lq] after a shared prefix -> logits [N, Lq, V]."""
        Lp = kvs[0][0].shape[2]
        Lq = tok.shape[1]
        x = self.embed(tok, typ, widx, cpos)
        cos, sin = self.cos[Lp:Lp + Lq], self.sin[Lp:Lp + Lq]
        for b, (pk, pv) in zip(self.blocks, kvs):
            x = b.forward_cont(x, cos, sin, pk, pv)
        return self.head(self.norm(x))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
