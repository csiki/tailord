"""Sparse teacher logits (top-k, packed) and the chunked KD loss.

Packed entry (uint32): idx << 14 | round(-logprob * 512) clamped to 16383 (logprob resolution 0.002 nats, floor -32).
Teacher store: data/qad/tl_<teacher>.u32 = memmap [n_seq, L, K] (pool order), val in tl_<teacher>_val.u32.
Loss per position: forward KL over the (top-k ∪ rest-bucket) partition of the vocabulary:
    KL = sum_i p_t(i) (log p_t(i) - log p_s(i)) + r_t (log r_t - log r_s),   r = 1 - sum_top p
(exact KL of the coarse-grained distributions; the student's full softmax is used for p_s).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

QS = 512.0
QMAX = 16383


def pack(idx: torch.Tensor, lp: torch.Tensor) -> torch.Tensor:
    q = torch.clamp(torch.round(-lp.float() * QS), 0, QMAX).to(torch.int64)
    return (idx.to(torch.int64) << 14) | q


def unpack(p: torch.Tensor):
    p = p.to(torch.int64)
    return p >> 14, -(p & QMAX).float() / QS


def open_store(path, n_seq, L, K, mode="r"):
    return np.lib.format.open_memmap(path, mode=mode, dtype=np.uint32, shape=(n_seq, L, K)) if mode == "w+" else \
        np.load(path, mmap_mode=mode)


@torch.no_grad()
def teacher_topk(h: torch.Tensor, head: torch.Tensor, k: int = 64, chunk: int = 2048) -> torch.Tensor:
    """h [T, d] final hidden; head [V, d] -> packed [T, k] int64."""
    out = []
    for c in range(0, h.shape[0], chunk):
        lg = F.linear(h[c:c + chunk], head).float()
        lp = lg - torch.logsumexp(lg, -1, keepdim=True)
        v, i = lp.topk(k, -1)
        out.append(pack(i, v))
        del lg, lp
    return torch.cat(out)


def _kd_chunk(h, head, t_idx, t_lp):
    lg = F.linear(h, head).float()
    lse = torch.logsumexp(lg, -1, keepdim=True)
    lps = lg.gather(-1, t_idx) - lse
    pt = t_lp.exp()
    rt = (1 - pt.sum(-1)).clamp_min(1e-6)
    rs = (1 - lps.exp().sum(-1)).clamp_min(1e-6)
    kl = (pt * (t_lp - lps)).sum(-1) + rt * (rt.log() - rs.log())
    return kl.sum()


def kd_loss(h: torch.Tensor, head: torch.Tensor, packed: torch.Tensor, chunk: int = 1024, grad: bool = True):
    """h [T, d] (student final hidden, normed), packed [T, k] teacher entries for the same positions.
    Returns the summed KL (divide by T outside). Logits are never stored: each chunk is recomputed in backward."""
    idx, lp = unpack(packed)
    tot = h.new_zeros((), dtype=torch.float32)
    for c in range(0, h.shape[0], chunk):
        args = (h[c:c + chunk], head, idx[c:c + chunk], lp[c:c + chunk])
        tot = tot + (checkpoint(_kd_chunk, *args, use_reentrant=False) if grad else _kd_chunk(*args))
    return tot
