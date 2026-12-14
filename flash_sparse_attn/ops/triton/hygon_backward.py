"""Fixed-shape causal GQA backward with independent dQ and dK/dV reductions."""
import math
import torch
import triton
import triton.language as tl

from .hygon_dense_backward import dense_gradients

_SCALE = tl.constexpr(128**-0.5)
_SCALE_LOG2 = tl.constexpr(128**-0.5 * math.log2(math.e))

@triton.jit
def _delta(O, G, Delta, S: tl.constexpr):
    h = tl.program_id(1)
    m = tl.program_id(0) * 16 + tl.arange(0, 16)
    d = tl.arange(0, 128)
    idx = (m[:, None] * 32 + h) * 128 + d[None, :]
    o = tl.load(O + idx).to(tl.float32)
    g = tl.load(G + idx).to(tl.float32)
    tl.store(Delta + h * S + m, tl.sum(o * g, 1))

@triton.jit
def _keep_tiles(Q, K, L, Mask, S: tl.constexpr):
    h = tl.program_id(2)
    mi = tl.program_id(0)
    ni = tl.program_id(1)
    addr = (h * (S // 64) + mi) * (S // 128) + ni
    if mi * 64 + 64 <= ni * 128:
        tl.store(Mask + addr, 0)
    else:
        m = mi * 64 + tl.arange(0, 64)
        n = ni * 128 + tl.arange(0, 128)
        d = tl.arange(0, 128)
        q = tl.load(Q + (m[:, None] * 32 + h) * 128 + d[None, :])
        k = tl.load(K + (n[:, None] * 8 + h // 4) * 128 + d[None, :])
        diff = tl.dot(k, tl.trans(q)) * _SCALE_LOG2 - tl.load(L + h * S + m)[None, :] * 1.4426950408889634
        diff += tl.log2(m + 1.0)[None, :]
        keep = tl.max(tl.where(n[:, None] <= m[None, :], diff, -float('inf'))) >= 0.0
        tl.store(Mask + addr, keep.to(tl.int8))

@triton.jit
def _backward_tiles(Q, K, V, G, L, Delta, DQ, DK, DV, Mask, S: tl.constexpr, M: tl.constexpr, N: tl.constexpr, QUERY: tl.constexpr, SPARSE: tl.constexpr):
    h = tl.program_id(1)
    kh = h // 4
    d = tl.arange(0, 128)
    scale: tl.constexpr = _SCALE
    scale2: tl.constexpr = _SCALE_LOG2
    b = tl.program_id(0)
    if QUERY:
        m = b * M + tl.arange(0, M)
        idx = (m[:, None] * 32 + h) * 128 + d[None, :]
        q = tl.load(Q + idx)
        g = tl.load(G + idx)
        l = tl.load(L + h * S + m) * 1.4426950408889634
        dl = tl.load(Delta + h * S + m)
        acc = tl.full((M, 128), 0, tl.float32)
        for j in range(0, tl.cdiv((b + 1) * M, N)):
            if not SPARSE or tl.load(Mask + (h * (S // 64) + b * M // 64) * (S // 128) + j * N // 128) != 0:
                n = j * N + tl.arange(0, N)
                ki = (n[:, None] * 8 + kh) * 128 + d[None, :]
                k = tl.load(K + ki)
                v = tl.load(V + ki)
                logits = tl.dot(q, tl.trans(k)) * scale2 - l[:, None]
                p = tl.where(n[None, :] <= m[:, None], tl.exp2(logits), 0.0)
                dp = tl.dot(g, tl.trans(v))
                ds = (p * (dp - dl[:, None])).to(tl.bfloat16)
                acc = tl.dot(ds, k, acc)
        tl.store(DQ + idx, acc * scale)
    else:
        n = b * N + tl.arange(0, N)
        ki = (n[:, None] * 8 + kh) * 128 + d[None, :]
        k = tl.load(K + ki)
        v = tl.load(V + ki)
        ak = tl.full((N, 128), 0, tl.float32)
        av = tl.full((N, 128), 0, tl.float32)
        for j in range(b * N // M, S // M):
            if not SPARSE or tl.load(Mask + (h * (S // 64) + j * M // 64) * (S // 128) + b * N // 128) != 0:
                m = j * M + tl.arange(0, M)
                idx = (m[:, None] * 32 + h) * 128 + d[None, :]
                q = tl.load(Q + idx)
                g = tl.load(G + idx)
                l = tl.load(L + h * S + m) * 1.4426950408889634
                dl = tl.load(Delta + h * S + m)
                logits = tl.dot(k, tl.trans(q)) * scale2 - l[None, :]
                p = tl.where(n[:, None] <= m[None, :], tl.exp2(logits), 0.0)
                av = tl.dot(p.to(tl.bfloat16), g, av)
                dp = tl.dot(v, tl.trans(g))
                ds = (p * (dp - dl[None, :])).to(tl.bfloat16)
                ak = tl.dot(ds, q, ak)
        off = (h * S + n[:, None]) * 128 + d[None, :]
        tl.store(DK + off, ak * scale)
        tl.store(DV + off, av)

@triton.jit
def _combine(A, B, K, V, S: tl.constexpr, first_kv_head=0):
    n = tl.program_id(0) * 8 + tl.arange(0, 8)
    h = tl.program_id(1)
    d = tl.arange(0, 128)
    src = (h * 4 * S + n[:, None]) * 128 + d[None, :]
    a = tl.full((8, 128), 0, tl.float32)
    b = tl.full((8, 128), 0, tl.float32)
    for i in tl.static_range(4):
        a += tl.load(A + src + i * S * 128)
        b += tl.load(B + src + i * S * 128)
    dst = (n[:, None] * 8 + h + first_kv_head) * 128 + d[None, :]
    tl.store(K + dst, a)
    tl.store(V + dst, b)

def causal_backward(q, k, v, out, lse, dout, sparse):
    length = q.shape[1]
    dq = torch.empty_like(q)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    if not sparse:
        dense_gradients(q, k, v, out, dout, lse, dq, dk, dv, _combine)
        return dq, dk, dv

    delta = torch.empty_like(lse)
    _delta[(length // 16, 32)](out, dout, delta, length)
    # Accumulate the four GQA query heads in FP32 before casting to BF16.
    dk_heads = torch.empty((32, length, 128), device=q.device, dtype=torch.float32)
    dv_heads = torch.empty_like(dk_heads)
    # Match the original backward skip predicate on its 64 by 128 tiles.
    mask = torch.empty((32, length // 64, length // 128), device=q.device, dtype=torch.int8)
    _keep_tiles[(length // 64, length // 128, 32)](
        q, k, lse, mask, length, num_warps=4, num_stages=1,
    )
    for compute_dq in (True, False):
        _backward_tiles[(length // 32, 32)](
            q, k, v, dout, lse, delta, dq, dk_heads, dv_heads, mask,
            length, 32, 32, compute_dq, sparse, num_warps=2, num_stages=1,
        )
    _combine[(length // 8, 8)](dk_heads, dv_heads, dk, dv, length)
    return dq, dk, dv
