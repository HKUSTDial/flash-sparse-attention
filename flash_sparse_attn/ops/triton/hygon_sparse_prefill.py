"""BF16 fixed-length causal GQA, threshold normalized by visible sequence length."""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _sweep(
    q,
    k,
    v,
    kh,
    first,
    last,
    m,
    d,
    threshold,
    scale: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    MASK: tl.constexpr,
    mx,
    den,
    acc,
):
    for start in range(last - N, first - 1, -N):
        pos = start + tl.arange(0, N)
        offsets = (pos[:, None] * HK + kh) * D + d[None, :]
        logits = tl.dot(q, tl.trans(tl.load(k + offsets)))
        if MASK:
            logits = tl.where(pos[None, :] <= m[:, None], logits, -float("inf"))
        curr = tl.max(logits, 1)
        skip = tl.max((curr - mx) * scale - tl.log2(den) - threshold, 0) < 0.0
        if not skip:
            new_max = tl.maximum(mx, curr)
            if MASK:
                new_max = tl.maximum(new_max, -1e6)
            prob = tl.exp2(logits * scale - new_max[:, None] * scale)
            factor = tl.exp2((mx - new_max) * scale)
            values = tl.load(v + offsets)
            acc = tl.dot(prob.to(values.dtype), values, acc * factor[:, None])
            den = den * factor + tl.sum(prob, 1)
            mx = new_max
    return mx, den, acc


@triton.jit
def _kernel(
    q,
    k,
    v,
    out,
    lse,
    S: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    T: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    h = tl.program_id(0) % H
    block = (S // M) - 1 - tl.program_id(0) // H
    b = tl.program_id(1)
    m = block * M + tl.arange(0, M)
    d = tl.arange(0, D)
    qo = ((b * S + m[:, None]) * H + h) * D + d[None, :]
    qt = tl.load(q + qo)
    k += b * S * HK * D
    v += b * S * HK * D
    kh = h // (H // HK)
    mx = tl.full((M,), -float("inf"), tl.float32)
    den = tl.full((M,), 0, tl.float32)
    acc = tl.full((M, D), 0, tl.float32)
    threshold = tl.log2(tl.minimum(T / (m + 1.0), 1.0))
    mx, den, acc = _sweep(
        qt,
        k,
        v,
        kh,
        block * M,
        (block + 1) * M,
        m,
        d,
        threshold,
        SCALE,
        HK,
        D,
        N,
        True,
        mx,
        den,
        acc,
    )
    mx, den, acc = _sweep(
        qt,
        k,
        v,
        kh,
        0,
        block * M,
        m,
        d,
        threshold,
        SCALE,
        HK,
        D,
        N,
        False,
        mx,
        den,
        acc,
    )
    tl.store(out + qo, acc / den[:, None])
    tl.store(
        lse + (b * H + h) * S + m, (mx * SCALE + tl.log2(den)) * 0.6931471805599453
    )


def sparse_prefill(q, k, v, config=(128, 64, 4), threshold=1.0, **compiler_options):
    b, s, h, d = q.shape
    kh = k.shape[2]
    bm, bn, w = config
    if (
        not all(
            t.device == q.device and t.is_contiguous() and t.dtype == torch.bfloat16
            for t in (q, k, v)
        )
        or k.shape != v.shape
        or k.shape != (b, s, kh, d)
        or h % kh
        or s % bm
        or bm % bn
        or d != 128
        or threshold <= 0
    ):
        raise ValueError(
            "Expected contiguous BF16 BSHD, equal Q/K sequence length, D=128, full tiles, and positive threshold"
        )
    out = torch.empty_like(q)
    lse = torch.empty((b, h, s), device=q.device, dtype=torch.float32)
    _kernel[(s // bm * h, b)](
        q,
        k,
        v,
        out,
        lse,
        s,
        h,
        kh,
        d,
        d**-0.5 * math.log2(math.e),
        threshold,
        bm,
        bn,
        num_warps=w,
        num_stages=1,
        **compiler_options
    )
    return out, lse
