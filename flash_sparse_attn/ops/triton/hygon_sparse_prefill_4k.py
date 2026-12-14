"""Conservative early tile rejection for gfx936 4K sparse causal prefill."""

import math
import torch
import triton
import triton.language as tl


from .hygon_prefill_4k import _packed_value_offset, pack_values_4k


@triton.jit
def _summaries(
    K, KM, KR, S: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, BN: tl.constexpr
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    n = t * BN + tl.arange(0, BN)
    d = tl.arange(0, D)
    key = tl.load(K + (n[:, None] * HK + h) * D + d[None, :]).to(tl.float32)
    mean = (tl.sum(key, 0) / BN).to(tl.bfloat16)
    res = key - mean[None, :].to(tl.float32)
    radius = tl.sqrt(tl.max(tl.sum(res * res, 1), 0))
    # Cover FP32 accumulation error in Q.K, in Q.mean and in norms.
    radius = radius * 1.001 + 0.001 * tl.sqrt(
        tl.sum(mean.to(tl.float32) * mean.to(tl.float32), 0)
    )
    tl.store(KM + (h * (S // BN) + t) * D + d, mean)
    tl.store(KR + h * (S // BN) + t, radius)


@triton.jit
def _qsummary(
    Q,
    QM,
    S: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
):
    h = tl.program_id(0)
    tile = tl.program_id(1)
    m = tile * M + tl.arange(0, M)
    d = tl.arange(0, D)
    q = tl.load(Q + (m[:, None] * H + h * (H // HK)) * D + d[None, :])
    qm = (tl.sum(q.to(tl.float32), 0) / M).to(tl.bfloat16)
    tl.store(QM + (h * (S // M) + tile) * D + d, qm)


@triton.jit
def _centers(
    K,
    KM,
    QM,
    Delta,
    S: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    h = tl.program_id(0)
    kt = tl.program_id(1)
    qt = tl.arange(0, S // M)
    n = kt * N + tl.arange(0, N)
    d = tl.arange(0, D)
    qm = tl.load(QM + ((h * (S // M) + qt[:, None]) * D + d[None, :]))
    k = tl.load(K + (n[:, None] * HK + h) * D + d[None, :])
    km = tl.load(KM + (h * (S // N) + kt) * D + d)
    upper = tl.max(tl.dot(qm, tl.trans(k)), 1) - tl.sum(
        qm.to(tl.float32) * km[None, :].to(tl.float32), 1
    )
    tl.store(Delta + (h * (S // M) + qt) * (S // N) + kt, upper)


@triton.jit
def _tile(
    q,
    k,
    v,
    kh,
    m,
    d,
    th,
    num,
    mx,
    den,
    acc,
    SCALE: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    MASK: tl.constexpr,
):
    n = num * N + tl.arange(0, N)
    idx = (n[:, None] * HK + kh) * D + d[None, :]
    s = tl.dot(q, tl.trans(tl.load(k + idx)))
    if MASK:
        s = tl.where(n[None, :] <= m[:, None], s, -float("inf"))
    cur = tl.max(s, 1)
    skip = tl.max((cur - mx) * SCALE - tl.log2(den) - th, 0) < 0.0
    if not skip:
        nm = tl.maximum(mx, cur)
        if MASK:
            nm = tl.maximum(nm, -1e6)
        p = tl.exp2(s * SCALE - nm[:, None] * SCALE)
        f = tl.exp2((mx - nm) * SCALE)
        value = tl.load(v + _packed_value_offset(n, d, kh))
        acc = tl.dot(p.to(value.dtype), value, acc * f[:, None])
        den = den * f + tl.sum(p, 1)
        mx = nm
    return mx, den, acc


@triton.jit
def _kernel(
    Q,
    K,
    V,
    KM,
    KR,
    QM,
    Delta,
    O,
    L,
    S: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    T: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    WARM: tl.constexpr,
):
    pid = tl.program_id(0)
    b = S // M - 1 - pid // H
    h = pid % H
    kh = h // (H // HK)
    d = tl.arange(0, D)
    m = b * M + tl.arange(0, M)
    qi = (m[:, None] * H + h) * D + d[None, :]
    q = tl.load(Q + qi)
    th = tl.log2(tl.minimum(T / (m + 1.0), 1.0))
    mx = tl.full((M,), -float("inf"), tl.float32)
    den = tl.full((M,), 0, tl.float32)
    acc = tl.full((M, D), 0, tl.float32)
    diag = b * (M // N)
    for n in tl.static_range(M // N - 1, -1, -1):
        mx, den, acc = _tile(
            q, K, V, kh, m, d, th, diag + n, mx, den, acc, SCALE, HK, D, N, True
        )
    stop = tl.maximum(0, diag - WARM)
    for i in range(diag - 1, stop - 1, -1):
        mx, den, acc = _tile(
            q, K, V, kh, m, d, th, i, mx, den, acc, SCALE, HK, D, N, False
        )
    # The running log-partition function can only grow after processing the
    # diagonal and nearby tiles, even when the exact predicate skips a tile.
    # Reject a distant block only when every row is provably below this
    # earlier cutoff. Remaining blocks run the original test in original order.
    if stop > 0:
        t = tl.arange(0, S // N)
        means = tl.load(KM + ((kh * (S // N) + t[:, None]) * D + d[None, :]))
        rad = tl.load(KR + kh * (S // N) + t)
        norm = tl.sqrt(tl.sum(q.to(tl.float32) * q.to(tl.float32), 1))
        qm = tl.load(QM + (kh * (S // M) + b) * D + d).to(tl.float32)
        diff = q.to(tl.float32) - qm[None, :]
        rd = tl.sqrt(tl.sum(diff * diff, 1))
        adjust = tl.load(Delta + (kh * (S // M) + b) * (S // N) + t)
        mn = tl.sqrt(tl.sum(means.to(tl.float32) * means.to(tl.float32), 1))
        guard = (norm[:, None] + tl.sqrt(tl.sum(qm * qm, 0))) * (
            mn[None, :] + rad[None, :]
        ) * 0.001 + 0.01
        # For fixed query q, anchor a, K centroid c and radius r, every k satisfies
        # q.k <= q.c + max_j(a.k_j - a.c) + ||q-a|| * r.
        # The guard covers FP32 arithmetic of the 128-term dot and norms.
        bound = (
            tl.dot(q, tl.trans(means))
            + adjust[None, :]
            + rd[:, None] * rad[None, :]
            + guard
        )
        cutoff = mx + (th + tl.log2(den)) * (1.0 / SCALE)
        # Use a negated comparison so that a NaN bound keeps the original tile.
        may_keep = tl.max((~(bound < cutoff[:, None])).to(tl.int32), 0) != 0
        shift = (63 - t).to(tl.uint64)
        one = tl.full((S // N,), 1, tl.uint64)
        bits = tl.sum(tl.where(may_keep & (t < stop), one << shift, 0), 0)
        for idx in range(stop - 1, -1, -1):
            if ((bits >> (63 - idx).to(tl.uint64)) & 1) != 0:
                mx, den, acc = _tile(
                    q, K, V, kh, m, d, th, idx, mx, den, acc, SCALE, HK, D, N, False
                )
    tl.store(O + qi, acc / den[:, None])
    tl.store(L + h * S + m, (mx * SCALE + tl.log2(den)) * 0.6931471805599453)


def sparse_causal_prefill_4k(q, k, v, threshold=1.0):
    b, s, h, d = q.shape
    hk = k.shape[2]
    if (
        q.shape != (1, 4096, 32, 128)
        or k.shape != (1, 4096, 8, 128)
        or v.shape != k.shape
        or not all(
            a.is_cuda
            and a.device == q.device
            and a.is_contiguous()
            and a.dtype == torch.bfloat16
            for a in (q, k, v)
        )
        or threshold <= 0
    ):
        raise ValueError(
            "Expected 4K contiguous BF16 GQA 32/8 on the same device, with positive threshold"
        )
    km = torch.empty((hk, 64, d), device=k.device, dtype=k.dtype)
    kr = torch.empty((hk, 64), device=k.device, dtype=torch.float32)
    out = torch.empty_like(q)
    lse = torch.empty((b, h, s), device=q.device, dtype=torch.float32)
    packed_v = pack_values_4k(v)
    _summaries[(64, hk)](k, km, kr, s, hk, d, 64, num_warps=4)
    qm = torch.empty((hk, 32, d), device=q.device, dtype=q.dtype)
    delta = torch.empty((hk, 32, 64), device=q.device, dtype=torch.float32)
    _qsummary[(hk, 32)](q, qm, s, h, hk, d, 128, num_warps=4)
    _centers[(hk, 64)](
        k, km, qm, delta, s, h, hk, d, 128, 64, num_warps=4, num_stages=1
    )
    _kernel[(32 * h,)](
        q,
        k,
        packed_v,
        km,
        kr,
        qm,
        delta,
        out,
        lse,
        s,
        h,
        hk,
        d,
        d**-0.5 * math.log2(math.e),
        threshold,
        128,
        64,
        8,
        num_warps=4,
        num_stages=1,
    )
    return out, lse
