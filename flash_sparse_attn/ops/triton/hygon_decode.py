"""Fixed-length dense GQA decode on gfx936 (BF16, contiguous BSHD, S_q=1, D=128)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partial(
    Q,
    K,
    V,
    Temp,
    Stats,
    S: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    PARTS: tl.constexpr,
):
    part = tl.program_id(0)
    kvh = tl.program_id(1)
    batch = tl.program_id(2)
    pos = part * N + tl.arange(0, N)
    lane = tl.arange(0, 16)
    feat = tl.arange(0, D)
    qoff = (batch * H + kvh * GROUP + lane[:, None]) * D + feat[None, :]
    q = tl.load(Q + qoff, lane[:, None] < GROUP, 0)
    kv_off = ((batch * S + pos[:, None]) * HK + kvh) * D + feat[None, :]
    k = tl.load(K + kv_off, pos[:, None] < S, 0)
    scores = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / D**0.5)
    scores = tl.where(pos[None, :] < S, scores, -float("inf"))
    row_max = tl.max(scores, axis=1)
    prob = tl.exp2(scores - row_max[:, None])
    summ = tl.sum(prob, axis=1)
    v = tl.load(V + kv_off, pos[:, None] < S, 0)
    out = tl.dot(prob.to(tl.bfloat16), v)
    row = (batch * H + kvh * GROUP + lane) * PARTS + part
    tl.store(Temp + row[:, None] * D + feat[None, :], out, lane[:, None] < GROUP)
    tl.store(Stats + row * 2, row_max, lane < GROUP)
    tl.store(Stats + row * 2 + 1, summ, lane < GROUP)


@triton.jit
def _merge(
    Temp,
    Stats,
    Out,
    Lse,
    PARTS: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    TILE_D: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    h = tl.program_id(0)
    parts = tl.arange(0, R)
    dim = tl.program_id(1) * TILE_D + tl.arange(0, TILE_D)
    row = h * PARTS + parts
    m = tl.load(Stats + row * 2, parts < PARTS, -float("inf"))
    s = tl.load(Stats + row * 2 + 1, parts < PARTS, 0)
    max_m = tl.max(m, axis=0)
    alpha = tl.exp2(m - max_m)
    vals = tl.load(Temp + row[:, None] * D + dim[None, :], parts[:, None] < PARTS, 0)
    normalizer = tl.sum(alpha * s, axis=0)
    o = tl.sum(vals * alpha[:, None], axis=0) / normalizer
    if WRITE_LSE:
        if tl.program_id(1) == 0:
            tl.store(Lse + h, (max_m + tl.log2(normalizer)) * 0.6931471805599453)
    tl.store(Out + h * D + dim, o)


def decode(q, k, v, block=None, warps=2, return_lse=False):
    b, sq, h, d = q.shape
    _, s, hk, _ = k.shape
    assert sq == 1 and d == 128 and h % hk == 0 and 0 < h // hk <= 16 and s > 0
    assert v.shape == k.shape and k.shape[0] == b and k.shape[-1] == d
    assert all(
        x.is_contiguous() and x.dtype == torch.bfloat16 and x.device == q.device
        for x in (q, k, v)
    )
    if block is None:
        block = 32 if s <= 1024 else 64
    parts = triton.cdiv(s, block)
    partial = torch.empty((b, h, parts, d), device=q.device, dtype=torch.float32)
    stats = torch.empty((b, h, parts, 2), device=q.device, dtype=torch.float32)
    out = torch.empty_like(q)
    _partial[(parts, hk, b)](
        q,
        k,
        v,
        partial,
        stats,
        s,
        h,
        hk,
        h // hk,
        d,
        block,
        parts,
        num_warps=warps,
        num_stages=1,
    )
    lse = (
        torch.empty((b, h, 1), device=q.device, dtype=torch.float32)
        if return_lse
        else None
    )
    tile_d = 16 if parts > 256 else d
    _merge[(b * h, d // tile_d)](
        partial,
        stats,
        out,
        lse,
        parts,
        triton.next_power_of_2(parts),
        d,
        tile_d,
        return_lse,
        num_warps=4,
        num_stages=1,
    )
    return (out, lse) if return_lse else out
