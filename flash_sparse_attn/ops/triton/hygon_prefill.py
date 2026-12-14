"""BF16 causal prefill for gfx936, with fixed-size Q/KV tiles and contiguous BSHD inputs."""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _online_tiles(
    q,
    k,
    v,
    kv_head,
    start,
    end,
    rows,
    dims,
    SCALE: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    DIAGONAL: tl.constexpr,
    maximum,
    denominator,
    output,
):
    for offset in range(start, end, N):
        tokens = offset + tl.arange(0, N)
        addresses = (tokens[:, None] * HK + kv_head) * D + dims[None, :]
        logits = tl.dot(q, tl.trans(tl.load(k + addresses))) * SCALE
        if DIAGONAL:
            logits = tl.where(tokens[None, :] <= rows[:, None], logits, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(logits, 1))
        weight = tl.exp2(logits - new_max[:, None])
        correction = tl.exp2(maximum - new_max)
        values = tl.load(v + addresses)
        output = tl.dot(weight.to(values.dtype), values, output * correction[:, None])
        denominator = denominator * correction + tl.sum(weight, 1)
        maximum = new_max
    return maximum, denominator, output


@triton.jit
def _deferred_tiles(
    q,
    k,
    v,
    kv_head,
    start,
    end,
    rows,
    dims,
    SCALE: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    DIAGONAL: tl.constexpr,
    denominator,
    output,
):
    for offset in range(start, end, N):
        tokens = offset + tl.arange(0, N)
        addresses = (tokens[:, None] * HK + kv_head) * D + dims[None, :]
        logits = tl.dot(q, tl.trans(tl.load(k + addresses))) * SCALE
        if DIAGONAL:
            logits = tl.where(tokens[None, :] <= rows[:, None], logits, -float("inf"))
        weight = tl.exp2(logits)
        values = tl.load(v + addresses)
        denominator += weight
        output = tl.dot(weight.to(values.dtype), values, output)
    return denominator, output


@triton.jit
def _dense_kernel(
    q,
    k,
    v,
    out,
    lse,
    S: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    SCALE: tl.constexpr,
):
    batch = tl.program_id(1)
    head = tl.program_id(0) % H
    query_block = S // M - 1 - tl.program_id(0) // H
    kv_head = head // (H // HK)
    rows = query_block * M + tl.arange(0, M)
    dims = tl.arange(0, D)
    addresses = ((batch * S + rows[:, None]) * H + head) * D + dims[None, :]
    queries = tl.load(q + addresses)
    k += batch * S * HK * D
    v += batch * S * HK * D
    diagonal = query_block * M
    end = diagonal + M
    partial_den = tl.full((M, N), 0, tl.float32)
    acc = tl.full((M, D), 0, tl.float32)
    partial_den, acc = _deferred_tiles(
        queries,
        k,
        v,
        kv_head,
        0,
        diagonal,
        rows,
        dims,
        SCALE,
        HK,
        D,
        N,
        False,
        partial_den,
        acc,
    )
    partial_den, acc = _deferred_tiles(
        queries,
        k,
        v,
        kv_head,
        diagonal,
        end,
        rows,
        dims,
        SCALE,
        HK,
        D,
        N,
        True,
        partial_den,
        acc,
    )
    denominator = tl.sum(partial_den, 1)
    # Sum of positive weights bounds every weight. Outside this range repeat
    # the complete tile using max subtraction to avoid overflow or underflow.
    safe = (denominator > 2.0**-40) & (denominator < 2.0**40)
    safe &= tl.min((tl.abs(acc) < 3.0e38).to(tl.int32), 1) != 0
    if tl.min(safe.to(tl.int32), 0) == 0:
        maximum = tl.full((M,), -float("inf"), tl.float32)
        denominator = tl.full((M,), 0, tl.float32)
        acc = tl.full((M, D), 0, tl.float32)
        maximum, denominator, acc = _online_tiles(
            queries,
            k,
            v,
            kv_head,
            0,
            diagonal,
            rows,
            dims,
            SCALE,
            HK,
            D,
            N,
            False,
            maximum,
            denominator,
            acc,
        )
        maximum, denominator, acc = _online_tiles(
            queries,
            k,
            v,
            kv_head,
            diagonal,
            end,
            rows,
            dims,
            SCALE,
            HK,
            D,
            N,
            True,
            maximum,
            denominator,
            acc,
        )
        logsum = (maximum + tl.log2(denominator)) * 0.6931471805599453
    else:
        logsum = tl.log2(denominator) * 0.6931471805599453
    result = acc / denominator[:, None]
    if query_block == 0:
        # Only the first value is visible to the first causal query.
        first_value = tl.load(v + kv_head * D + dims)
        result = tl.where(rows[:, None] == 0, first_value[None, :], result)
    tl.store(out + addresses, result)
    tl.store(lse + (batch * H + head) * S + rows, logsum)


def dense_causal_prefill(q, k, v, *, single_wave=None):
    b, s, h, d = q.shape
    hk = k.shape[2]
    if single_wave is None:
        single_wave = s == 1024
    m, n, warps = (32, 32, 1) if single_wave else (64, 32, 2)
    if (
        not all(
            t.is_cuda
            and t.device == q.device
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            for t in (q, k, v)
        )
        or k.shape != (b, s, hk, d)
        or v.shape != k.shape
        or h != 32
        or hk != 8
        or d != 128
        or not s
        or s % m
        or b * s * h * d >= 2**31
    ):
        raise ValueError(
            "Expected contiguous BF16 BSHD, 32/8 heads, D=128 and full tiles"
        )
    out = torch.empty_like(q)
    lse = torch.empty((b, h, s), device=q.device, dtype=torch.float32)
    _dense_kernel[(s // m * h, b)](
        q,
        k,
        v,
        out,
        lse,
        s,
        h,
        hk,
        d,
        m,
        n,
        d**-0.5 * math.log2(math.e),
        num_warps=warps,
        num_stages=1,
        matrix_instr_nonkdim=16,
        kpack=2,
        waves_per_eu=2 if single_wave else 0,
    )
    return out, lse
