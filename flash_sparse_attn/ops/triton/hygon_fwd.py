"""Dense BF16 GQA prefill and single-token decode on Hygon gfx936."""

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


def dense_causal_prefill(q, k, v):
    b, s, h, d = q.shape
    hk = k.shape[2]
    m, n, warps = 32, 32, 1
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
        waves_per_eu=2,
    )
    return out, lse


_LOG2_SCALE = tl.constexpr(128**-0.5 * math.log2(math.e))


@triton.jit
def _packed_value_offset(tokens, dims, head, S: tl.constexpr = 4096):
    token = tokens[:, None]
    return ((head * (S // 32) + token // 32) * 128 + dims[None, :]) * 32 + token % 32


@triton.jit
def _pack_value(v, packed, S: tl.constexpr):
    token = tl.program_id(0) * 32 + tl.arange(0, 32)
    dims = tl.arange(0, 128)
    head = tl.program_id(1)
    row = (token[:, None] * 8 + head) * 128 + dims[None, :]
    tl.store(packed + _packed_value_offset(token, dims, head, S), tl.load(v + row))


def _pack_values(v):
    packed = torch.empty_like(v)
    _pack_value[(v.shape[1] // 32, 8)](v, packed, v.shape[1], num_warps=4)
    return packed


@triton.jit
def _weight_operand(prob, M: tl.constexpr, N: tl.constexpr):
    # MMAC output columns are interleaved across lanes. Swap the two 4-wide
    # dimensions inside each 16-token group to feed the next MMAC directly.
    bits = prob.to(tl.uint32, bitcast=True)
    # Round the non-negative FP32 weights to nearest BF16, ties to even.
    bits += 0x7FFF + ((bits >> 16) & 1)
    weights = (bits >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    return weights.reshape(M, N // 16, 4, 4).permute(0, 1, 3, 2).reshape(M, N)


@triton.jit
def _visit(
    q,
    k,
    v,
    rows,
    dims,
    kh,
    begin,
    end,
    M: tl.constexpr,
    N: tl.constexpr,
    MASK: tl.constexpr,
    UNROLL: tl.constexpr,
    S: tl.constexpr,
    den,
    acc,
):
    for start in tl.range(begin, end, N, loop_unroll_factor=UNROLL, num_stages=1):
        pos = start + tl.arange(0, N)
        key_pos = pos // 16 * 16 + (pos % 4) * 4 + (pos % 16) // 4
        keys = tl.load(k + (key_pos[:, None] * 8 + kh) * 128 + dims[None, :])
        scores = tl.dot(q, keys.T) * _LOG2_SCALE
        if MASK:
            scores = tl.where(rows[:, None] >= key_pos[None, :], scores, -float("inf"))
        p = tl.exp2(scores)
        values = tl.load(v + _packed_value_offset(pos, dims, kh, S))
        den += p
        acc = tl.dot(_weight_operand(p, M, N), values, acc)
    return den, acc


@triton.jit
def _fwd(
    Q,
    K,
    PackedV,
    O,
    L,
    Repair,
    M: tl.constexpr,
    N: tl.constexpr,
    GP: tl.constexpr,
    UNROLL: tl.constexpr,
    S: tl.constexpr,
):
    task = tl.program_id(0)
    group = task % (32 // GP)
    tile = S // (M // GP) - 1 - task // (32 // GP)
    lanes = tl.arange(0, M)
    kh = group // (4 // GP)
    head = group * GP + lanes % GP
    rows = tile * (M // GP) + lanes // GP
    dims = tl.arange(0, 128)
    out_off = (rows[:, None] * 32 + head[:, None]) * 128 + dims[None, :]
    q = tl.load(Q + out_off)
    den = tl.full((M, N), 0, tl.float32)
    acc = tl.full((M, 128), 0, tl.float32)
    diagonal = tile * (M // GP) // N * N
    end = tl.cdiv((tile + 1) * (M // GP), N) * N
    den, acc = _visit(
        q, K, PackedV, rows, dims, kh, 0, diagonal, M, N, False, UNROLL, S, den, acc
    )
    den, acc = _visit(
        q, K, PackedV, rows, dims, kh, diagonal, end, M, N, True, UNROLL, S, den, acc
    )
    total = tl.sum(den, 1)
    # When the positive partition sum or accumulator leaves its safe range,
    # recompute this tile with online maximum subtraction on the same stream.
    safe = (total > 2.0**-40) & (total < 2.0**40)
    safe &= tl.min((tl.abs(acc) < 3.0e38).to(tl.int32), 1) != 0
    tl.store(Repair + task, tl.min(safe.to(tl.int32), 0) == 0)
    result = acc / total[:, None]
    if tile == 0:
        first = tl.load(PackedV + kh * S * 128 + dims * 32)
        result = tl.where(rows[:, None] == 0, first[None, :], result)
    tl.store(O + out_off, result)
    tl.store(L + head * S + rows, tl.log2(total) * 0.6931471805599453)


@triton.jit
def _repair(
    Q, K, PackedV, O, L, Flags, M: tl.constexpr, N: tl.constexpr, GP: tl.constexpr, S: tl.constexpr
):
    task = tl.program_id(0)
    if tl.load(Flags + task):
        group = task % (32 // GP)
        tile = S // (M // GP) - 1 - task // (32 // GP)
        lanes = tl.arange(0, M)
        kh = group // (4 // GP)
        head = group * GP + lanes % GP
        rows = tile * (M // GP) + lanes // GP
        dims = tl.arange(0, 128)
        off = (rows[:, None] * 32 + head[:, None]) * 128 + dims[None, :]
        q = tl.load(Q + off)
        maximum = tl.full((M,), -float("inf"), tl.float32)
        den = tl.full((M,), 0, tl.float32)
        acc = tl.full((M, 128), 0, tl.float32)
        for start in range(0, tl.cdiv((tile + 1) * (M // GP), N) * N, N):
            pos = start + tl.arange(0, N)
            key_pos = pos // 16 * 16 + (pos % 4) * 4 + (pos % 16) // 4
            ka = (key_pos[:, None] * 8 + kh) * 128 + dims[None, :]
            scores = tl.dot(q, tl.trans(tl.load(K + ka))) * _LOG2_SCALE
            scores = tl.where(rows[:, None] >= key_pos[None, :], scores, -float("inf"))
            next_m = tl.maximum(maximum, tl.max(scores, 1))
            alpha = tl.exp2(maximum - next_m)
            p = tl.exp2(scores - next_m[:, None])
            den = den * alpha + tl.sum(p, 1)
            values = tl.load(PackedV + _packed_value_offset(pos, dims, kh, S))
            acc = tl.dot(_weight_operand(p, M, N), values, acc * alpha[:, None])
            maximum = next_m
        result = acc / den[:, None]
        if tile == 0:
            val0 = tl.load(PackedV + kh * S * 128 + dims * 32)
            result = tl.where(rows[:, None] == 0, val0[None, :], result)
        tl.store(O + off, result)
        tl.store(L + head * S + rows, (maximum + tl.log2(den)) * 0.6931471805599453)


def packed_causal_prefill(q, k, v, *, block_n=64):
    """Called by the fixed-shape gfx936 inference dispatch."""
    m, n, w, gp, pk, unroll = 128, block_n, 4, 2, 1, 1
    length = q.shape[1]
    packed = _pack_values(v)
    out = torch.empty_like(q)
    lse = torch.empty((1, 32, length), device=q.device, dtype=torch.float32)
    tasks = length * 32 // m
    flags = torch.empty(tasks, device=q.device, dtype=torch.int32)
    _fwd[(tasks,)](
        q,
        k,
        packed,
        out,
        lse,
        flags,
        m,
        n,
        gp,
        unroll,
        length,
        num_warps=w,
        num_stages=1,
        matrix_instr_nonkdim=16,
        kpack=pk,
    )
    _repair[(tasks,)](
        q,
        k,
        packed,
        out,
        lse,
        flags,
        m,
        n,
        gp,
        length,
        num_warps=w,
        num_stages=1,
        matrix_instr_nonkdim=16,
        kpack=2,
    )
    return out, lse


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
