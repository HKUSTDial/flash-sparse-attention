"""Packed-value causal BF16 GQA for aligned lengths on gfx936."""

import math
import torch
import triton
import triton.language as tl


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


def pack_values_4k(v):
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
    packed = pack_values_4k(v)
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


def dense_prefill_4k(q, k, v):
    return packed_causal_prefill(q, k, v)
