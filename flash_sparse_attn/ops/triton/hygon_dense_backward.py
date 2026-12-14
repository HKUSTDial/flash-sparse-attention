"""Dense causal backward tiles for the aligned BF16 GQA path on gfx936."""

import torch
import triton
import triton.language as tl

from .hygon_prefill import _LOG2_SCALE, _pack_value, _packed_value_offset, _weight_operand


@triton.jit
def _prepare(O, G, Delta, K, PackedK, S: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    head = tl.program_id(1)
    dims = tl.arange(0, 128)
    if head < 32:
        offset = (rows[:, None] * 32 + head) * 128 + dims[None, :]
        out = tl.load(O + offset).to(tl.float32)
        dout = tl.load(G + offset).to(tl.float32)
        tl.store(Delta + head * S + rows, tl.sum(out * dout, 1))
    else:
        kv_head = head - 32
        offset = (rows[:, None] * 8 + kv_head) * 128 + dims[None, :]
        tl.store(PackedK + _packed_value_offset(rows, dims, kv_head, S), tl.load(K + offset))


@triton.jit
def _cache_offset(rows, head, block, S: tl.constexpr, N: tl.constexpr):
    # Key strip b stores rows [b*N, S). Prefix sums compact the triangle.
    rows_per_head = (S // N) * (S + N) // 2
    start = head * rows_per_head + block * S - block * (block - 1) * N // 2
    return (start + rows[:, None] - block * N) * N + tl.arange(0, N)[None, :]


@triton.jit
def _dq_step(q, grad, K, V, PackedK, Cache, rows, dims, head, lse, delta, acc, block,
             S: tl.constexpr, M: tl.constexpr, N: tl.constexpr, DIAGONAL: tl.constexpr, CACHE: tl.constexpr):
    tokens = block * N + tl.arange(0, N)
    # Match the MMAC accumulator lane order before contracting with packed K.
    perm = tokens // 16 * 16 + tokens % 4 * 4 + tokens % 16 // 4
    offset = (perm[:, None] * 8 + head) * 128 + dims[None, :]
    k = tl.load(K + offset)
    v = tl.load(V + offset)
    scores = tl.dot(q, k.T) * _LOG2_SCALE - lse[:, None]
    if DIAGONAL:
        scores = tl.where(rows[:, None] >= perm[None, :], scores, -float("inf"))
    prob = tl.exp2(scores)
    ds = prob * (tl.dot(grad, v.T) - delta[:, None])
    packed = tl.load(PackedK + _packed_value_offset(tokens, dims, head, S))
    weights = _weight_operand(ds, M, N)
    if CACHE:
        # Keep both BF16 dot operands in one word per causal matrix entry.
        p_bits = _weight_operand(prob, M, N).to(tl.uint16, bitcast=True).to(tl.uint32)
        ds_bits = weights.to(tl.uint16, bitcast=True).to(tl.uint32)
        word = p_bits | (ds_bits << 16)
        offset = _cache_offset(rows, tl.program_id(1), block, S, N)
        if DIAGONAL:
            tl.store(Cache + offset, word, mask=rows[:, None] >= block * N)
        else:
            tl.store(Cache + offset, word)
    return tl.dot(weights, packed, acc)


@triton.jit
def _dense_dq(Q, K, V, G, PackedK, Cache, L, OutOrDelta, DQ, S: tl.constexpr, M: tl.constexpr, N: tl.constexpr, CACHE: tl.constexpr, first_head):
    head = tl.program_id(1) + first_head
    block = S // M - 1 - tl.program_id(0)
    rows = block * M + tl.arange(0, M)
    dims = tl.arange(0, 128)
    offset = (rows[:, None] * 32 + head) * 128 + dims[None, :]
    q = tl.load(Q + offset)
    grad = tl.load(G + offset)
    lse = tl.load(L + head * S + rows) * 1.4426950408889634
    if CACHE:
        # Only dQ needs delta when dK/dV consume the cached score gradients.
        delta = tl.sum(tl.load(OutOrDelta + offset).to(tl.float32) * grad.to(tl.float32), 1)
    else:
        delta = tl.load(OutOrDelta + head * S + rows)
    acc = tl.full((M, 128), 0, tl.float32)
    for j in range(block * M // N):
        acc = _dq_step(q, grad, K, V, PackedK, Cache, rows, dims, head // 4, lse, delta, acc, j, S, M, N, False, CACHE)
    for j in range(block * M // N, (block + 1) * M // N):
        acc = _dq_step(q, grad, K, V, PackedK, Cache, rows, dims, head // 4, lse, delta, acc, j, S, M, N, True, CACHE)
    tl.store(DQ + offset, acc * 0.08838834764831845)


@triton.jit
def _cached_step(Q, G, Cache, head, block, j, dk, dv, S: tl.constexpr,
                 M: tl.constexpr, N: tl.constexpr, DIAGONAL: tl.constexpr):
    rows = j * M + tl.arange(0, M)
    keys = block * N + tl.arange(0, N)
    if N == 32:
        offset = _cache_offset(rows, tl.program_id(1), block, S, N)
    else:
        # Each 64-key compute tile reads two independently packed 32-key strips.
        strip = keys // 32
        head_start = tl.program_id(1) * (S // 32 * (S + 32) // 2)
        start = head_start + strip * S - strip * (strip - 1) * 16
        offset = (start[None, :] + rows[:, None] - strip[None, :] * 32) * 32 + keys[None, :] % 32
    if DIAGONAL:
        if N == 32:
            mask = rows[:, None] >= block * N
        else:
            mask = rows[:, None] >= (keys[None, :] // 32) * 32
        word = tl.load(Cache + offset, mask=mask, other=0)
    else:
        word = tl.load(Cache + offset)
    prob = word.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    ds = (word >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    dims = tl.arange(0, 128)
    idx = (rows[:, None] * 32 + head) * 128 + dims[None, :]
    return tl.dot(ds.T, tl.load(Q + idx), dk), tl.dot(prob.T, tl.load(G + idx), dv)


@triton.jit
def _cached_dkv(Q, G, Cache, DK, DV, S: tl.constexpr, M: tl.constexpr, N: tl.constexpr, first_head, partial_heads: tl.constexpr):
    head = tl.program_id(1) + first_head
    block = tl.program_id(0)
    first = block * N // M
    dk = tl.full((N, 128), 0, tl.float32)
    dv = tl.full((N, 128), 0, tl.float32)
    if N == 32:
        dk, dv = _cached_step(Q, G, Cache, head, block, first, dk, dv, S, M, N, True)
        start = first + 1
    else:
        start = tl.cdiv((block + 1) * N, M)
        for j in range(first, start):
            dk, dv = _cached_step(Q, G, Cache, head, block, j, dk, dv, S, M, N, True)
    for j in range(start, S // M):
        dk, dv = _cached_step(Q, G, Cache, head, block, j, dk, dv, S, M, N, False)
    keys = block * N + tl.arange(0, N)
    offset = ((head % partial_heads) * S + keys[:, None]) * 128 + tl.arange(0, 128)[None, :]
    tl.store(DK + offset, dk * 0.08838834764831845)
    tl.store(DV + offset, dv)


@triton.jit
def _dkv_step(k, v, Q, G, L, Delta, keys, dims, kv_head, pair, dk, dv, block,
              S: tl.constexpr, N: tl.constexpr, DIAGONAL: tl.constexpr):
    # Each adjacent pair of lanes addresses the same token in two query heads.
    row_head = block * N + tl.arange(0, N)
    rows = row_head // 2
    heads = kv_head * 4 + pair * 2 + row_head % 2
    offset = (rows[:, None] * 32 + heads[:, None]) * 128 + dims[None, :]
    q = tl.load(Q + offset)
    grad = tl.load(G + offset)
    lse = tl.load(L + heads * S + rows) * 1.4426950408889634
    delta = tl.load(Delta + heads * S + rows)
    scores = tl.trans(tl.dot(q, k.T)) * _LOG2_SCALE - lse[None, :]
    if DIAGONAL:
        scores = tl.where(keys[:, None] <= rows[None, :], scores, -float("inf"))
    prob = tl.exp2(scores)
    ds = prob * (tl.trans(tl.dot(grad, v.T)) - delta[None, :])
    dk = tl.trans(tl.dot(q.T, ds.to(tl.bfloat16).T, dk.T))
    dv = tl.trans(tl.dot(grad.T, prob.to(tl.bfloat16).T, dv.T))
    return dk, dv


@triton.jit
def _dense_dkv(Q, K, V, G, L, Delta, DK, DV, S: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    kv_head = tl.program_id(1)
    pair = tl.program_id(2)
    block = tl.program_id(0)
    keys = block * M + tl.arange(0, M)
    dims = tl.arange(0, 128)
    offset = (keys[:, None] * 8 + kv_head) * 128 + dims[None, :]
    k = tl.load(K + offset)
    v = tl.load(V + offset)
    dk = tl.full((M, 128), 0, tl.float32)
    dv = tl.full((M, 128), 0, tl.float32)
    for j in range((block + 1) * 2 * M // N, S * 2 // N):
        dk, dv = _dkv_step(k, v, Q, G, L, Delta, keys, dims, kv_head, pair, dk, dv, j, S, N, False)
    for j in range(block * 2 * M // N, (block + 1) * 2 * M // N):
        dk, dv = _dkv_step(k, v, Q, G, L, Delta, keys, dims, kv_head, pair, dk, dv, j, S, N, True)
    dest = pair * S * 8 * 128 + offset
    tl.store(DK + dest, dk * 0.08838834764831845)
    tl.store(DV + dest, dv)


@triton.jit
def _combine_pairs(A, B, DK, DV, COUNT: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    tl.store(DK + i, tl.load(A + i) + tl.load(A + COUNT + i))
    tl.store(DV + i, tl.load(B + i) + tl.load(B + COUNT + i))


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


def causal_backward(q, k, v, out, lse, dout):
    dq = torch.empty_like(q)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    length = q.shape[1]
    packed_k = torch.empty_like(k)
    config = dict(num_stages=1, matrix_instr_nonkdim=16, kpack=1)
    cache_heads = {1024: 32, 2048: 32, 4096: 32, 8192: 8, 16384: 2, 32768: 1}.get(length)
    if cache_heads is not None:
        # Reuse the same causal cache across head groups. On allocation
        # failure use the linear-workspace path below.
        partial_heads = max(cache_heads, 4)
        cache = dk_heads = dv_heads = None
        try:
            cache = torch.empty((cache_heads, length // 32 * (length + 32) // 2, 32),
                                device=q.device, dtype=torch.uint32)
            dk_heads = torch.empty((partial_heads, length, 128), device=q.device, dtype=torch.float32)
            dv_heads = torch.empty_like(dk_heads)
        except torch.OutOfMemoryError:
            cache = dk_heads = dv_heads = None
        if cache is not None:
            _pack_value[(length // 32, 8)](k, packed_k, length, num_warps=4)
            query_tile, key_tile, warps = (128, 64, 4) if length >= 8192 else (64, 32, 2)
            for first_head in range(0, 32, cache_heads):
                _dense_dq[(length // 64, cache_heads)](
                    q, k, v, dout, packed_k, cache, lse, out, dq, length, 64, 32, True, first_head,
                    num_warps=4, **config,
                )
                _cached_dkv[(length // key_tile, cache_heads)](
                    q, dout, cache, dk_heads, dv_heads, length, query_tile, key_tile,
                    first_head, partial_heads, num_warps=warps, **config,
                )
                past_head = first_head + cache_heads
                if past_head % partial_heads == 0:
                    _combine[(length // 8, partial_heads // 4)](
                        dk_heads, dv_heads, dk, dv, length, (past_head - partial_heads) // 4,
                    )
            return dq, dk, dv
    delta = torch.empty_like(lse)
    _prepare[(length // 32, 40)](out, dout, delta, k, packed_k, length, num_warps=4)
    _dense_dq[(length // 128, 32)](
        q, k, v, dout, packed_k, None, lse, delta, dq, length, 128, 32, False, 0,
        num_warps=4, **config,
    )
    # Two FP32 partials per KV head, each accumulated over two query heads.
    dk_pairs = torch.empty((2, *k.shape), device=k.device, dtype=torch.float32)
    dv_pairs = torch.empty_like(dk_pairs)
    _dense_dkv[(length // 32, 8, 2)](
        q, k, v, dout, lse, delta, dk_pairs, dv_pairs, length, 32, 64, num_warps=4, **config,
    )
    _combine_pairs[(k.numel() // 512,)](dk_pairs, dv_pairs, dk, dv, k.numel(), 512)
    return dq, dk, dv
