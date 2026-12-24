# Copyright (c) 2026, Jingze Shi.
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    clc,
    fence_async_shared,
    fma2,
    mbarrier,
    tcgen05_mma,
)


@gluon.jit
def warp_sync(value):
    """
    Synchronize the warp and carry an FP32 dependency across the barrier.

    :param value: FP32 operand that must be available before the barrier

    :return: unchanged operand for use after the barrier
    """
    return gl.inline_asm_elementwise(
        "bar.warp.sync 0xffffffff; mov.b32 $0, $1;",
        constraints="=f,f",
        args=[value],
        dtype=gl.float32,
        is_pure=False,
        pack=1,
    )


@gluon.aggregate
class NamedBarrier:
    """
    Synchronize a fixed set of threads across warp-specialized partitions.

    :param BAR_ID: named barrier identifier shared by all participants
    :param NUM_THREADS: total number of participating threads across partitions
    """

    BAR_ID: gl.constexpr
    NUM_THREADS: gl.constexpr

    @gluon.jit
    def reduce_and(self, predicate=True):
        """
        Synchronize participants and reduce their votes with logical AND.

        :param predicate: thread vote, or True to participate without vetoing the result

        :return: whether every participating thread voted True
        """
        return (
            gl.inline_asm(
                f"""{{
                .reg .pred vote, result;
                setp.ne.u32 vote, $1, 0;
                bar.red.and.pred result, {self.BAR_ID}, {self.NUM_THREADS}, vote;
                selp.u32 $0, 1, 0, result;
            }}""",
                constraints="=r,r",
                args=[gl.to_tensor(predicate).to(gl.int32)],
                result_types=gl.int32,
                is_pure=False,
            )
            != 0
        )


@gluon.aggregate
class ClcState:
    """
    Track the current tile and CLC epoch for one warp-specialized partition.

    :param epoch: number of CLC responses consumed by this partition
    :param is_valid_tile: whether program_ids identifies a tile to process
    :param program_ids: grid coordinates of the current tile
    """

    epoch: gl.tensor
    is_valid_tile: gl.tensor
    program_ids: gl.tuple

    @staticmethod
    @gluon.jit
    def create():
        """
        Initialize a partition before its first CLC request.

        :return: state at epoch zero with the tile assigned by the launch grid
        """
        return ClcState(
            gl.to_tensor(0),
            gl.full([], True, gl.int1),
            (gl.program_id(0), gl.program_id(1), gl.program_id(2)),
        )


@gluon.aggregate
class ClcScheduler:
    """
    Share a single CLC response slot across all partitions.

    :param mailbox: 16-byte SMEM buffer for the cancellation response
    :param full: barrier signaling that the response is ready to read
    :param empty: barrier signaling that all consumers have released the slot
    """

    mailbox: gl.shared_memory_descriptor
    full: gl.shared_memory_descriptor
    empty: gl.shared_memory_descriptor

    @staticmethod
    @gluon.jit
    def create():
        """
        Allocate the CLC mailbox and its full and empty barriers.

        :return: scheduler whose barriers must be initialized with init before use
        """
        TWO_CTAS: gl.constexpr = gl.num_ctas() == 2
        # Replicate the response and acknowledge its consumption across the CTA pair.
        layout: gl.constexpr = gl.SwizzledSharedLayout(
            1, 1, 1, [0], cga_layout=((0,),) if TWO_CTAS else ()
        )
        mailbox = gl.allocate_shared_memory(gl.int64, [2], layout)
        full = mbarrier.allocate_mbarrier()
        empty = mbarrier.allocate_mbarrier(two_ctas=TWO_CTAS)
        return ClcScheduler(mailbox, full, empty)

    @gluon.jit
    def init(self, NUM_CONSUMERS: gl.constexpr):
        """
        Initialize the mailbox for one issuer and one acknowledgement per consumer.

        :param NUM_CONSUMERS: number of partitions calling advance, including idle partitions
        """
        mbarrier.init(self.full, count=1)
        mbarrier.init(self.empty, count=NUM_CONSUMERS)

    @gluon.jit
    def try_cancel(self, state: ClcState):
        """
        Request the next tile by canceling a pending launch and arm the response barrier.

        :param state: issuer state used to wait for the previous mailbox release
        """
        # Only the issuer waits for all consumers before reusing the mailbox.
        if state.epoch > 0:
            mbarrier.wait(self.empty, phase=(state.epoch - 1) & 1, deps=[self.mailbox])
        clc.try_cancel(self.mailbox, self.full)
        mbarrier.expect(self.full, 16, from_cta=0x0)

    @gluon.jit
    def advance(self, state: ClcState):
        """
        Read and acknowledge the current CLC response, even when cancellation failed.

        :param state: partition state whose epoch selects the response barrier phase

        :return: next epoch and tile coordinates, with is_valid_tile false if no work was claimed
        """
        mbarrier.wait(self.full, phase=state.epoch & 1, deps=[self.mailbox])
        response = clc.load_result(self.mailbox)
        is_valid_tile = response.is_canceled()
        # Keep validity independent of coordinates for partitions that only need the loop predicate.
        x, y, z = gl.to_tensor(0), gl.to_tensor(0), gl.to_tensor(0)
        if is_valid_tile:
            x, y, z = response.program_id(0), response.program_id(1), response.program_id(2)
        # Finish generic-proxy reads before CLC reuses the mailbox.
        fence_async_shared()
        mbarrier.arrive(self.empty, count=1)
        return ClcState(state.epoch + 1, is_valid_tile, (x, y, z))

    @gluon.jit
    def consume(self):
        """Acknowledge each CLC response for a partition with no tile work."""
        clc_state = ClcState.create()
        while clc_state.is_valid_tile:
            clc_state = self.advance(clc_state)

    @gluon.jit
    def invalidate(self):
        """Invalidate both mailbox barriers after all partitions have finished consuming work."""
        mbarrier.invalidate(self.full)
        mbarrier.invalidate(self.empty)


@gluon.jit
def _gemm(
    A,
    sB,
    tC,
    use_acc,
    mbarriers,
    K_STEPS: gl.constexpr,
    hook_fn,
    hook_args,
    A_IN_TMEM: gl.constexpr,
):
    """
    Issue ordered UMMA steps along K and signal completion only on the final step.

    :param A: left tile of shape [M, K] in SMEM or TMEM
    :param sB: right SMEM tile of shape [K, N]
    :param tC: TMEM accumulator updated in place
    :param use_acc: include the initial contents of tC in the first K step
    :param mbarriers: completion barriers signaled by the final K step
    :param K_STEPS: ordered (offset, width) pairs along K, or None for one full-width step
    :param hook_fn: optional hook called once before issuing the final K step
    :param hook_args: positional arguments for the hook
    :param A_IN_TMEM: slice A as a TMEM descriptor rather than a SMEM descriptor
    """
    num_steps: gl.constexpr = 1 if K_STEPS is None else len(K_STEPS)
    gl.static_assert(num_steps > 0)
    for i in gl.static_range(num_steps):
        if i == num_steps - 1 and hook_fn is not None:
            hook_fn(*hook_args)

        if K_STEPS is None:
            a = A
            b = sB
        else:
            if A_IN_TMEM:
                a = A.slice(K_STEPS[i][0], K_STEPS[i][1])
            else:
                a = A.slice(K_STEPS[i][0], K_STEPS[i][1], dim=1)
            b = sB.slice(K_STEPS[i][0], K_STEPS[i][1], dim=0)

        # Only the last step signals completion of the entire GEMM.
        step_barriers = mbarriers if gl.constexpr(i == num_steps - 1) else ()
        tcgen05_mma(
            a,
            b,
            tC,
            use_acc=use_acc if i == 0 else True,
            multicast=tC.layout.two_ctas and len(step_barriers) > 0,
            mbarriers=step_barriers,
        )


@gluon.jit
def gemm(
    sA,
    sB,
    tC,
    use_acc=False,
    mbarriers=(),
    K_STEPS: gl.constexpr = None,
    hook_fn=None,
    hook_args=(),
):
    """
    Issue asynchronous SMEM x SMEM UMMA.

    :param sA: left SMEM tile of shape [M, K]
    :param sB: right SMEM tile of shape [K, N]
    :param tC: TMEM accumulator updated in place
    :param use_acc: include the initial contents of tC in the first K step
    :param mbarriers: completion barriers signaled by the final K step
    :param K_STEPS: ordered (offset, width) pairs along K, or None for one full-width step
    :param hook_fn: optional hook called once before issuing the final K step
    :param hook_args: positional arguments for the hook
    """
    _gemm(sA, sB, tC, use_acc, mbarriers, K_STEPS, hook_fn, hook_args, A_IN_TMEM=False)


@gluon.jit
def gemm_ts(
    tA,
    sB,
    tC,
    use_acc=False,
    mbarriers=(),
    K_STEPS: gl.constexpr = None,
    hook_fn=None,
    hook_args=(),
):
    """
    Issue asynchronous TMEM x SMEM UMMA.

    :param tA: left TMEM tile of shape [M, K]
    :param sB: right SMEM tile of shape [K, N]
    :param tC: TMEM accumulator updated in place
    :param use_acc: include the initial contents of tC in the first K step
    :param mbarriers: completion barriers signaled by the final K step
    :param K_STEPS: ordered (offset, width) pairs along K, or None for one full-width step
    :param hook_fn: optional hook called once before issuing the final K step
    :param hook_args: positional arguments for the hook
    """
    _gemm(tA, sB, tC, use_acc, mbarriers, K_STEPS, hook_fn, hook_args, A_IN_TMEM=True)


@gluon.jit
def load_tmem(tTile, FRAGMENT_IDX: gl.constexpr, FRAGMENT_K: gl.constexpr):
    """
    Load one TMEM fragment along the last dimension into registers.

    :param tTile: source TMEM tile
    :param FRAGMENT_IDX: zero-based fragment index along the last dimension
    :param FRAGMENT_K: number of columns per fragment

    :return: register tile starting at column FRAGMENT_IDX * FRAGMENT_K
    """
    return tTile.slice(FRAGMENT_IDX * FRAGMENT_K, FRAGMENT_K).load()


@gluon.jit
def store_tmem(tTile, rTile, FRAGMENT_IDX: gl.constexpr = 0):
    """
    Cast a register fragment to the destination dtype and store it in TMEM.

    :param tTile: destination TMEM tile
    :param rTile: register fragment whose width determines the store width
    :param FRAGMENT_IDX: index in units of rTile.shape[1] columns, ignored for full tiles

    :return: register fragment after conversion to tTile.dtype
    """
    FRAGMENT_K: gl.constexpr = rTile.shape[1]
    rTile = rTile.to(tTile.dtype)
    if gl.constexpr(FRAGMENT_K == tTile.shape[1]):
        tTile.store(rTile)
    else:
        tTile.slice(FRAGMENT_IDX * FRAGMENT_K, FRAGMENT_K).store(rTile)
    return rTile


@gluon.jit
def store_smem(sTile, rTile, FRAGMENT_IDX: gl.constexpr = 0):
    """
    Cast a register fragment to the destination dtype and store it in SMEM.

    :param sTile: destination SMEM tile
    :param rTile: register fragment whose width determines the store width
    :param FRAGMENT_IDX: index in units of rTile.shape[1] columns, ignored for full tiles
    """
    FRAGMENT_K: gl.constexpr = rTile.shape[1]
    if gl.constexpr(FRAGMENT_K == sTile.shape[1]):
        sTile.store(rTile.to(sTile.dtype))
    else:
        sTile.slice(FRAGMENT_IDX * FRAGMENT_K, FRAGMENT_K, dim=1).store(rTile.to(sTile.dtype))


@gluon.jit
def _exp2_poly(x):
    """
    Approximate exp2 using a cubic polynomial on the fractional part.

    :param x: FP32 softmax logits processed in pairs

    :return: approximate powers of two, with masked negative infinities mapped to zero
    """
    # Round down with a packed FP32 bias, then reconstruct 2**floor(x) via
    # the exponent bits. Clamping -inf to -127 gives exactly zero for masks.
    x = gl.maximum(x, -127.0)
    rounded = gl.inline_asm_elementwise(
        "{ .reg .b64 pair, bias; mov.b64 pair, {$2, $3}; "
        "mov.b64 bias, 0x4b4000004b400000; add.rm.ftz.f32x2 pair, pair, bias; "
        "mov.b64 {$0, $1}, pair; }",
        constraints="=f,=f,f,f",
        args=[x],
        dtype=gl.float32,
        is_pure=True,
        pack=2,
    )
    frac = x - (rounded - 12582912.0)
    poly = fma2(frac, 0.07711908966302872, 0.22756439447402954)
    poly = fma2(frac, poly, 0.6951461434364319)
    poly = fma2(frac, poly, 1.0)
    exponent = rounded.to(gl.uint32, bitcast=True) << 23
    return (poly.to(gl.uint32, bitcast=True) + exponent).to(gl.float32, bitcast=True)


@gluon.jit
def exp2_mixed(x, GROUP_SIZE: gl.constexpr):
    """
    Evaluate exp2 using the SFU for the first three quarters of each group and a
    polynomial approximation for the last quarter.

    :param x: two-dimensional FP32 tile of softmax logits
    :param GROUP_SIZE: number of consecutive columns per group, divisible by four

    :return: exponentials in the original shape and register layout
    """
    groups = gl.reshape(x, (x.shape[0], x.shape[1] // GROUP_SIZE, 2, 2, GROUP_SIZE // 4))
    groups = gl.permute(groups, (0, 1, 4, 3, 2))
    lo, hi = gl.split(groups)
    a, b = gl.split(lo)
    c, d = gl.split(hi)
    left = gl.join(gl.exp2(a), gl.exp2(b))
    right = gl.join(gl.exp2(c), _exp2_poly(d))
    p = gl.permute(gl.join(left, right), (0, 1, 4, 3, 2))
    return gl.convert_layout(gl.reshape(p, x.shape), x.type.layout)


@gluon.constexpr_function
def _get_packed_shape(rows, width):
    """
    Factor the column dimension into binary axes for repeated gl.split calls.

    :param rows: number of rows to preserve
    :param width: power-of-two column count of at least two

    :return: shape with the original row count followed by log2(width) axes of size two
    """
    assert width >= 2 and (width & (width - 1)) == 0
    return (rows,) + (2,) * (width.bit_length() - 1)


@gluon.jit
def _packed_pair(x, INDEX: gl.constexpr):
    """
    Select one pair of adjacent 16-bit values from each row.

    :param x: register tile with a power-of-two column count
    :param INDEX: zero-based pair index, starting at column 2 * INDEX

    :return: two-column register tile in the original element order
    """
    # Keep neighboring 16-bit values packed so ptxas can store them directly to TMEM.
    gl.static_assert(x.dtype.primitive_bitwidth == 16)
    gl.static_assert(0 <= INDEX and INDEX < x.shape[1] // 2)
    shape: gl.constexpr = _get_packed_shape(x.shape[0], x.shape[1])
    even, odd = gl.split(gl.reshape(x, shape))
    for i in gl.static_range(len(shape) - 2):
        lo, hi = gl.split(even)
        even = hi if (INDEX >> i) & 1 else lo
        lo, hi = gl.split(odd)
        odd = hi if (INDEX >> i) & 1 else lo
    return gl.join(even, odd)


@gluon.jit
def fragment_operand(x, value, row_layout: gl.constexpr, PAIR: gl.constexpr):
    """
    Make an FP32 operand depend on a packed pair without changing its value.

    :param x: 16-bit register fragment providing the scheduling dependency
    :param value: FP32 operand to carry across the dependency
    :param row_layout: register layout for the per-row result
    :param PAIR: zero-based index of the adjacent pair to read from each row of x

    :return: unchanged operand in row_layout
    """
    # PRMT selects each byte from identical copies of the operand (0x3210 or +4 per byte).
    pair = _packed_pair(x, PAIR)
    result = gl.inline_asm_elementwise(
        "{ .reg .b32 sel; and.b32 sel, $4, 0x4444; "
        "or.b32 sel, sel, 0x3210; prmt.b32 $0, $2, $2, sel; mov.b32 $1, $0; }",
        constraints="=f,=f,f,f,r",
        args=[value, pair],
        dtype=gl.float32,
        is_pure=True,
        pack=2,
    )
    first, _ = gl.split(result)
    return gl.convert_layout(first, row_layout)


@gluon.jit
def split_n(x, NUM_FRAGMENTS: gl.constexpr = 2):
    """
    Split a register tile into contiguous fragments along N.

    :param x: [M, N] register tile with a layout that permits lane-local splitting
    :param NUM_FRAGMENTS: power-of-two number of equal fragments dividing N

    :return: tuple of [M, N // NUM_FRAGMENTS] tiles in increasing column order
    """
    if NUM_FRAGMENTS == 1:
        return (x,)
    else:
        gl.static_assert(NUM_FRAGMENTS % 2 == 0 and NUM_FRAGMENTS > 0)
        lo, hi = x.reshape([x.shape[0], 2, x.shape[1] // 2]).permute(0, 2, 1).split()
        return split_n(lo, NUM_FRAGMENTS // 2) + split_n(hi, NUM_FRAGMENTS // 2)


@gluon.jit
def join_n(xs):
    """
    Reassemble contiguous register fragments along N in the order produced by split_n.

    :param xs: power-of-two number of equal-width fragments with matching layouts

    :return: register tile with the fragments concatenated along the column dimension
    """
    if len(xs) == 1:
        return xs[0]
    else:
        gl.static_assert(len(xs) % 2 == 0 and len(xs) > 0)
        lo = join_n(xs[: len(xs) // 2])
        hi = join_n(xs[len(xs) // 2 :])
        gl.static_assert(lo.type.layout == hi.type.layout)
        result = gl.join(lo, hi).permute(0, 2, 1).reshape([lo.shape[0], lo.shape[1] * 2])
        return result
