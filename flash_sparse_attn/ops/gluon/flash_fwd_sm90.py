# Copyright (c) 2026, Jingze Shi.
from typing import Optional, Tuple

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_init,
)

from flash_sparse_attn.ops.gluon.scheduler import (
    AttnFwdWork,
    AttnFwdConfig,
    AttnFwdBlockScheduler,
    AttnFwdPointerScheduler,
    AttnMaskScheduler,
    AttnSoftmaxScheduler,
)
from flash_sparse_attn.ops.gluon.softmax import (
    compute_p,
    accumulate_row_sum,
    rescale_o,
    reduce_pred,
)

from flash_sparse_attn.ops.gluon.assert_inputs import assert_fwd_inputs
from flash_sparse_attn.ops.gluon.utils import (
    get_device_num_sms,
    window_sizes_heuristic,
    num_splits_heuristic,
    alloc_fn,
)
from flash_sparse_attn.ops.gluon.launch_grid import get_fwd_grid
from flash_sparse_attn.ops.gluon.kernel_repr import fwd_repr
from flash_sparse_attn.ops.gluon.hopper_helpers import (
    warpgroup_mma_wait,
    pack_mma_operand,
    unpack_mma_operand,
)
from flash_sparse_attn.ops.gluon.flash_fwd_combine import _flash_attn_fwd_combine


@gluon.jit
def _fwd_load_sm90_kernel(
    config: AttnFwdConfig,
    work: AttnFwdWork,
    desc,
    smem,
    ready,
    release,
    n_block,
    iter,
):
    if gl.constexpr(len(desc.block_shape) == 5):
        coords = [
            0x40000000,
            work.offset_k + work.actual_seqlen_k,
            0x40000000 - work.actual_seqlen_k + n_block * config.TILE_N,
            work.head_kv_idx,
            0,
        ]
        shape: gl.constexpr = [1, 1, config.TILE_N, 1, config.TILE_K]
    elif config.HAS_CU_SEQLENS_K:
        coords = [work.offset_k + n_block * config.TILE_N, work.head_kv_idx, 0]
        shape: gl.constexpr = [config.TILE_N, 1, config.TILE_K]
    else:
        coords = [work.batch_idx, n_block * config.TILE_N, work.head_kv_idx, 0]
        shape: gl.constexpr = [1, config.TILE_N, 1, config.TILE_K]

    stage = iter % 2
    # Wait for the reusable stage
    if iter >= 2:
        mbarrier.wait(release.index(stage), ((iter // 2) - 1) & 1)
    mbarrier.expect(ready.index(stage), desc.block_type.nbytes)
    tma.async_load(desc, coords, ready.index(stage), smem.index(stage).reshape(shape))


@gluon.jit
def _fwd_producer_sm90_kernel(
    config: AttnFwdConfig,
    work: AttnFwdWork,
    block_sched: AttnFwdBlockScheduler,
    desc_Q,
    desc_K,
    desc_V,
    sQ,
    sK,
    sV,
    q_ready,
    k_ready,
    v_ready,
    k_release,
    v_release,
):
    # Initialize pipeline iteration
    iter = gl.to_tensor(0)

    # Load Q
    if config.HAS_CU_SEQLENS_Q:
        q_coords = [
            0x40000000,
            work.offset_q + work.actual_seqlen_q,
            0x40000000
            - work.actual_seqlen_q
            + work.m_block * config.TILE_M // config.QHEAD_PER_KVHEAD_PACKGQA,
            work.head_idx * config.QHEAD_PER_KVHEAD_PACKGQA,
            0,
        ]
    else:
        q_coords = (
            [
                work.batch_idx,
                work.m_block * config.TILE_M // config.QHEAD_PER_KVHEAD_PACKGQA,
                work.head_idx,
                work.m_block * config.TILE_M % config.QHEAD_PER_KVHEAD_PACKGQA,
                0,
            ]
            if config.PACK_GQA
            else [work.batch_idx, work.m_block * config.TILE_M, work.head_idx, 0]
        )
    mbarrier.expect(q_ready, desc_Q.block_type.nbytes)
    tma.async_load(desc_Q, q_coords, q_ready, sQ.reshape(desc_Q.block_shape))

    # Prime the K/V pipeline
    prev_n_block = block_sched.get_n_block(0)

    # Load K
    _fwd_load_sm90_kernel(
        config,
        work,
        desc_K,
        sK,
        k_ready,
        k_release,
        prev_n_block,
        iter,
    )

    for iter in range(1, block_sched.num_n_blocks):
        n_block = block_sched.get_n_block(iter)

        # Load next K
        _fwd_load_sm90_kernel(
            config,
            work,
            desc_K,
            sK,
            k_ready,
            k_release,
            n_block,
            iter,
        )

        # Load previous V
        _fwd_load_sm90_kernel(
            config,
            work,
            desc_V,
            sV,
            v_ready,
            v_release,
            prev_n_block,
            iter - 1,
        )

        prev_n_block = n_block

    # Load last V
    _fwd_load_sm90_kernel(
        config,
        work,
        desc_V,
        sV,
        v_ready,
        v_release,
        prev_n_block,
        block_sched.num_n_blocks - 1,
    )


@gluon.jit
def _fwd_inner_sm90_kernel(
    config: AttnFwdConfig,
    work: AttnFwdWork,
    mask_sched: AttnMaskScheduler,
    softmax_sched: AttnSoftmaxScheduler,
    sQ,
    sK,
    sV,
    rP,
    row_max,
    row_sum_partial,
    acc_O,
    is_prev_skip,
    k_ready,
    v_ready,
    k_release,
    v_release,
    n_block,
    iter,
    IS_FIRST: gl.constexpr = False,
):
    # MMA operand layouts
    mma_o_lhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=config.mma_o_layout,
        k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
    )

    k_stage = iter % 2
    k_phase = (iter // 2) & 1
    v_stage = (iter - 1) % 2
    v_phase = ((iter - 1) // 2) & 1

    # Wait for K
    mbarrier.wait(k_ready.index(k_stage), k_phase)

    # NOTE: Issue QK before PV so wait_group(1) leaves PV in flight.
    # Compute S
    acc_S = gl.zeros([config.TILE_M, config.TILE_N], gl.float32, config.mma_s_layout)
    S_pending = warpgroup_mma_init(acc_S)
    S_pending = warpgroup_mma(
        sQ,
        sK.index(k_stage).permute((1, 0)),
        S_pending,
        use_acc=False,
        is_async=True,
    )
    if config.IS_SPARSE and not IS_FIRST:
        # Prepare sparse skip condition while QK is in flight
        row_sum = gl.convert_layout(gl.sum(row_sum_partial, 1), config.mma_s_row_layout)
    if IS_FIRST:
        # Wait for S
        acc_S = warpgroup_mma_wait(num_outstanding=0, deps=(S_pending,))
    else:
        # Wait for V
        mbarrier.wait(v_ready.index(v_stage), v_phase)

        # Prepare P
        rP_prev = unpack_mma_operand(rP, sV.dtype, mma_o_lhs_layout)
        O_pending = warpgroup_mma_init(acc_O)

        if not is_prev_skip:
            # Compute O
            O_pending = warpgroup_mma(rP_prev, sV.index(v_stage), O_pending, is_async=True)
            acc_S = warpgroup_mma_wait(num_outstanding=1, deps=(S_pending,))
            if config.IS_SPARSE:
                # Release K
                mbarrier.arrive(k_release.index(k_stage))

                # Apply mask to S
                acc_S = mask_sched.apply_mask(config, work, acc_S, n_block)
                row_max_curr = gl.max(acc_S, axis=1)
                row_predicates = softmax_sched.score_skip(row_max_curr, row_max, row_sum)

                # NOTE: Keep the PV wait in its issuing branch to avoid spills.
                # Wait for O
                acc_O, rP_prev = warpgroup_mma_wait(num_outstanding=0, deps=(O_pending, rP_prev))
        else:
            # Wait for S
            acc_S = warpgroup_mma_wait(num_outstanding=0, deps=(S_pending,))

            if config.IS_SPARSE:
                # NOTE: Advancing skipped-path K/V release regresses latency.
                # Release K
                mbarrier.arrive(k_release.index(k_stage))

                # Apply mask to S
                acc_S = mask_sched.apply_mask(config, work, acc_S, n_block)
                row_max_curr = gl.max(acc_S, axis=1)
                row_predicates = softmax_sched.score_skip(row_max_curr, row_max, row_sum)

    # Release K
    if not config.IS_SPARSE or IS_FIRST:
        mbarrier.arrive(k_release.index(k_stage))

        # Apply mask to S
        acc_S = mask_sched.apply_mask(config, work, acc_S, n_block)
        row_max_curr = gl.max(acc_S, axis=1)

    if config.IS_SPARSE and not IS_FIRST:
        # Release V
        mbarrier.arrive(v_release.index(v_stage))

        # NOTE: Vote after the previous PV lifetime is closed.
        # Determine skip condition
        is_skip = reduce_pred(row_predicates, SCOPE="partition")
    else:
        is_skip: gl.constexpr = False

    if not is_skip:
        # Apply online softmax
        row_max, safe_max, row_scale = softmax_sched.update_row_scale(row_max, row_max_curr)
        rPlog2 = softmax_sched.compute_plog2(acc_S, row_max=safe_max)
        rP_next = compute_p(rPlog2)
        row_sum_partial = accumulate_row_sum(row_sum_partial, rP_next, row_scale)

        if not config.IS_SPARSE and not IS_FIRST:
            # NOTE: Complete PV before rescaling accumulated O.
            # Wait for O
            # TODO: move independent softmax and pack work before wait0 once supported upstream
            # https://github.com/triton-lang/triton/issues/13133
            acc_O, rP_prev = warpgroup_mma_wait(num_outstanding=0, deps=(O_pending, rP_prev))

            # Release V
            mbarrier.arrive(v_release.index(v_stage))

        # Rescale O accumulator
        acc_O = rescale_o(acc_O, row_scale)

        # Pack P for the next iteration
        rP_next = pack_mma_operand(rP_next, sV.dtype, mma_o_lhs_layout)
    else:
        # Initialize skipped P
        rP_next = gl.full(rP.shape, 0, rP.dtype, rP.type.layout)

    return row_max, row_sum_partial, acc_O, rP_next, is_skip


@gluon.jit
def _fwd_consumer_sm90_kernel(
    config: AttnFwdConfig,
    work: AttnFwdWork,
    block_sched: AttnFwdBlockScheduler,
    ptrs_sched: AttnFwdPointerScheduler,
    mask_sched: AttnMaskScheduler,
    sQ,
    sK,
    sV,
    q_ready,
    k_ready,
    v_ready,
    k_release,
    v_release,
):
    # MMA operand layouts
    mma_o_lhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=config.mma_o_layout,
        k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
    )

    # Initialize accumulators
    row_max = gl.full([config.TILE_M], float("-inf"), gl.float32, config.mma_s_row_layout)
    row_sum_partial = gl.sum(
        gl.zeros([config.TILE_M, config.TILE_N], gl.float32, config.mma_s_layout)
        .reshape([config.TILE_M, config.TILE_N // 8, 4, 2])
        .sum(3),
        1,
    )
    acc_O = gl.zeros([config.TILE_M, config.TILE_K], gl.float32, config.mma_o_layout)

    # Create softmax scheduler
    softmax_sched = AttnSoftmaxScheduler.create(config, work, block_sched.num_n_blocks)

    # Wait for Q
    mbarrier.wait(q_ready, 0)

    # The first iteration produces P without consuming a previous V.
    row_max, row_sum_partial, acc_O, rP, is_skip = _fwd_inner_sm90_kernel(
        config,
        work,
        mask_sched,
        softmax_sched,
        sQ,
        sK,
        sV,
        None,
        row_max,
        row_sum_partial,
        acc_O,
        False,
        k_ready,
        v_ready,
        k_release,
        v_release,
        block_sched.get_n_block(0),
        0,
        IS_FIRST=True,
    )

    for iter in range(1, block_sched.num_n_blocks):
        row_max, row_sum_partial, acc_O, rP, is_skip = _fwd_inner_sm90_kernel(
            config,
            work,
            mask_sched,
            softmax_sched,
            sQ,
            sK,
            sV,
            rP,
            row_max,
            row_sum_partial,
            acc_O,
            is_skip,
            k_ready,
            v_ready,
            k_release,
            v_release,
            block_sched.get_n_block(iter),
            iter,
        )

    # Compute last O
    v_stage = (block_sched.num_n_blocks - 1) % 2
    v_phase = ((block_sched.num_n_blocks - 1) // 2) & 1
    mbarrier.wait(v_ready.index(v_stage), v_phase)
    if not is_skip:
        rP_prev = unpack_mma_operand(rP, sV.dtype, mma_o_lhs_layout)
        O_pending = warpgroup_mma_init(acc_O)
        O_pending = warpgroup_mma(rP_prev, sV.index(v_stage), O_pending, is_async=True)
        acc_O = warpgroup_mma_wait(num_outstanding=0, deps=(O_pending,))

    # Finalize softmax
    row_sum = gl.convert_layout(gl.sum(row_sum_partial, 1), config.mma_s_row_layout)
    row_scale = AttnSoftmaxScheduler.finalize_scale(config, row_sum)
    rLSE = AttnSoftmaxScheduler.finalize_lse(config, row_max, row_sum)

    # Store LSE
    pLSE = ptrs_sched.make_lse_predicate(config, work)
    gLSE = ptrs_sched.make_lse_ptrs(config, work)
    rLSE = gl.convert_layout(rLSE, config.mma_o_row_layout)
    gl.store(gLSE, rLSE, mask=pLSE)

    # Finalize rescale
    acc_O = rescale_o(acc_O, row_scale)

    # Store O
    if config.IS_SPLIT_KV:
        rO = acc_O
    else:
        sQ.store(acc_O.to(sQ.dtype))
        gl.barrier()
        rO = sQ.load(config.copy_o_layout)
    pO = ptrs_sched.make_out_predicate(config, work)
    gO = ptrs_sched.make_out_ptrs(config, work)
    gl.store(gO, rO, mask=pO)


@triton.heuristics(
    {
        "EVEN_M": lambda args: (
            not args["HAS_CU_SEQLENS_Q"]
            and not args["HAS_SEQUSED_Q"]
            and args["seqlen_q"] % args["TILE_M"] == 0
        ),
        "EVEN_N": lambda args: (
            not args["HAS_CU_SEQLENS_K"]
            and not args["HAS_SEQUSED_K"]
            and args["seqlen_k"] % args["TILE_N"] == 0
        ),
    }
)
@gluon.jit(repr=fwd_repr)
def _fwd_sm90_kernel(
    desc_Q,
    desc_K,
    desc_V,
    mOut,
    mLse,
    mWindowSizes,
    mCuSeqlensQ,
    mCuSeqlensK,
    mSeqUsedQ,
    mSeqUsedK,
    stride_ob,
    stride_oh,
    stride_om,
    stride_os,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_wh,
    seqlen_q,
    seqlen_k,
    softmax_scale,
    softmax_threshold,
    head_dim,
    num_heads,
    QHEAD_PER_KVHEAD: gl.constexpr,
    PACK_GQA: gl.constexpr,
    QHEAD_PER_KVHEAD_PACKGQA: gl.constexpr,
    NUM_SPLITS: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    IS_LOCAL: gl.constexpr,
    IS_SPARSE: gl.constexpr,
    IS_SPLIT_KV: gl.constexpr,
    HAS_CU_SEQLENS_Q: gl.constexpr,
    HAS_CU_SEQLENS_K: gl.constexpr,
    HAS_SEQUSED_Q: gl.constexpr,
    HAS_SEQUSED_K: gl.constexpr,
    EVEN_M: gl.constexpr,
    EVEN_N: gl.constexpr,
    TILE_M: gl.constexpr,
    TILE_N: gl.constexpr,
    TILE_K: gl.constexpr,
    warp_size: gl.constexpr,
    num_warps: gl.constexpr,
):
    element_bits: gl.constexpr = desc_Q.dtype.primitive_bitwidth
    elements_per_thread: gl.constexpr = 128 // element_bits
    copy_atom_k: gl.constexpr = min(TILE_K, 1024 // element_bits)
    threads_per_row: gl.constexpr = copy_atom_k // elements_per_thread
    rows_per_warp: gl.constexpr = warp_size // threads_per_row

    copy_o_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, elements_per_thread],
        threads_per_warp=[rows_per_warp, threads_per_row],
        warps_per_cta=[num_warps, 1],
        order=[1, 0],
    )
    mma_s_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0],
        warps_per_cta=[num_warps, 1],
        instr_shape=[16, min(128, TILE_N), 16],
    )
    mma_o_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0],
        warps_per_cta=[num_warps, 1],
        instr_shape=[16, min(128, TILE_K), 16],
    )

    # Create config
    config = AttnFwdConfig.create(
        softmax_scale=softmax_scale,
        softmax_threshold=softmax_threshold,
        window_sizes=mWindowSizes,
        stride_wh=stride_wh,
        QHEAD_PER_KVHEAD=QHEAD_PER_KVHEAD,
        head_dim=head_dim,
        num_heads=num_heads,
        cu_seqlens_q=mCuSeqlensQ,
        cu_seqlens_k=mCuSeqlensK,
        seqused_q=mSeqUsedQ,
        seqused_k=mSeqUsedK,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        copy_o_layout=mma_o_layout if IS_SPLIT_KV else copy_o_layout,
        mma_s_layout=mma_s_layout,
        mma_o_layout=mma_o_layout,
        PACK_GQA=PACK_GQA,
        QHEAD_PER_KVHEAD_PACKGQA=QHEAD_PER_KVHEAD_PACKGQA,
        NUM_SPLITS=NUM_SPLITS,
        TILE_M=TILE_M,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        EVEN_M=EVEN_M,
        EVEN_N=EVEN_N,
        IS_CAUSAL=IS_CAUSAL,
        IS_LOCAL=IS_LOCAL,
        IS_SPARSE=IS_SPARSE,
        IS_SPLIT_KV=IS_SPLIT_KV,
        HAS_CU_SEQLENS_Q=HAS_CU_SEQLENS_Q,
        HAS_CU_SEQLENS_K=HAS_CU_SEQLENS_K,
        HAS_SEQUSED_Q=HAS_SEQUSED_Q,
        HAS_SEQUSED_K=HAS_SEQUSED_K,
    )

    # Create work
    work = config.get_work(IS_LPT=not PACK_GQA and not IS_SPLIT_KV)

    # Early exit if the m_block is outside the sequence
    if config.is_m_empty(work):
        return

    # Create pointer scheduler
    ptrs_sched = AttnFwdPointerScheduler.create(
        Out=mOut,
        Lse=mLse,
        stride_ob=stride_ob,
        stride_oh=stride_oh,
        stride_om=stride_om,
        stride_os=stride_os,
        stride_lb=stride_lb,
        stride_lh=stride_lh,
        stride_ls=stride_ls,
    )

    # Create block scheduler
    block_sched = AttnFwdBlockScheduler.create(config, work)

    # Early exit if no n_blocks to process
    if block_sched.is_n_empty():
        empty_o = gl.zeros(
            [TILE_M, TILE_K],
            mOut.dtype.element_ty,
            config.copy_o_layout,
        )
        pO = ptrs_sched.make_out_predicate(config, work)
        gO = ptrs_sched.make_out_ptrs(config, work)
        gl.store(gO, empty_o, mask=pO)
        empty_lse = gl.full([TILE_M], float("-inf"), mLse.dtype.element_ty, config.mma_o_row_layout)
        pLSE = ptrs_sched.make_lse_predicate(config, work)
        gLSE = ptrs_sched.make_lse_ptrs(config, work)
        gl.store(gLSE, empty_lse, mask=pLSE)
        return

    # Create mask scheduler
    mask_sched = AttnMaskScheduler.create(config, work, block_sched)

    # Allocate shared memory
    sQ_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[TILE_M, TILE_K],
        dtype=desc_Q.block_type.element_ty,
    )
    sK_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[TILE_N, TILE_K],
        dtype=desc_K.block_type.element_ty,
    )
    sV_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[TILE_N, TILE_K],
        dtype=desc_V.block_type.element_ty,
    )
    sQ = gl.allocate_shared_memory(
        element_ty=desc_Q.block_type.element_ty,
        shape=[TILE_M, TILE_K],
        layout=sQ_layout,
    )
    sK = gl.allocate_shared_memory(
        element_ty=desc_K.block_type.element_ty,
        shape=[2, TILE_N, TILE_K],
        layout=sK_layout,
    )
    sV = gl.allocate_shared_memory(
        element_ty=desc_V.block_type.element_ty,
        shape=[2, TILE_N, TILE_K],
        layout=sV_layout,
    )

    # Create Q ready barrier
    q_ready = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(q_ready, count=1)

    # Create K ready barriers
    k_ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(k_ready.index(0), count=1)
    mbarrier.init(k_ready.index(1), count=1)

    # Create V ready barriers
    v_ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(v_ready.index(0), count=1)
    mbarrier.init(v_ready.index(1), count=1)

    # Create K release barriers
    k_release = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(k_release.index(0), count=1)
    mbarrier.init(k_release.index(1), count=1)

    # Create V release barriers
    v_release = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(v_release.index(0), count=1)
    mbarrier.init(v_release.index(1), count=1)

    # Launch warp-specialized pipeline
    gl.warp_specialize(
        [
            (
                _fwd_consumer_sm90_kernel,
                (
                    config,
                    work,
                    block_sched,
                    ptrs_sched,
                    mask_sched,
                    sQ,
                    sK,
                    sV,
                    q_ready,
                    k_ready,
                    v_ready,
                    k_release,
                    v_release,
                ),
            ),
            (
                _fwd_producer_sm90_kernel,
                (
                    config,
                    work,
                    block_sched,
                    desc_Q,
                    desc_K,
                    desc_V,
                    sQ,
                    sK,
                    sV,
                    q_ready,
                    k_ready,
                    v_ready,
                    k_release,
                    v_release,
                ),
            ),
        ],
        [1],
        [24],
    )

    # Invalidate barriers
    mbarrier.invalidate(q_ready)
    mbarrier.invalidate(k_ready.index(0))
    mbarrier.invalidate(k_ready.index(1))
    mbarrier.invalidate(v_ready.index(0))
    mbarrier.invalidate(v_ready.index(1))
    mbarrier.invalidate(k_release.index(0))
    mbarrier.invalidate(k_release.index(1))
    mbarrier.invalidate(v_release.index(0))
    mbarrier.invalidate(v_release.index(1))


def _flash_attn_forward_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    is_local: bool = False,
    is_sparse: bool = False,
    is_split_kv: bool = False,
    pack_gqa: bool = False,
    softmax_scale: Optional[float] = None,
    window_sizes: Optional[torch.Tensor] = None,
    softmax_threshold: Optional[float] = None,
    num_splits: Optional[int] = None,
    seqused_k: Optional[torch.Tensor] = None,
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    num_threads: Optional[int] = None,
    skip_checks: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = q.device
    num_SMs = get_device_num_sms(device)
    batch_size, seqlen_q, num_heads_q, head_dim = q.shape
    _, seqlen_k, num_heads_kv, _ = k.shape
    softmax_scale = softmax_scale if softmax_scale is not None else 1.0 / (head_dim**0.5)
    qhead_per_kvhead = num_heads_q // num_heads_kv
    qhead_per_kvhead_packgqa = num_heads_q // num_heads_kv if pack_gqa else 1
    if is_local and window_sizes is None:
        window_sizes = window_sizes_heuristic(seqlen_k, num_heads_kv, device)
    if softmax_threshold is None:
        softmax_threshold = 1.0 if is_sparse else 0.0

    # Assert the validity of inputs
    if not skip_checks:
        assert_fwd_inputs(
            q=q,
            k=k,
            v=v,
            window_sizes=window_sizes,
            seqused_k=seqused_k,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            device=device,
            pack_gqa=pack_gqa,
        )

    # Setup launch configuration
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    TILE_M = tile_m if tile_m is not None else 128
    TILE_K = max(triton.next_power_of_2(head_dim), 32)
    TILE_N = tile_n if tile_n is not None else min(128, 16384 // TILE_K)
    num_warps = num_threads // warp_size if num_threads is not None else 8
    maxnreg = 168 if head_dim >= 128 else 128
    if is_split_kv and num_splits is None:
        num_splits = num_splits_heuristic(
            batch_size=batch_size,
            seqlen_parallel=seqlen_q * qhead_per_kvhead_packgqa,
            seqlen_loop=seqlen_k,
            num_heads_parallel=num_heads_q // qhead_per_kvhead_packgqa,
            num_heads_kv=num_heads_kv,
            num_SMs=num_SMs,
            TILE_PARALLEL=TILE_M,
            TILE_LOOP=TILE_N,
            is_local=is_local,
        )
        is_split_kv = True if num_splits > 1 else False
    elif not is_split_kv:
        num_splits = 1

    # Allocate outputs
    out = torch.empty_like(q)
    lse = torch.empty(
        (batch_size, num_heads_q, seqlen_q),
        dtype=torch.float32,
        device=q.device,
    )
    if is_split_kv:
        out_partial = torch.empty(
            (num_splits, batch_size, num_heads_q, seqlen_q, head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        lse_partial = torch.empty(
            (num_splits, batch_size, num_heads_q, seqlen_q),
            dtype=torch.float32,
            device=q.device,
        )

    # Setup TMA descriptors
    q_dtype = gl.bfloat16 if q.dtype == torch.bfloat16 else gl.float16
    k_dtype = gl.bfloat16 if k.dtype == torch.bfloat16 else gl.float16
    v_dtype = gl.bfloat16 if v.dtype == torch.bfloat16 else gl.float16
    q_block_shape = (
        [1, TILE_M, 1, TILE_K]
        if not pack_gqa
        else [1, max(TILE_M // qhead_per_kvhead, 1), 1, min(qhead_per_kvhead, TILE_M), TILE_K]
    )
    k_block_shape = [1, TILE_N, 1, TILE_K]
    v_block_shape = [1, TILE_N, 1, TILE_K] if seqused_k is None else [1, 1, TILE_N, 1, TILE_K]
    q_layout = gl.NVMMASharedLayout.get_default_for(q_block_shape, q_dtype)
    k_layout = gl.NVMMASharedLayout.get_default_for(k_block_shape, k_dtype)
    v_layout = gl.NVMMASharedLayout.get_default_for(v_block_shape, v_dtype)
    desc_q = TensorDescriptor.from_tensor(
        q if not pack_gqa else q.unflatten(-2, (num_heads_kv, qhead_per_kvhead)),
        q_block_shape,
        q_layout,
    )
    desc_k = TensorDescriptor.from_tensor(k, k_block_shape, k_layout)
    if seqused_k is None:
        desc_v = TensorDescriptor.from_tensor(v, v_block_shape, v_layout)
    else:
        v_rows = v.flatten(0, 1)
        desc_v = TensorDescriptor(
            v_rows,
            [0x7FFF0000, 0x7FFF0000, 0x40000000, num_heads_kv, head_dim],
            [2**34 - v_rows.stride(0), v_rows.stride(0), *v_rows.stride()],
            v_block_shape,
            v_layout,
        )
        desc_v.allow_small_alloc = True
    triton.set_allocator(alloc_fn)

    # Get the grid for the kernel launch
    grid = get_fwd_grid(
        batch_size=batch_size,
        seqlen_q=seqlen_q,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        pack_gqa=pack_gqa,
        num_splits=num_splits,
        seqlen_k=seqlen_k,
        head_dim=head_dim,
        is_lpt=not pack_gqa and not is_split_kv,
    )

    # Launch the kernel
    _fwd_sm90_kernel[grid](
        desc_q,
        desc_k,
        desc_v,
        out if not is_split_kv else out_partial,
        lse if not is_split_kv else lse_partial,
        window_sizes,
        None,  # cu_seqlens_q
        None,  # cu_seqlens_k
        None,  # seqused_q
        seqused_k,
        out.stride(-4) if not is_split_kv else out_partial.stride(-4),
        out.stride(-2) if not is_split_kv else out_partial.stride(-3),
        out.stride(-3) if not is_split_kv else out_partial.stride(-2),
        0 if not is_split_kv else out_partial.stride(-5),
        lse.stride(-3) if not is_split_kv else lse_partial.stride(-3),
        lse.stride(-2) if not is_split_kv else lse_partial.stride(-2),
        0 if not is_split_kv else lse_partial.stride(-4),
        window_sizes.stride(0) if window_sizes is not None else 0,
        seqlen_q,
        seqlen_k,
        softmax_scale,
        softmax_threshold,
        head_dim,
        num_heads_kv if pack_gqa else num_heads_q,
        QHEAD_PER_KVHEAD=qhead_per_kvhead,
        PACK_GQA=pack_gqa,
        QHEAD_PER_KVHEAD_PACKGQA=qhead_per_kvhead_packgqa,
        NUM_SPLITS=num_splits,
        IS_CAUSAL=is_causal,
        IS_LOCAL=is_local,
        IS_SPARSE=is_sparse,
        IS_SPLIT_KV=is_split_kv,
        HAS_CU_SEQLENS_Q=False,
        HAS_CU_SEQLENS_K=False,
        HAS_SEQUSED_Q=False,
        HAS_SEQUSED_K=seqused_k is not None,
        TILE_M=TILE_M,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        warp_size=warp_size,
        num_warps=num_warps,
        num_stages=1,  # only change compiler metadata
        maxnreg=maxnreg,  # redistribute registers from the producer to compute warps
    )

    if is_split_kv:
        # Combine partial O and LSE
        _flash_attn_fwd_combine(
            out_partial,
            lse_partial,
            out,
            lse,
            skip_checks=True,
        )

    return out, lse


def _flash_attn_varlen_forward_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    is_causal: bool = False,
    is_local: bool = False,
    is_sparse: bool = False,
    is_split_kv: bool = False,
    pack_gqa: bool = False,
    softmax_scale: Optional[float] = None,
    window_sizes: Optional[torch.Tensor] = None,
    softmax_threshold: Optional[float] = None,
    num_splits: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    num_threads: Optional[int] = None,
    skip_checks: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    device = q.device
    num_SMs = get_device_num_sms(device)
    total_q, num_heads_q, head_dim = q.shape
    _, num_heads_kv, _ = k.shape
    batch_size = cu_seqlens_q.shape[0] - 1
    seqlen_q = max_seqlen_q
    seqlen_k = max_seqlen_k
    softmax_scale = softmax_scale if softmax_scale is not None else 1.0 / (head_dim**0.5)
    qhead_per_kvhead = num_heads_q // num_heads_kv
    qhead_per_kvhead_packgqa = num_heads_q // num_heads_kv if pack_gqa else 1
    if is_local and window_sizes is None:
        window_sizes = window_sizes_heuristic(seqlen_k, num_heads_kv, device)
    if softmax_threshold is None:
        softmax_threshold = 1.0 if is_sparse else 0.0

    # Assert the validity of inputs
    if not skip_checks:
        assert_fwd_inputs(
            q=q,
            k=k,
            v=v,
            window_sizes=window_sizes,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            device=device,
            pack_gqa=pack_gqa,
        )

    # Setup launch configuration
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    TILE_M = tile_m if tile_m is not None else 128
    TILE_K = max(triton.next_power_of_2(head_dim), 32)
    TILE_N = tile_n if tile_n is not None else min(128, 16384 // TILE_K)
    num_warps = num_threads // warp_size if num_threads is not None else 8
    maxnreg = 168 if head_dim >= 128 else 128
    if is_split_kv and num_splits is None:
        num_splits = num_splits_heuristic(
            batch_size=batch_size,
            seqlen_parallel=seqlen_q * qhead_per_kvhead_packgqa,
            seqlen_loop=seqlen_k,
            num_heads_parallel=num_heads_q // qhead_per_kvhead_packgqa,
            num_heads_kv=num_heads_kv,
            num_SMs=num_SMs,
            TILE_PARALLEL=TILE_M,
            TILE_LOOP=TILE_N,
            is_local=is_local,
        )
        is_split_kv = True if num_splits > 1 else False
    elif not is_split_kv:
        num_splits = 1

    # Allocate outputs
    out = torch.empty_like(q)
    lse = torch.empty(
        (num_heads_q, total_q),
        dtype=torch.float32,
        device=q.device,
    )
    if is_split_kv:
        out_partial = torch.empty(
            (num_splits, num_heads_q, total_q, head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        lse_partial = torch.empty(
            (num_splits, num_heads_q, total_q),
            dtype=torch.float32,
            device=q.device,
        )

    # Setup TMA descriptors
    q_dtype = gl.bfloat16 if q.dtype == torch.bfloat16 else gl.float16
    k_dtype = gl.bfloat16 if k.dtype == torch.bfloat16 else gl.float16
    v_dtype = gl.bfloat16 if v.dtype == torch.bfloat16 else gl.float16
    q_block_shape = [1, 1, TILE_M // qhead_per_kvhead_packgqa, qhead_per_kvhead_packgqa, TILE_K]
    k_block_shape = [TILE_N, 1, TILE_K]
    v_block_shape = [1, 1, TILE_N, 1, TILE_K]
    q_layout = gl.NVMMASharedLayout.get_default_for(q_block_shape, q_dtype)
    k_layout = gl.NVMMASharedLayout.get_default_for(k_block_shape, k_dtype)
    v_layout = gl.NVMMASharedLayout.get_default_for(v_block_shape, v_dtype)
    desc_q = TensorDescriptor(
        q,
        [0x7FFF0000, 0x7FFF0000, 0x40000000, num_heads_q, head_dim],
        [2**34 - q.stride(0), q.stride(0), *q.stride()],
        q_block_shape,
        q_layout,
    )
    # TODO: move ragged virtual dimensions overstate the compact varlen allocation to TensorDescriptor
    # https://github.com/triton-lang/triton/issues/13001
    desc_q.allow_small_alloc = True
    desc_k = TensorDescriptor.from_tensor(k, k_block_shape, k_layout)
    desc_v = TensorDescriptor(
        v,
        [0x7FFF0000, 0x7FFF0000, 0x40000000, num_heads_kv, head_dim],
        [2**34 - v.stride(0), v.stride(0), *v.stride()],
        v_block_shape,
        v_layout,
    )
    desc_v.allow_small_alloc = True
    triton.set_allocator(alloc_fn)

    # Get the grid for the kernel launch
    grid = get_fwd_grid(
        batch_size=batch_size,
        seqlen_q=seqlen_q,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        pack_gqa=pack_gqa,
        num_splits=num_splits,
        seqlen_k=seqlen_k,
        head_dim=head_dim,
        is_lpt=not pack_gqa and not is_split_kv,
    )

    # Launch the kernel
    _fwd_sm90_kernel[grid](
        desc_q,
        desc_k,
        desc_v,
        out if not is_split_kv else out_partial,
        lse if not is_split_kv else lse_partial,
        window_sizes,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        0,
        out.stride(-2) if not is_split_kv else out_partial.stride(-3),
        out.stride(-3) if not is_split_kv else out_partial.stride(-2),
        0 if not is_split_kv else out_partial.stride(-4),
        0,
        lse.stride(-2) if not is_split_kv else lse_partial.stride(-2),
        0 if not is_split_kv else lse_partial.stride(-3),
        window_sizes.stride(0) if window_sizes is not None else 0,
        seqlen_q,
        seqlen_k,
        softmax_scale,
        softmax_threshold,
        head_dim,
        num_heads_kv if pack_gqa else num_heads_q,
        QHEAD_PER_KVHEAD=qhead_per_kvhead,
        PACK_GQA=pack_gqa,
        QHEAD_PER_KVHEAD_PACKGQA=qhead_per_kvhead_packgqa,
        NUM_SPLITS=num_splits,
        IS_CAUSAL=is_causal,
        IS_LOCAL=is_local,
        IS_SPARSE=is_sparse,
        IS_SPLIT_KV=is_split_kv,
        HAS_CU_SEQLENS_Q=True,
        HAS_CU_SEQLENS_K=True,
        HAS_SEQUSED_Q=seqused_q is not None,
        HAS_SEQUSED_K=seqused_k is not None,
        TILE_M=TILE_M,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        warp_size=warp_size,
        num_warps=num_warps,
        num_stages=1,  # only change compiler metadata
        maxnreg=maxnreg,  # redistribute registers from the producer to compute warps
    )

    if is_split_kv:
        # Combine partial O and LSE
        _flash_attn_fwd_combine(
            out_partial,
            lse_partial,
            out,
            lse,
            cu_seqlens_q=cu_seqlens_q,
            seqused_q=seqused_q,
            max_seqlen_q=max_seqlen_q,
            skip_checks=True,
        )

    return out, lse
