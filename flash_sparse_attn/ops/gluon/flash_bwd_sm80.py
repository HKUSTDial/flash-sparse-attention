from typing import Optional, Tuple

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy

from flash_sparse_attn.ops.gluon.scheduler import (
    AttnBwdGridIndex,
    AttnBwdConfig,
    AttnBwdBlockScheduler,
    AttnBwdPointerScheduler,
    AttnMaskScheduler,
    SoftmaxScheduler,
)

from flash_sparse_attn.ops.gluon.assert_inputs import assert_bwd_inputs
from flash_sparse_attn.ops.gluon.utils import (
    get_device_num_sms,
    window_sizes_heuristic,
    num_splits_heuristic,
)
from flash_sparse_attn.ops.gluon.launch_grid import get_bwd_grid
from flash_sparse_attn.ops.gluon.kernel_repr import bwd_repr
from flash_sparse_attn.ops.gluon.ampere_helpers import gemm
from flash_sparse_attn.ops.gluon.softmax import exp2
from flash_sparse_attn.ops.gluon.flash_bwd_preprocess import (
    _flash_attn_bwd_preprocess,
)
from flash_sparse_attn.ops.gluon.flash_bwd_postprocess import (
    _flash_attn_bwd_postprocess,
)
from flash_sparse_attn.ops.gluon.flash_bwd_combine import _flash_attn_bwd_combine


@gluon.jit
def _bwd_inner_sm80_kernel(
    config: AttnBwdConfig,
    ptrs_sched: AttnBwdPointerScheduler,
    mask_sched: AttnMaskScheduler,
    softmax_sched: SoftmaxScheduler,
    sQ,
    sK,
    sV,
    sLSE,
    sdO,
    sdPsum,
    sP,
    sdS,
    acc_dK,
    acc_dV,
    m_block,
    m_block_max,
    q_stage,
    IS_MASK: gl.constexpr = False,
    MASK_SEQLEN: gl.constexpr = False,
    MASK_CAUSAL: gl.constexpr = False,
    MASK_LOCAL: gl.constexpr = False,
    MASK_SINK: gl.constexpr = False,
):
    # MMA operand layouts
    mma_s_lhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=config.mma_s_layout,
        k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
    )
    mma_s_rhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1,
        parent=config.mma_s_layout,
        k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
    )
    mma_dp_lhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=config.mma_dp_layout,
        k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
    )
    mma_dp_rhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1,
        parent=config.mma_dp_layout,
        k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
    )
    mma_dq_lhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=config.mma_dq_layout,
        k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
    )
    mma_dq_rhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1,
        parent=config.mma_dq_layout,
        k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
    )
    mma_dk_lhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=config.mma_dk_layout,
        k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
    )
    mma_dk_rhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1,
        parent=config.mma_dk_layout,
        k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
    )
    mma_dv_lhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=config.mma_dv_layout,
        k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
    )
    mma_dv_rhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1,
        parent=config.mma_dv_layout,
        k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
    )

    # TODO: Support a CTA-uniform issue predicate for both copy and commit_group to reduce empty copy in last iteration.
    # prefetch_mask = m_block < m_block_max - 1

    # Wait for K, V, Q and LSE
    async_copy.wait_group(1)
    gl.barrier()

    # Compute S
    acc_S = gl.zeros([config.TILE_N, config.TILE_M], gl.float32, config.mma_s_layout)
    acc_S = gemm(
        acc=acc_S,
        sA=sK,
        sB=sQ.index(q_stage).permute((1, 0)),
        lhs_layout=mma_s_lhs_layout,
        rhs_layout=mma_s_rhs_layout,
    )

    if IS_MASK:
        # Apply mask to S
        acc_S = mask_sched.apply_mask(
            acc_S,
            m_block,
            config.mma_s_col_m_offs(),
            config.mma_s_row_n_offs(),
            MASK_SEQLEN=MASK_SEQLEN,
            MASK_CAUSAL=MASK_CAUSAL,
            MASK_LOCAL=MASK_LOCAL,
            MASK_SINK=MASK_SINK,
        )

    # Compute Plog2
    rPlog2 = (
        acc_S * config.softmax_scale_log2
        - sLSE.index(q_stage).load(config.mma_s_col_layout)[None, :]
    )

    # Load next Q
    gQ_next = ptrs_sched.make_q_ptrs(config, m_block + 1)
    async_copy.async_load(
        sQ.index(1 - q_stage),
        gQ_next,
        mask=m_block < m_block_max - 1,
        cache_modifier=".cg",
        eviction_policy="evict_first",
    )

    # Load next LSE
    gLSE_next = ptrs_sched.make_lse_ptrs(config, m_block + 1)
    async_copy.async_load(
        sLSE.index(1 - q_stage),
        gLSE_next,
        mask=m_block < m_block_max - 1,
        cache_modifier=".cg",
        eviction_policy="evict_first",
    )

    # Commit next Q and LSE group
    async_copy.commit_group()

    if not config.IS_SPARSE:
        is_skip: gl.constexpr = False
    else:
        # Determine skip condition
        is_skip = softmax_sched.prob_skip(
            rPlog2, config.get_softmax_threshold_log2(m_block), PRED_SCOPE="cta"
        )

    # Wait for dO and dPsum
    async_copy.wait_group(1)
    gl.barrier()

    if not is_skip:
        # Compute P
        rP = exp2(rPlog2)

        # Compute dP
        acc_dP = gl.zeros([config.TILE_N, config.TILE_M], gl.float32, config.mma_dp_layout)
        acc_dP = gemm(
            acc=acc_dP,
            sA=sV,
            sB=sdO.permute((1, 0)),
            lhs_layout=mma_dp_lhs_layout,
            rhs_layout=mma_dp_rhs_layout,
        )

        # Compute dS
        rdS = gl.convert_layout(rP, config.mma_dp_layout) * (
            acc_dP - sdPsum.index(0).load(config.mma_dp_col_layout)[None, :]
        )
        sP.store(rP.to(sQ.dtype))
        sdS.store(rdS.to(sQ.dtype))
        gl.barrier()

        # Compute dV
        acc_dV = gemm(
            acc=acc_dV,
            sA=sP,
            sB=sdO,
            lhs_layout=mma_dv_lhs_layout,
            rhs_layout=mma_dv_rhs_layout,
        )

        # Compute dK
        acc_dK = gemm(
            acc=acc_dK,
            sA=sdS,
            sB=sQ.index(q_stage),
            lhs_layout=mma_dk_lhs_layout,
            rhs_layout=mma_dk_rhs_layout,
        )

        # Compute dQ
        acc_dQ = gl.zeros([config.TILE_K, config.TILE_M], gl.float32, config.mma_dq_layout)
        acc_dQ = gemm(
            acc=acc_dQ,
            sA=sK.permute((1, 0)),
            sB=sdS,
            lhs_layout=mma_dq_lhs_layout,
            rhs_layout=mma_dq_rhs_layout,
        )

        # Store dQ
        # TODO: fused make_ptrs and per-address_atomic_add to avoid spilling
        gdQaccum = ptrs_sched.make_dq_accum_ptrs(config, m_block)
        gl.atomic_add(gdQaccum, acc_dQ, sem="relaxed")

    # Load next dO
    gdO_next = ptrs_sched.make_do_ptrs(config, m_block + 1)
    async_copy.async_load(
        sdO,
        gdO_next,
        mask=m_block < m_block_max - 1,
        cache_modifier=".cg",
        eviction_policy="evict_first",
    )

    # Load next dPsum
    gdPsum_next = ptrs_sched.make_dpsum_ptrs(config, m_block + 1)
    async_copy.async_load(
        sdPsum.index(0),
        gdPsum_next,
        mask=m_block < m_block_max - 1,
        cache_modifier=".cg",
        eviction_policy="evict_first",
    )

    # Commit next dO and dPsum group
    async_copy.commit_group()

    return acc_dK, acc_dV


@triton.heuristics(
    {
        "EVEN_N": lambda args: (
            not args["HAS_CU_SEQLENS_K"]
            and not args["HAS_SEQUSED_K"]
            and args["seqlen_k"] % args["TILE_N"] == 0
        ),
        "EVEN_M": lambda args: (
            not args["HAS_CU_SEQLENS_Q"]
            and not args["HAS_SEQUSED_Q"]
            and args["seqlen_q"] % args["TILE_M"] == 0
        ),
    }
)
@gluon.jit(repr=bwd_repr)
def _bwd_sm80_kernel(
    mQ,
    mK,
    mV,
    mLSELog2,
    mdO,
    mdPsum,
    mdQaccum,
    mdK,
    mdV,
    mWindowSizes,
    mCuSeqlensQ,
    mCuSeqlensK,
    mSeqUsedQ,
    mSeqUsedK,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_lb,
    stride_lh,
    stride_dob,
    stride_doh,
    stride_dom,
    stride_pb,
    stride_ph,
    stride_dqab,
    stride_dqah,
    stride_dqam,
    stride_dkb,
    stride_dkh,
    stride_dkn,
    stride_dks,
    stride_dvb,
    stride_dvh,
    stride_dvn,
    stride_dvs,
    stride_wh,
    seqlen_q,
    seqlen_k,
    softmax_scale,
    softmax_threshold,
    head_dim,
    num_heads,
    QHEAD_PER_KVHEAD: gl.constexpr,
    NUM_SPLITS: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    IS_LOCAL: gl.constexpr,
    IS_SPARSE: gl.constexpr,
    IS_SPLIT_QO: gl.constexpr,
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
    element_bits: gl.constexpr = mQ.dtype.element_ty.primitive_bitwidth
    elements_per_thread: gl.constexpr = 128 // element_bits
    copy_atom_k: gl.constexpr = min(TILE_K, 1024 // element_bits)
    threads_per_row: gl.constexpr = copy_atom_k // elements_per_thread
    rows_per_warp: gl.constexpr = warp_size // threads_per_row

    copy_q_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, elements_per_thread],
        threads_per_warp=[rows_per_warp, threads_per_row],
        warps_per_cta=[num_warps, 1],
        order=[1, 0],
    )
    copy_k_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, elements_per_thread],
        threads_per_warp=[rows_per_warp, threads_per_row],
        warps_per_cta=[num_warps, 1],
        order=[1, 0],
    )
    copy_v_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, elements_per_thread],
        threads_per_warp=[rows_per_warp, threads_per_row],
        warps_per_cta=[num_warps, 1],
        order=[1, 0],
    )
    copy_do_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, elements_per_thread],
        threads_per_warp=[rows_per_warp, threads_per_row],
        warps_per_cta=[num_warps, 1],
        order=[1, 0],
    )
    copy_dk_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, elements_per_thread],
        threads_per_warp=[rows_per_warp, threads_per_row],
        warps_per_cta=[num_warps, 1],
        order=[1, 0],
    )
    copy_dv_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, elements_per_thread],
        threads_per_warp=[rows_per_warp, threads_per_row],
        warps_per_cta=[num_warps, 1],
        order=[1, 0],
    )
    mma_s_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0],
        warps_per_cta=[num_warps // 2, 2],
        instr_shape=[16, 8],
    )
    mma_dp_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0],
        warps_per_cta=[num_warps // 2, 2],
        instr_shape=[16, 8],
    )
    mma_dq_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0],
        warps_per_cta=[num_warps // 2, 2],
        instr_shape=[16, 8],
    )
    mma_dk_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0],
        warps_per_cta=[num_warps // 2, 2],
        instr_shape=[16, 8],
    )
    mma_dv_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0],
        warps_per_cta=[num_warps // 2, 2],
        instr_shape=[16, 8],
    )

    # Create grid index
    grid_idx = AttnBwdGridIndex.create(
        num_heads=num_heads,
        NUM_SPLITS=NUM_SPLITS,
        QHEAD_PER_KVHEAD=QHEAD_PER_KVHEAD,
        IS_SPLIT_QO=IS_SPLIT_QO,
        IS_LPT=True,
    )

    # Load window sizes
    window_size_sink, window_size_left, window_size_right, window_size_near = (
        grid_idx.load_window_sizes(mWindowSizes, stride_wh, IS_LOCAL=IS_LOCAL)
    )

    # Create config
    config = AttnBwdConfig.create(
        batch_idx=grid_idx.batch_idx,
        head_idx=grid_idx.head_idx,
        head_kv_idx=grid_idx.head_kv_idx,
        split_idx=grid_idx.split_idx,
        n_block=grid_idx.n_block,
        softmax_scale=softmax_scale,
        softmax_threshold=softmax_threshold,
        window_size_sink=window_size_sink,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        window_size_near=window_size_near,
        head_dim=head_dim,
        cu_seqlens_q=mCuSeqlensQ,
        cu_seqlens_k=mCuSeqlensK,
        seqused_q=mSeqUsedQ,
        seqused_k=mSeqUsedK,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        copy_q_layout=copy_q_layout,
        copy_k_layout=copy_k_layout,
        copy_v_layout=copy_v_layout,
        copy_do_layout=copy_do_layout,
        copy_dk_layout=copy_dk_layout,
        copy_dv_layout=copy_dv_layout,
        mma_s_layout=mma_s_layout,
        mma_dp_layout=mma_dp_layout,
        mma_dq_layout=mma_dq_layout,
        mma_dk_layout=mma_dk_layout,
        mma_dv_layout=mma_dv_layout,
        QHEAD_PER_KVHEAD=QHEAD_PER_KVHEAD,
        NUM_SPLITS=NUM_SPLITS,
        TILE_M=TILE_M,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        IS_CAUSAL=IS_CAUSAL,
        IS_LOCAL=IS_LOCAL,
        IS_SPARSE=IS_SPARSE,
        IS_SPLIT_QO=IS_SPLIT_QO,
        HAS_CU_SEQLENS_Q=HAS_CU_SEQLENS_Q,
        HAS_CU_SEQLENS_K=HAS_CU_SEQLENS_K,
        HAS_SEQUSED_Q=HAS_SEQUSED_Q,
        HAS_SEQUSED_K=HAS_SEQUSED_K,
    )

    # Early exit if the m_block is outside the sequence
    if config.is_n_empty():
        return

    # Create pointer scheduler
    ptrs_sched = AttnBwdPointerScheduler.create(
        config=config,
        Q=mQ,
        K=mK,
        V=mV,
        LSELog2=mLSELog2,
        dO=mdO,
        dPsum=mdPsum,
        dQaccum=mdQaccum,
        dK=mdK,
        dV=mdV,
        stride_qb=stride_qb,
        stride_qh=stride_qh,
        stride_qm=stride_qm,
        stride_kb=stride_kb,
        stride_kh=stride_kh,
        stride_kn=stride_kn,
        stride_vb=stride_vb,
        stride_vh=stride_vh,
        stride_vn=stride_vn,
        stride_lb=stride_lb,
        stride_lh=stride_lh,
        stride_dob=stride_dob,
        stride_doh=stride_doh,
        stride_dom=stride_dom,
        stride_pb=stride_pb,
        stride_ph=stride_ph,
        stride_dqab=stride_dqab,
        stride_dqah=stride_dqah,
        stride_dqam=stride_dqam,
        stride_dkb=stride_dkb,
        stride_dkh=stride_dkh,
        stride_dkn=stride_dkn,
        stride_dks=stride_dks,
        stride_dvb=stride_dvb,
        stride_dvh=stride_dvh,
        stride_dvn=stride_dvn,
        stride_dvs=stride_dvs,
    )

    # Create block scheduler
    block_sched = AttnBwdBlockScheduler.create(config)

    # Create mask scheduler
    mask_sched = AttnMaskScheduler.create(config, SWAP_AB=True)

    # Create softmax scheduler
    softmax_sched = SoftmaxScheduler.create(config)

    # Early exit if no m_blocks to process
    if block_sched.is_m_empty():
        return

    # Allocate shared memory
    sQ_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[TILE_M, TILE_K],
        dtype=mQ.dtype.element_ty,
    )
    sK_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[TILE_N, TILE_K],
        dtype=mK.dtype.element_ty,
    )
    sV_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[TILE_N, TILE_K],
        dtype=mV.dtype.element_ty,
    )
    sLSE_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1,
        per_phase=1,
        max_phase=1,
        order=[0],
    )
    sdO_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[TILE_M, TILE_K],
        dtype=mdO.dtype.element_ty,
    )
    sdPsum_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1,
        per_phase=1,
        max_phase=1,
        order=[0],
    )
    sP_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[TILE_N, TILE_M],
        dtype=mQ.dtype.element_ty,
    )
    sdS_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[TILE_N, TILE_M],
        dtype=mQ.dtype.element_ty,
    )
    sQ = gl.allocate_shared_memory(
        element_ty=mQ.dtype.element_ty,
        shape=[2, TILE_M, TILE_K],
        layout=sQ_layout,
    )
    sK = gl.allocate_shared_memory(
        element_ty=mK.dtype.element_ty,
        shape=[TILE_N, TILE_K],
        layout=sK_layout,
    )
    sV = gl.allocate_shared_memory(
        element_ty=mV.dtype.element_ty,
        shape=[TILE_N, TILE_K],
        layout=sV_layout,
    )
    sLSE = gl.allocate_shared_memory(
        element_ty=gl.float32,
        shape=[2, TILE_M],
        layout=sLSE_layout,
    )
    sdO = gl.allocate_shared_memory(
        element_ty=mdO.dtype.element_ty,
        shape=[TILE_M, TILE_K],
        layout=sdO_layout,
    )
    sdPsum = gl.allocate_shared_memory(
        element_ty=gl.float32,
        shape=[1, TILE_M],
        layout=sdPsum_layout,
    )
    sP = gl.allocate_shared_memory(
        element_ty=mQ.dtype.element_ty,
        shape=[TILE_N, TILE_M],
        layout=sP_layout,
    )
    sdS = gl.allocate_shared_memory(
        element_ty=mQ.dtype.element_ty,
        shape=[TILE_N, TILE_M],
        layout=sdS_layout,
    )

    # Initialize the Q stage for the asynchronous copy pipeline
    q_stage = gl.to_tensor(0)

    # Initialize accumulators
    acc_dK = gl.zeros([TILE_N, TILE_K], gl.float32, config.mma_dk_layout)
    acc_dV = gl.zeros([TILE_N, TILE_K], gl.float32, config.mma_dv_layout)

    # Load K
    if not EVEN_N:
        pK = ptrs_sched.make_k_predicate(config)
    gK = ptrs_sched.make_k_ptrs(config)
    async_copy.async_load(
        sK,
        gK,
        mask=pK if not EVEN_N else None,
        cache_modifier=".cg",
        eviction_policy="evict_last",
    )

    # Load V
    if not EVEN_N:
        pV = ptrs_sched.make_v_predicate(config)
    gV = ptrs_sched.make_v_ptrs(config)
    async_copy.async_load(
        sV,
        gV,
        mask=pV if not EVEN_N else None,
        cache_modifier=".cg",
        eviction_policy="evict_last",
    )

    # Commit K and V group
    async_copy.commit_group()

    # Last iteration with seqlen masking
    m_block_max = block_sched.m_block_max - 1

    # Load Q
    if not EVEN_M:
        pQ = ptrs_sched.make_q_predicate(config, m_block_max)
    gQ = ptrs_sched.make_q_ptrs(config, m_block_max)
    async_copy.async_load(
        sQ.index(q_stage),
        gQ,
        mask=pQ if not EVEN_M else None,
        cache_modifier=".cg",
        eviction_policy="evict_first",
    )

    # Load LSE
    if not EVEN_M:
        pLSE = ptrs_sched.make_lse_predicate(config, m_block_max)
    gLSE = ptrs_sched.make_lse_ptrs(config, m_block_max)
    async_copy.async_load(
        sLSE.index(q_stage),
        gLSE,
        mask=pLSE if not EVEN_M else None,
        cache_modifier=".cg",
        eviction_policy="evict_first",
    )

    # Commit Q and LSE group
    async_copy.commit_group()

    # Load dO
    if not EVEN_M:
        pdO = ptrs_sched.make_do_predicate(config, m_block_max)
    gdO = ptrs_sched.make_do_ptrs(config, m_block_max)
    async_copy.async_load(
        sdO,
        gdO,
        mask=pdO if not EVEN_M else None,
        cache_modifier=".cg",
        eviction_policy="evict_first",
    )

    # Load dPsum
    if not EVEN_M:
        pdPsum = ptrs_sched.make_dpsum_predicate(config, m_block_max)
    gdPsum = ptrs_sched.make_dpsum_ptrs(config, m_block_max)
    async_copy.async_load(
        sdPsum.index(0),
        gdPsum,
        mask=pdPsum if not EVEN_M else None,
        cache_modifier=".cg",
        eviction_policy="evict_first",
    )

    # Commit dO and dPsum group
    async_copy.commit_group()

    # Process m_block with seqlen masking
    acc_dK, acc_dV = _bwd_inner_sm80_kernel(
        config,
        ptrs_sched,
        mask_sched,
        softmax_sched,
        sQ,
        sK,
        sV,
        sLSE,
        sdO,
        sdPsum,
        sP,
        sdS,
        acc_dK,
        acc_dV,
        m_block_max,
        m_block_max,
        q_stage,
        IS_MASK=IS_CAUSAL or IS_LOCAL or not EVEN_M,
        MASK_SEQLEN=not EVEN_M,
        MASK_CAUSAL=IS_CAUSAL,
        MASK_LOCAL=IS_LOCAL,
        MASK_SINK=IS_LOCAL,
    )

    # Toggle the q_stage for the remaining range
    q_stage = 1 - q_stage

    if block_sched.m_block_min < (block_sched.m_block_min_no_mask if IS_LOCAL else m_block_max):
        # Synchronize to ensure all previous shared-memory reads are complete
        async_copy.wait_group(0)
        gl.barrier()

        # Load Q
        gQ = ptrs_sched.make_q_ptrs(config, block_sched.m_block_min)
        async_copy.async_load(
            sQ.index(q_stage),
            gQ,
            cache_modifier=".cg",
            eviction_policy="evict_first",
        )

        # Load LSE
        gLSE = ptrs_sched.make_lse_ptrs(config, block_sched.m_block_min)
        async_copy.async_load(
            sLSE.index(q_stage),
            gLSE,
            cache_modifier=".cg",
            eviction_policy="evict_first",
        )

        # Commit Q and LSE group
        async_copy.commit_group()

        # Load dO
        gdO = ptrs_sched.make_do_ptrs(config, block_sched.m_block_min)
        async_copy.async_load(
            sdO,
            gdO,
            cache_modifier=".cg",
            eviction_policy="evict_first",
        )

        # Load dPsum
        gdPsum = ptrs_sched.make_dpsum_ptrs(config, block_sched.m_block_min)
        async_copy.async_load(
            sdPsum.index(0),
            gdPsum,
            cache_modifier=".cg",
            eviction_policy="evict_first",
        )

        # Commit dO and dPsum group
        async_copy.commit_group()

    if IS_CAUSAL or IS_LOCAL:
        # Process m_blocks with causal masking
        for m_block in range(
            block_sched.m_block_min,
            block_sched.m_block_min_no_mask,
        ):
            acc_dK, acc_dV = _bwd_inner_sm80_kernel(
                config,
                ptrs_sched,
                mask_sched,
                softmax_sched,
                sQ,
                sK,
                sV,
                sLSE,
                sdO,
                sdPsum,
                sP,
                sdS,
                acc_dK,
                acc_dV,
                m_block,
                block_sched.m_block_min_no_mask if IS_LOCAL else m_block_max,
                q_stage,
                IS_MASK=True,
                MASK_SEQLEN=False,
                MASK_CAUSAL=IS_CAUSAL,
                MASK_LOCAL=IS_LOCAL,
                MASK_SINK=False,
            )

            # Toggle the q_stage for the next iteration
            q_stage = 1 - q_stage

    if not IS_LOCAL and block_sched.m_block_min_no_mask < m_block_max:
        # Process m_blocks without masking
        for m_block in range(
            block_sched.m_block_min_no_mask,
            m_block_max,
        ):
            acc_dK, acc_dV = _bwd_inner_sm80_kernel(
                config,
                ptrs_sched,
                mask_sched,
                softmax_sched,
                sQ,
                sK,
                sV,
                sLSE,
                sdO,
                sdPsum,
                sP,
                sdS,
                acc_dK,
                acc_dV,
                m_block,
                m_block_max,
                q_stage,
                IS_MASK=False,
                MASK_SEQLEN=False,
                MASK_CAUSAL=False,
                MASK_LOCAL=False,
                MASK_SINK=False,
            )

            # Toggle the q_stage for the next iteration
            q_stage = 1 - q_stage

    if IS_LOCAL:
        if block_sched.m_block_window_min < block_sched.m_block_window_max:
            # Synchronize to ensure all previous shared-memory reads are complete
            async_copy.wait_group(0)
            gl.barrier()

            # Load Q
            gQ = ptrs_sched.make_q_ptrs(config, block_sched.m_block_window_min)
            async_copy.async_load(
                sQ.index(q_stage),
                gQ,
                cache_modifier=".cg",
                eviction_policy="evict_first",
            )

            # Load LSE
            gLSE = ptrs_sched.make_lse_ptrs(config, block_sched.m_block_window_min)
            async_copy.async_load(
                sLSE.index(q_stage),
                gLSE,
                cache_modifier=".cg",
                eviction_policy="evict_first",
            )

            # Commit Q and LSE group
            async_copy.commit_group()

            # Load dO
            gdO = ptrs_sched.make_do_ptrs(config, block_sched.m_block_window_min)
            async_copy.async_load(
                sdO,
                gdO,
                cache_modifier=".cg",
                eviction_policy="evict_first",
            )

            # Load dPsum
            gdPsum = ptrs_sched.make_dpsum_ptrs(config, block_sched.m_block_window_min)
            async_copy.async_load(
                sdPsum.index(0),
                gdPsum,
                cache_modifier=".cg",
                eviction_policy="evict_first",
            )

            # Commit dO and dPsum group
            async_copy.commit_group()

        # Process m_blocks with local right masking
        if block_sched.m_block_window_min < block_sched.m_block_window_min_no_mask:
            for m_block in range(
                block_sched.m_block_window_min,
                block_sched.m_block_window_min_no_mask,
            ):
                acc_dK, acc_dV = _bwd_inner_sm80_kernel(
                    config,
                    ptrs_sched,
                    mask_sched,
                    softmax_sched,
                    sQ,
                    sK,
                    sV,
                    sLSE,
                    sdO,
                    sdPsum,
                    sP,
                    sdS,
                    acc_dK,
                    acc_dV,
                    m_block,
                    block_sched.m_block_window_max,
                    q_stage,
                    IS_MASK=True,
                    MASK_SEQLEN=False,
                    MASK_CAUSAL=False,
                    MASK_LOCAL=True,
                    MASK_SINK=False,
                )

                # Toggle the q_stage for the next iteration
                q_stage = 1 - q_stage

        # Process m_blocks without masking
        if block_sched.m_block_window_min_no_mask < block_sched.m_block_window_max_no_mask:
            for m_block in range(
                block_sched.m_block_window_min_no_mask,
                block_sched.m_block_window_max_no_mask,
            ):
                acc_dK, acc_dV = _bwd_inner_sm80_kernel(
                    config,
                    ptrs_sched,
                    mask_sched,
                    softmax_sched,
                    sQ,
                    sK,
                    sV,
                    sLSE,
                    sdO,
                    sdPsum,
                    sP,
                    sdS,
                    acc_dK,
                    acc_dV,
                    m_block,
                    block_sched.m_block_window_max,
                    q_stage,
                    IS_MASK=False,
                    MASK_SEQLEN=False,
                    MASK_CAUSAL=False,
                    MASK_LOCAL=False,
                    MASK_SINK=False,
                )

                # Toggle the q_stage for the next iteration
                q_stage = 1 - q_stage

        # Process m_blocks with local left masking
        if block_sched.m_block_window_max_no_mask < block_sched.m_block_window_max:
            for m_block in range(
                block_sched.m_block_window_max_no_mask,
                block_sched.m_block_window_max,
            ):
                acc_dK, acc_dV = _bwd_inner_sm80_kernel(
                    config,
                    ptrs_sched,
                    mask_sched,
                    softmax_sched,
                    sQ,
                    sK,
                    sV,
                    sLSE,
                    sdO,
                    sdPsum,
                    sP,
                    sdS,
                    acc_dK,
                    acc_dV,
                    m_block,
                    block_sched.m_block_window_max,
                    q_stage,
                    IS_MASK=True,
                    MASK_SEQLEN=False,
                    MASK_CAUSAL=False,
                    MASK_LOCAL=True,
                    MASK_SINK=False,
                )

                # Toggle the q_stage for the next iteration
                q_stage = 1 - q_stage

        if block_sched.m_block_sink_min < block_sched.m_block_sink_max:
            # Synchronize to ensure all previous shared-memory reads are complete
            async_copy.wait_group(0)
            gl.barrier()

            # Load Q
            gQ = ptrs_sched.make_q_ptrs(config, block_sched.m_block_sink_min)
            async_copy.async_load(
                sQ.index(q_stage),
                gQ,
                cache_modifier=".cg",
                eviction_policy="evict_first",
            )

            # Load LSE
            gLSE = ptrs_sched.make_lse_ptrs(config, block_sched.m_block_sink_min)
            async_copy.async_load(
                sLSE.index(q_stage),
                gLSE,
                cache_modifier=".cg",
                eviction_policy="evict_first",
            )

            # Commit Q and LSE group
            async_copy.commit_group()

            # Load dO
            gdO = ptrs_sched.make_do_ptrs(config, block_sched.m_block_sink_min)
            async_copy.async_load(
                sdO,
                gdO,
                cache_modifier=".cg",
                eviction_policy="evict_first",
            )

            # Load dPsum
            gdPsum = ptrs_sched.make_dpsum_ptrs(config, block_sched.m_block_sink_min)
            async_copy.async_load(
                sdPsum.index(0),
                gdPsum,
                cache_modifier=".cg",
                eviction_policy="evict_first",
            )

            # Commit dO and dPsum group
            async_copy.commit_group()

            # Process m_blocks with pefix-sink masking
            for m_block in range(
                block_sched.m_block_sink_min,
                block_sched.m_block_sink_max,
            ):
                acc_dK, acc_dV = _bwd_inner_sm80_kernel(
                    config,
                    ptrs_sched,
                    mask_sched,
                    softmax_sched,
                    sQ,
                    sK,
                    sV,
                    sLSE,
                    sdO,
                    sdPsum,
                    sP,
                    sdS,
                    acc_dK,
                    acc_dV,
                    m_block,
                    block_sched.m_block_sink_max,
                    q_stage,
                    IS_MASK=True,
                    MASK_SEQLEN=False,
                    MASK_CAUSAL=False,
                    MASK_LOCAL=True,
                    MASK_SINK=True,
                )

                # Toggle the q_stage for the next iteration
                q_stage = 1 - q_stage

    if not config.IS_SPLIT_QO and config.QHEAD_PER_KVHEAD == 1:
        # Synchronize to ensure all previous shared-memory reads are complete
        gl.barrier()

    # Store dV
    if config.IS_SPLIT_QO or config.QHEAD_PER_KVHEAD > 1:
        rdV = acc_dV
    else:
        sV.store(acc_dV.to(sV.dtype))
        gl.barrier()
        rdV = sV.load(config.copy_dv_layout)
    if not EVEN_N and not config.IS_SPLIT_QO:
        pdV = ptrs_sched.make_dv_predicate(config)
    gdV = ptrs_sched.make_dv_ptrs(config)
    if config.QHEAD_PER_KVHEAD > 1:
        gl.atomic_add(
            gdV, rdV, mask=pdV if not EVEN_N and not config.IS_SPLIT_QO else None, sem="relaxed"
        )
    else:
        gl.store(gdV, rdV, mask=pdV if not EVEN_N and not config.IS_SPLIT_QO else None)

    # Scale dK
    acc_dK = acc_dK * softmax_scale

    # Store dK
    if config.IS_SPLIT_QO or config.QHEAD_PER_KVHEAD > 1:
        rdK = acc_dK
    else:
        sK.store(acc_dK.to(sK.dtype))
        gl.barrier()
        rdK = sK.load(config.copy_dk_layout)
    if not EVEN_N and not config.IS_SPLIT_QO:
        pdK = ptrs_sched.make_dk_predicate(config)
    gdK = ptrs_sched.make_dk_ptrs(config)
    if config.QHEAD_PER_KVHEAD > 1:
        gl.atomic_add(
            gdK, rdK, mask=pdK if not EVEN_N and not config.IS_SPLIT_QO else None, sem="relaxed"
        )
    else:
        gl.store(gdK, rdK, mask=pdK if not EVEN_N and not config.IS_SPLIT_QO else None)


def _flash_attn_backward_sm80(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    is_causal: bool = False,
    is_local: bool = False,
    is_sparse: bool = False,
    is_split_qo: bool = False,
    softmax_scale: Optional[float] = None,
    window_sizes: Optional[torch.Tensor] = None,
    softmax_threshold: Optional[float] = None,
    num_splits: Optional[int] = None,
    seqused_k: Optional[torch.Tensor] = None,
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    num_threads: Optional[int] = None,
    skip_checks: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = q.device
    num_SMs = get_device_num_sms(device)
    batch_size, seqlen_q, num_heads_q, head_dim = q.shape
    _, seqlen_k, num_heads_kv, _ = k.shape
    softmax_scale = softmax_scale if softmax_scale is not None else 1.0 / (head_dim**0.5)
    qhead_per_kvhead = num_heads_q // num_heads_kv
    if is_local and window_sizes is None:
        window_sizes = window_sizes_heuristic(seqlen_k, num_heads_kv, device)
    if softmax_threshold is None:
        softmax_threshold = 1.0 if is_sparse else 0.0

    # Assert the validity of inputs
    if not skip_checks:
        assert_bwd_inputs(
            q=q,
            k=k,
            v=v,
            out=out,
            lse=lse,
            dout=dout,
            window_sizes=window_sizes,
            seqused_k=seqused_k,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            device=device,
        )

    # Setup launch configuration
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    TILE_N = tile_n if tile_n is not None else 128
    TILE_K = max(triton.next_power_of_2(head_dim), 32)
    TILE_M = tile_m if tile_m is not None else 64
    num_warps = num_threads // warp_size if num_threads is not None else 8
    if is_split_qo and num_splits is None:
        num_splits = num_splits_heuristic(
            batch_size=batch_size,
            seqlen_parallel=seqlen_k,
            seqlen_loop=seqlen_q,
            num_heads_parallel=num_heads_q,
            num_heads_kv=num_heads_kv,
            num_SMs=num_SMs,
            TILE_PARALLEL=TILE_N,
            TILE_LOOP=TILE_M,
            is_local=is_local,
        )
        is_split_qo = True if num_splits > 1 else False
    elif not is_split_qo:
        num_splits = 1

    # Allocate outputs
    seqlen_q_rounded = (seqlen_q + TILE_M - 1) // TILE_M * TILE_M
    seqlen_k_rounded = (seqlen_k + TILE_N - 1) // TILE_N * TILE_N
    dq = torch.empty_like(q, dtype=dout.dtype)
    if not is_split_qo and qhead_per_kvhead > 1:
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)
    else:
        dk = torch.zeros_like(k, dtype=dout.dtype)
        dv = torch.zeros_like(v, dtype=dout.dtype)
    lse_log2 = torch.empty(
        (batch_size, num_heads_q, seqlen_q_rounded),
        dtype=torch.float32,
        device=q.device,
    )
    dpsum = torch.empty(
        (batch_size, num_heads_q, seqlen_q_rounded),
        dtype=torch.float32,
        device=q.device,
    )
    dq_accum = torch.empty(
        (batch_size, num_heads_q, seqlen_q_rounded, head_dim),
        dtype=torch.float32,
        device=q.device,
    )
    if is_split_qo:
        dk_partial = torch.zeros(
            (num_splits, batch_size, num_heads_kv, seqlen_k_rounded, head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        dv_partial = torch.zeros(
            (num_splits, batch_size, num_heads_kv, seqlen_k_rounded, head_dim),
            dtype=torch.float32,
            device=q.device,
        )

    # Preprocess
    _flash_attn_bwd_preprocess(
        out=out,
        dout=dout,
        dpsum=dpsum,
        lse=lse,
        lse_log2=lse_log2,
        dq_accum=dq_accum,
        padded_tile_m=TILE_M,
    )

    # Get the grid for the kernel launch
    grid = get_bwd_grid(
        seqlen_k=seqlen_k,
        num_heads_q=num_heads_q,
        batch_size=batch_size,
        num_splits=num_splits,
        seqlen_q=seqlen_q,
        head_dim=head_dim,
        is_lpt=True,
    )

    # Launch the kernel
    _bwd_sm80_kernel[grid](
        q,
        k,
        v,
        lse_log2,
        dout,
        dpsum,
        dq_accum,
        dk if not is_split_qo else dk_partial,
        dv if not is_split_qo else dv_partial,
        window_sizes,
        None,  # cu_seqlens_q
        None,  # cu_seqlens_k
        None,  # seqused_q
        seqused_k,
        q.stride(-4),
        q.stride(-2),
        q.stride(-3),
        k.stride(-4),
        k.stride(-2),
        k.stride(-3),
        v.stride(-4),
        v.stride(-2),
        v.stride(-3),
        lse_log2.stride(-3),
        lse_log2.stride(-2),
        dout.stride(-4),
        dout.stride(-2),
        dout.stride(-3),
        dpsum.stride(-3),
        dpsum.stride(-2),
        dq_accum.stride(-4),
        dq_accum.stride(-3),
        dq_accum.stride(-2),
        dk.stride(-4) if not is_split_qo else dk_partial.stride(-4),
        dk.stride(-2) if not is_split_qo else dk_partial.stride(-3),
        dk.stride(-3) if not is_split_qo else dk_partial.stride(-2),
        0 if not is_split_qo else dk_partial.stride(0),
        dv.stride(-4) if not is_split_qo else dv_partial.stride(-4),
        dv.stride(-2) if not is_split_qo else dv_partial.stride(-3),
        dv.stride(-3) if not is_split_qo else dv_partial.stride(-2),
        0 if not is_split_qo else dv_partial.stride(0),
        window_sizes.stride(0) if window_sizes is not None else 0,
        seqlen_q,
        seqlen_k,
        softmax_scale,
        softmax_threshold,
        head_dim,
        num_heads_q,
        QHEAD_PER_KVHEAD=qhead_per_kvhead,
        NUM_SPLITS=num_splits,
        IS_CAUSAL=is_causal,
        IS_LOCAL=is_local,
        IS_SPARSE=is_sparse,
        IS_SPLIT_QO=is_split_qo,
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
    )

    # Postprocess dQ
    _flash_attn_bwd_postprocess(
        dq_accum=dq_accum,
        dq=dq,
        scale=softmax_scale,
        padded_tile_m=TILE_M,
    )

    if is_split_qo:
        # Combine partial dK and dV
        _flash_attn_bwd_combine(
            dk_partial=dk_partial,
            dv_partial=dv_partial,
            dk=dk,
            dv=dv,
            seqused_k=seqused_k,
            padded_tile_n=TILE_N,
            skip_checks=True,
        )
    elif qhead_per_kvhead > 1:
        dk = dk.to(dout.dtype)
        dv = dv.to(dout.dtype)

    return dq, dk, dv


def _flash_attn_varlen_backward_sm80(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    is_causal: bool = False,
    is_local: bool = False,
    is_sparse: bool = False,
    is_split_qo: bool = False,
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = q.device
    num_SMs = get_device_num_sms(device)
    total_q, num_heads_q, head_dim = q.shape
    total_k, num_heads_kv, _ = k.shape
    batch_size = cu_seqlens_q.shape[0] - 1
    seqlen_q = max_seqlen_q
    seqlen_k = max_seqlen_k
    softmax_scale = softmax_scale if softmax_scale is not None else 1.0 / (head_dim**0.5)
    qhead_per_kvhead = num_heads_q // num_heads_kv
    if is_local and window_sizes is None:
        window_sizes = window_sizes_heuristic(seqlen_k, num_heads_kv, device)
    if softmax_threshold is None:
        softmax_threshold = 1.0 if is_sparse else 0.0

    # Assert the validity of inputs
    if not skip_checks:
        assert_bwd_inputs(
            q=q,
            k=k,
            v=v,
            out=out,
            lse=lse,
            dout=dout,
            window_sizes=window_sizes,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            device=device,
        )

    # Setup launch configuration
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    TILE_N = tile_n if tile_n is not None else 128
    TILE_K = max(triton.next_power_of_2(head_dim), 32)
    TILE_M = tile_m if tile_m is not None else 64
    num_warps = num_threads // warp_size if num_threads is not None else 8
    if is_split_qo and num_splits is None:
        num_splits = num_splits_heuristic(
            batch_size=batch_size,
            seqlen_parallel=seqlen_k,
            seqlen_loop=seqlen_q,
            num_heads_parallel=num_heads_q,
            num_heads_kv=num_heads_kv,
            num_SMs=num_SMs,
            TILE_PARALLEL=TILE_N,
            TILE_LOOP=TILE_M,
            is_local=is_local,
        )
        is_split_qo = True if num_splits > 1 else False
    elif not is_split_qo:
        num_splits = 1

    # Allocate outputs
    total_q_rounded = (total_q + batch_size * TILE_M - 1) // TILE_M * TILE_M
    total_k_rounded = (total_k + batch_size * TILE_N - 1) // TILE_N * TILE_N
    dq = torch.empty_like(q, dtype=dout.dtype)
    if not is_split_qo and qhead_per_kvhead > 1:
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)
    else:
        dk = torch.zeros_like(k, dtype=dout.dtype)
        dv = torch.zeros_like(v, dtype=dout.dtype)
    lse_log2 = torch.empty(
        (num_heads_q, total_q_rounded),
        dtype=torch.float32,
        device=q.device,
    )
    dpsum = torch.empty(
        (num_heads_q, total_q_rounded),
        dtype=torch.float32,
        device=q.device,
    )
    dq_accum = torch.empty(
        (num_heads_q, total_q_rounded, head_dim),
        dtype=torch.float32,
        device=q.device,
    )
    if is_split_qo:
        dk_partial = torch.zeros(
            (num_splits, num_heads_kv, total_k_rounded, head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        dv_partial = torch.zeros(
            (num_splits, num_heads_kv, total_k_rounded, head_dim),
            dtype=torch.float32,
            device=q.device,
        )

    # Preprocess
    _flash_attn_bwd_preprocess(
        out=out,
        dout=dout,
        dpsum=dpsum,
        lse=lse,
        lse_log2=lse_log2,
        dq_accum=dq_accum,
        cu_seqlens_q=cu_seqlens_q,
        seqused_q=seqused_q,
        max_seqlen_q=max_seqlen_q,
        padded_tile_m=TILE_M,
    )

    # Get the grid for the kernel launch
    grid = get_bwd_grid(
        seqlen_k=seqlen_k,
        num_heads_q=num_heads_q,
        batch_size=batch_size,
        num_splits=num_splits,
        seqlen_q=seqlen_q,
        head_dim=head_dim,
        is_lpt=True,
    )

    # Launch the kernel
    _bwd_sm80_kernel[grid](
        q,
        k,
        v,
        lse_log2,
        dout,
        dpsum,
        dq_accum,
        dk if not is_split_qo else dk_partial,
        dv if not is_split_qo else dv_partial,
        window_sizes,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        0,
        q.stride(-2),
        q.stride(-3),
        0,
        k.stride(-2),
        k.stride(-3),
        0,
        v.stride(-2),
        v.stride(-3),
        0,
        lse_log2.stride(-2),
        0,
        dout.stride(-2),
        dout.stride(-3),
        0,
        dpsum.stride(-2),
        0,
        dq_accum.stride(-3),
        dq_accum.stride(-2),
        0,
        dk.stride(-2) if not is_split_qo else dk_partial.stride(-3),
        dk.stride(-3) if not is_split_qo else dk_partial.stride(-2),
        0 if not is_split_qo else dk_partial.stride(-4),
        0,
        dv.stride(-2) if not is_split_qo else dv_partial.stride(-3),
        dv.stride(-3) if not is_split_qo else dv_partial.stride(-2),
        0 if not is_split_qo else dv_partial.stride(-4),
        window_sizes.stride(0) if window_sizes is not None else 0,
        seqlen_q,
        seqlen_k,
        softmax_scale,
        softmax_threshold,
        head_dim,
        num_heads_q,
        QHEAD_PER_KVHEAD=qhead_per_kvhead,
        NUM_SPLITS=num_splits,
        IS_CAUSAL=is_causal,
        IS_LOCAL=is_local,
        IS_SPARSE=is_sparse,
        IS_SPLIT_QO=is_split_qo,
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
    )

    # Postprocess dQ
    _flash_attn_bwd_postprocess(
        dq_accum=dq_accum,
        dq=dq,
        scale=softmax_scale,
        cu_seqlens_q=cu_seqlens_q,
        seqused_q=seqused_q,
        max_seqlen_q=max_seqlen_q,
        padded_tile_m=TILE_M,
    )

    if is_split_qo:
        # Combine partial dK and dV
        _flash_attn_bwd_combine(
            dk_partial=dk_partial,
            dv_partial=dv_partial,
            dk=dk,
            dv=dv,
            cu_seqlens_k=cu_seqlens_k,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
            padded_tile_n=TILE_N,
            skip_checks=True,
        )
    elif qhead_per_kvhead > 1:
        dk = dk.to(dout.dtype)
        dv = dv.to(dout.dtype)

    return dq, dk, dv
