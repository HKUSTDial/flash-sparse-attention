from typing import Optional, Tuple

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from flash_sparse_attn.ops.gluon.scheduler import (
    AttnBwdConfig,
    AttnBwdWork,
    AttnBwdBlockScheduler,
    AttnBwdPointerScheduler,
    AttnMaskScheduler,
    AttnSoftmaxScheduler,
)

from flash_sparse_attn.ops.gluon.assert_inputs import assert_bwd_inputs
from flash_sparse_attn.ops.gluon.utils import (
    get_device_num_sms,
    window_sizes_heuristic,
    num_splits_heuristic,
)
from flash_sparse_attn.ops.gluon.launch_grid import get_bwd_grid
from flash_sparse_attn.ops.gluon.kernel_repr import bwd_repr
from flash_sparse_attn.ops.gluon.pipeline import PipelineCpAsyncSM80, PipelineAsyncMmaSM80
from flash_sparse_attn.ops.gluon.ampere_helpers import (
    async_load,
    gemm,
)
from flash_sparse_attn.ops.gluon.softmax import compute_p, compute_ds
from flash_sparse_attn.ops.gluon.flash_bwd_preprocess import (
    _flash_attn_bwd_preprocess,
)
from flash_sparse_attn.ops.gluon.flash_bwd_postprocess import (
    _flash_attn_bwd_postprocess,
)
from flash_sparse_attn.ops.gluon.flash_bwd_combine import _flash_attn_bwd_combine


@gluon.aggregate
class FlashAttentionBackwardSm80:
    config: AttnBwdConfig
    work: AttnBwdWork
    block_sched: AttnBwdBlockScheduler
    ptrs_sched: AttnBwdPointerScheduler
    mask_sched: AttnMaskScheduler
    kv_pipeline: PipelineCpAsyncSM80
    q_pipeline: PipelineCpAsyncSM80
    do_pipeline: PipelineCpAsyncSM80
    pds_pipeline: PipelineAsyncMmaSM80

    @gluon.jit
    def prologue(self):
        # Load K
        sK, sV = self.kv_pipeline.producer_acquire()
        pK = self.ptrs_sched.make_k_predicate(self.config, self.work)
        gK = self.ptrs_sched.make_k_ptrs(self.config, self.work)
        async_load(
            sK,
            gK,
            mask=pK,
            EVICTION_POLICY="evict_last",
        )

        # Load V
        pV = self.ptrs_sched.make_v_predicate(self.config, self.work)
        gV = self.ptrs_sched.make_v_ptrs(self.config, self.work)
        async_load(
            sV,
            gV,
            mask=pV,
            EVICTION_POLICY="evict_last",
        )

        # Commit K and V group
        self.kv_pipeline.producer_commit()

        # Prime the Q/dO pipeline. The first block may be partial in a single-block split.
        m_block = self.block_sched.get_m_block(0)
        is_last = self.block_sched.num_m_blocks == 1

        # Load Q
        sQ, sLSE = self.q_pipeline.producer_acquire()
        pQ = self.ptrs_sched.make_q_predicate(self.config, self.work, m_block, is_last=is_last)
        gQ = self.ptrs_sched.make_q_ptrs(self.config, self.work, m_block)
        async_load(
            sQ,
            gQ,
            mask=pQ,
        )

        # Load LSE
        pLSE = self.ptrs_sched.make_lse_predicate(self.config, self.work, m_block, is_last=is_last)
        gLSE = self.ptrs_sched.make_lse_ptrs(self.config, self.work, m_block)
        async_load(
            sLSE,
            gLSE,
            mask=pLSE,
        )

        # Commit Q and LSE group
        self.q_pipeline.producer_commit()

        # Load dO
        sdO, sdPsum = self.do_pipeline.producer_acquire()
        pdO = self.ptrs_sched.make_do_predicate(self.config, self.work, m_block, is_last=is_last)
        gdO = self.ptrs_sched.make_do_ptrs(self.config, self.work, m_block)
        async_load(
            sdO,
            gdO,
            mask=pdO,
        )

        # Load dPsum
        pdPsum = self.ptrs_sched.make_dpsum_predicate(
            self.config, self.work, m_block, is_last=is_last
        )
        gdPsum = self.ptrs_sched.make_dpsum_ptrs(self.config, self.work, m_block)
        async_load(
            sdPsum,
            gdPsum,
            mask=pdPsum,
        )

        # Commit dO and dPsum group
        self.do_pipeline.producer_commit()

    @gluon.jit
    def mainloop(self):
        # Initialize accumulators
        acc_dK = gl.zeros(
            [self.config.TILE_N, self.config.TILE_K], gl.float32, self.config.mma_dk_layout
        )
        acc_dV = gl.zeros(
            [self.config.TILE_N, self.config.TILE_K], gl.float32, self.config.mma_dv_layout
        )

        # Process m_block
        for iter in range(self.block_sched.num_m_blocks):
            m_block = self.block_sched.get_m_block(iter)
            next_m_block = self.block_sched.get_m_block(iter + 1)
            has_next = iter + 1 < self.block_sched.num_m_blocks
            is_next_last = iter + 2 == self.block_sched.num_m_blocks

            # Waiting for Q and LSE also covers the resident K/V group.
            sQ, sLSE = self.q_pipeline.consumer_wait(iter, NUM_PENDING=1)
            sK, sV = self.kv_pipeline.get_tile()

            # MMA operand layouts
            mma_s_lhs_layout: gl.constexpr = gl.DotOperandLayout(
                operand_index=0,
                parent=self.config.mma_s_layout,
                k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
            )
            mma_s_rhs_layout: gl.constexpr = gl.DotOperandLayout(
                operand_index=1,
                parent=self.config.mma_s_layout,
                k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
            )
            mma_dp_lhs_layout: gl.constexpr = gl.DotOperandLayout(
                operand_index=0,
                parent=self.config.mma_dp_layout,
                k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
            )
            mma_dp_rhs_layout: gl.constexpr = gl.DotOperandLayout(
                operand_index=1,
                parent=self.config.mma_dp_layout,
                k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
            )
            mma_dq_lhs_layout: gl.constexpr = gl.DotOperandLayout(
                operand_index=0,
                parent=self.config.mma_dq_layout,
                k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
            )
            mma_dq_rhs_layout: gl.constexpr = gl.DotOperandLayout(
                operand_index=1,
                parent=self.config.mma_dq_layout,
                k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
            )
            mma_dk_lhs_layout: gl.constexpr = gl.DotOperandLayout(
                operand_index=0,
                parent=self.config.mma_dk_layout,
                k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
            )
            mma_dk_rhs_layout: gl.constexpr = gl.DotOperandLayout(
                operand_index=1,
                parent=self.config.mma_dk_layout,
                k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
            )
            mma_dv_lhs_layout: gl.constexpr = gl.DotOperandLayout(
                operand_index=0,
                parent=self.config.mma_dv_layout,
                k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
            )
            mma_dv_rhs_layout: gl.constexpr = gl.DotOperandLayout(
                operand_index=1,
                parent=self.config.mma_dv_layout,
                k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
            )

            # TODO: Use a CTA-uniform predicate for copy and commit_group to skip the tail copy.

            # Compute S
            acc_S = gl.zeros(
                [self.config.TILE_N, self.config.TILE_M], gl.float32, self.config.mma_s_layout
            )
            acc_S = gemm(
                acc=acc_S,
                sA=sK,
                sB=sQ.permute((1, 0)),
                lhs_layout=mma_s_lhs_layout,
                rhs_layout=mma_s_rhs_layout,
            )

            # Apply mask to S
            acc_S = self.mask_sched.apply_mask(self.config, self.work, acc_S, m_block)

            # Create softmax scheduler
            softmax_sched = AttnSoftmaxScheduler.create(
                self.config, self.work, m_block=m_block, SWAP_AB=True
            )

            # Compute Plog2
            rLSE = sLSE.load(self.config.mma_s_col_layout)
            rPlog2 = softmax_sched.compute_plog2(acc_S, rLSE=rLSE)

            # Load next Q
            sQ_next, sLSE_next = self.q_pipeline.producer_acquire(iter + 1)
            pQ_next = self.ptrs_sched.make_q_predicate(
                self.config, self.work, next_m_block, is_last=is_next_last, mask=has_next
            )
            gQ_next = self.ptrs_sched.make_q_ptrs(self.config, self.work, next_m_block)
            async_load(
                sQ_next,
                gQ_next,
                mask=pQ_next,
            )

            # Load next LSE
            pLSE_next = self.ptrs_sched.make_lse_predicate(
                self.config, self.work, next_m_block, is_last=is_next_last, mask=has_next
            )
            gLSE_next = self.ptrs_sched.make_lse_ptrs(self.config, self.work, next_m_block)
            async_load(
                sLSE_next,
                gLSE_next,
                mask=pLSE_next,
            )

            # Commit next Q and LSE group
            self.q_pipeline.producer_commit()

            if not self.config.IS_SPARSE:
                is_skip: gl.constexpr = False
            else:
                # Determine skip condition
                is_skip = softmax_sched.prob_skip(rPlog2, PRED_SCOPE="cta")

            # Wait for dO and dPsum
            sdO, sdPsum = self.do_pipeline.consumer_wait(NUM_PENDING=1)

            if not is_skip:
                # Compute P
                rP = compute_p(rPlog2)

                # Compute dP
                acc_dP = gl.zeros(
                    [self.config.TILE_N, self.config.TILE_M], gl.float32, self.config.mma_dp_layout
                )
                acc_dP = gemm(
                    acc=acc_dP,
                    sA=sV,
                    sB=sdO.permute((1, 0)),
                    lhs_layout=mma_dp_lhs_layout,
                    rhs_layout=mma_dp_rhs_layout,
                )

                # Compute dS
                rdS = compute_ds(
                    gl.convert_layout(rP, self.config.mma_dp_layout),
                    acc_dP,
                    sdPsum.load(self.config.mma_dp_col_layout),
                )

                # Store P and dS
                sP, sdS = self.pds_pipeline.producer_acquire(iter)
                sP.store(rP.to(sQ.dtype))
                sdS.store(rdS.to(sQ.dtype))

                # Synchronize P and dS
                self.pds_pipeline.producer_commit()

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
                    sB=sQ,
                    lhs_layout=mma_dk_lhs_layout,
                    rhs_layout=mma_dk_rhs_layout,
                )

                # Compute dQ
                acc_dQ = gl.zeros(
                    [self.config.TILE_K, self.config.TILE_M], gl.float32, self.config.mma_dq_layout
                )
                acc_dQ = gemm(
                    acc=acc_dQ,
                    sA=sK.permute((1, 0)),
                    sB=sdS,
                    lhs_layout=mma_dq_lhs_layout,
                    rhs_layout=mma_dq_rhs_layout,
                )

                # Store dQ
                # TODO: fused make_ptrs and per-address_atomic_add to avoid spilling
                gdQaccum = self.ptrs_sched.make_dq_accum_ptrs(self.config, self.work, m_block)
                gl.atomic_add(gdQaccum, acc_dQ, sem="relaxed")

            # Load next dO
            sdO_next, sdPsum_next = self.do_pipeline.producer_acquire()
            pdO_next = self.ptrs_sched.make_do_predicate(
                self.config, self.work, next_m_block, is_last=is_next_last, mask=has_next
            )
            gdO_next = self.ptrs_sched.make_do_ptrs(self.config, self.work, next_m_block)
            async_load(
                sdO_next,
                gdO_next,
                mask=pdO_next,
            )

            # Load next dPsum
            pdPsum_next = self.ptrs_sched.make_dpsum_predicate(
                self.config, self.work, next_m_block, is_last=is_next_last, mask=has_next
            )
            gdPsum_next = self.ptrs_sched.make_dpsum_ptrs(self.config, self.work, next_m_block)
            async_load(
                sdPsum_next,
                gdPsum_next,
                mask=pdPsum_next,
            )

            # Commit next dO and dPsum group
            self.do_pipeline.producer_commit()

        return acc_dK, acc_dV

    @gluon.jit
    def epilogue(self, acc_dK, acc_dV):
        if not self.config.IS_SPLIT_QO and self.config.QHEAD_PER_KVHEAD == 1:
            # Reuse K/V for the dK/dV epilogue after all shared-memory reads.
            gl.barrier()
            sdK, sdV = self.kv_pipeline.get_tile()

        # Store dV
        if self.config.IS_SPLIT_QO or self.config.QHEAD_PER_KVHEAD > 1:
            rdV = acc_dV
        else:
            sdV.store(acc_dV.to(sdV.dtype))
            gl.barrier()
            rdV = sdV.load(self.config.copy_dv_layout)
        pdV = self.ptrs_sched.make_dv_predicate(self.config, self.work)
        gdV = self.ptrs_sched.make_dv_ptrs(self.config, self.work)
        if self.config.QHEAD_PER_KVHEAD > 1:
            gl.atomic_add(
                gdV,
                rdV,
                mask=pdV,
                sem="relaxed",
            )
        else:
            gl.store(gdV, rdV, mask=pdV)

        # Scale dK
        acc_dK = acc_dK * self.config.softmax_scale

        # Store dK
        if self.config.IS_SPLIT_QO or self.config.QHEAD_PER_KVHEAD > 1:
            rdK = acc_dK
        else:
            sdK.store(acc_dK.to(sdK.dtype))
            gl.barrier()
            rdK = sdK.load(self.config.copy_dk_layout)
        pdK = self.ptrs_sched.make_dk_predicate(self.config, self.work)
        gdK = self.ptrs_sched.make_dk_ptrs(self.config, self.work)
        if self.config.QHEAD_PER_KVHEAD > 1:
            gl.atomic_add(
                gdK,
                rdK,
                mask=pdK,
                sem="relaxed",
            )
        else:
            gl.store(gdK, rdK, mask=pdK)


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

    # Create config
    config = AttnBwdConfig.create(
        softmax_scale=softmax_scale,
        softmax_threshold=softmax_threshold,
        window_sizes=mWindowSizes,
        stride_wh=stride_wh,
        head_dim=head_dim,
        num_heads=num_heads,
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
        EVEN_M=EVEN_M,
        EVEN_N=EVEN_N,
        IS_CAUSAL=IS_CAUSAL,
        IS_LOCAL=IS_LOCAL,
        IS_SPARSE=IS_SPARSE,
        IS_SPLIT_QO=IS_SPLIT_QO,
        HAS_CU_SEQLENS_Q=HAS_CU_SEQLENS_Q,
        HAS_CU_SEQLENS_K=HAS_CU_SEQLENS_K,
        HAS_SEQUSED_Q=HAS_SEQUSED_Q,
        HAS_SEQUSED_K=HAS_SEQUSED_K,
    )

    # Create work
    work = config.get_work(IS_LPT=True)

    # Early exit if the n_block is outside the sequence
    if config.is_n_empty(work):
        return

    # Create pointer scheduler
    ptrs_sched = AttnBwdPointerScheduler.create(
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
    block_sched = AttnBwdBlockScheduler.create(config, work)

    # Early exit if no m_blocks to process
    if block_sched.is_m_empty():
        return

    # Create mask scheduler
    mask_sched = AttnMaskScheduler.create(config, work, block_sched, SWAP_AB=True)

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
        shape=[1, TILE_N, TILE_K],
        layout=sK_layout,
    )
    sV = gl.allocate_shared_memory(
        element_ty=mV.dtype.element_ty,
        shape=[1, TILE_N, TILE_K],
        layout=sV_layout,
    )
    sLSE = gl.allocate_shared_memory(
        element_ty=gl.float32,
        shape=[2, TILE_M],
        layout=sLSE_layout,
    )
    sdO = gl.allocate_shared_memory(
        element_ty=mdO.dtype.element_ty,
        shape=[1, TILE_M, TILE_K],
        layout=sdO_layout,
    )
    sdPsum = gl.allocate_shared_memory(
        element_ty=gl.float32,
        shape=[1, TILE_M],
        layout=sdPsum_layout,
    )
    sP = gl.allocate_shared_memory(
        element_ty=mQ.dtype.element_ty,
        shape=[1, TILE_N, TILE_M],
        layout=sP_layout,
    )
    sdS = gl.allocate_shared_memory(
        element_ty=mQ.dtype.element_ty,
        shape=[1, TILE_N, TILE_M],
        layout=sdS_layout,
    )

    # Initialize the load pipelines
    kv_pipeline = PipelineCpAsyncSM80.create((sK, sV))
    q_pipeline = PipelineCpAsyncSM80.create((sQ, sLSE))
    do_pipeline = PipelineCpAsyncSM80.create((sdO, sdPsum))

    # Initialize the MMA operand pipeline
    pds_pipeline = PipelineAsyncMmaSM80.create((sP, sdS))

    # Create kernel
    kernel = FlashAttentionBackwardSm80(
        config,
        work,
        block_sched,
        ptrs_sched,
        mask_sched,
        kv_pipeline,
        q_pipeline,
        do_pipeline,
        pds_pipeline,
    )

    # Prologue
    kernel.prologue()

    # Mainloop
    acc_dK, acc_dV = kernel.mainloop()

    # Epilogue
    kernel.epilogue(acc_dK, acc_dV)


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
