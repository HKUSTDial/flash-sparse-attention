# Copyright (c) 2026, Jingze Shi.
from typing import Optional, Tuple

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    fence_async_shared,
)

from flash_sparse_attn.ops.gluon.blackwell_helpers import (
    ClcScheduler,
    ClcState,
    NamedBarrier,
    gemm,
    gemm_ts,
    join_n,
    split_n,
    store_smem,
    store_tmem,
)
from flash_sparse_attn.ops.gluon.hopper_helpers import (
    make_tma_desc,
    async_load,
    tma_coords,
)
from flash_sparse_attn.ops.gluon.pipeline import (
    PipelineState,
    PipelineTmaFoldUmmaSM100,
    PipelineTmaStoreSM100,
    PipelineTmaUmmaSM100,
    PipelineTmaZeroSM100,
    PipelineUmmaAsyncSM100,
    PipelineUmmaSoftmaxSM100,
)
from flash_sparse_attn.ops.gluon.scheduler import (
    AttnBwdConfig,
    AttnBwdWork,
    AttnBwdBlockScheduler,
    AttnMaskScheduler,
    AttnSoftmaxScheduler,
)
from flash_sparse_attn.ops.gluon.softmax import compute_p, compute_ds
from flash_sparse_attn.ops.gluon.assert_inputs import assert_bwd_inputs
from flash_sparse_attn.ops.gluon.utils import (
    get_device_num_sms,
    window_sizes_heuristic,
    num_splits_heuristic,
    alloc_fn,
)
from flash_sparse_attn.ops.gluon.launch_grid import get_bwd_grid
from flash_sparse_attn.ops.gluon.kernel_repr import bwd_repr
from flash_sparse_attn.ops.gluon.flash_bwd_preprocess import (
    _flash_attn_bwd_preprocess,
)
from flash_sparse_attn.ops.gluon.flash_bwd_postprocess import (
    _flash_attn_bwd_postprocess,
)
from flash_sparse_attn.ops.gluon.flash_bwd_combine import _flash_attn_bwd_combine


@gluon.aggregate
class FlashAttentionBackwardSm100:
    config: AttnBwdConfig
    clc_sched: ClcScheduler
    skip_barrier: NamedBarrier
    kv_pipeline: PipelineTmaUmmaSM100
    qdo_pipeline: PipelineTmaUmmaSM100
    lse_pipeline: PipelineTmaFoldUmmaSM100
    dpsum_pipeline: PipelineTmaFoldUmmaSM100
    sp_pipeline: PipelineUmmaSoftmaxSM100
    dp_pipeline: PipelineUmmaSoftmaxSM100
    dq_pipeline: PipelineUmmaAsyncSM100
    dkv_pipeline: PipelineUmmaAsyncSM100
    reduce_pipeline: PipelineTmaStoreSM100
    epi_pipeline: PipelineTmaStoreSM100

    @gluon.jit
    def load(self, desc_Q, desc_K, desc_V, desc_LSE, desc_dO, desc_dPsum, desc_dK, desc_dV):
        clc_state = ClcState.create()
        pipeline_state = PipelineState.create()

        # Only direct, full-coverage dKV outputs skip host-side zero initialization.
        ZERO_EMPTY_DKDV: gl.constexpr = (
            not self.config.IS_SPLIT_QO
            and self.config.QHEAD_PER_KVHEAD == 1
            and not self.config.HAS_SEQUSED_Q
            and not self.config.HAS_SEQUSED_K
        )
        if ZERO_EMPTY_DKDV:
            zero_pipeline = PipelineTmaZeroSM100.create(self.kv_pipeline, READ_ONLY=False)

        while clc_state.is_valid_tile:
            # Create work
            work = self.config.get_work(clc_state.program_ids, IS_LPT=True)

            # Create block scheduler
            block_sched = AttnBwdBlockScheduler.create(self.config, work)

            if (not self.config.is_n_empty(work)) & (not block_sched.is_m_empty()):
                if ZERO_EMPTY_DKDV:
                    zero_pipeline = zero_pipeline.producer_drain()

                # Load K and V
                for k_stage in gl.static_range(self.config.K_STAGES):
                    (sK, sV), kv_ready = self.kv_pipeline.producer_acquire(pipeline_state, k_stage)
                    row = self.config.get_k_block(work, k_stage) * (
                        self.config.TILE_N // self.config.K_STAGES
                    )
                    k_coords = tma_coords(
                        desc_K,
                        work.batch_idx,
                        work.offset_k,
                        work.actual_seqlen_k,
                        row,
                        work.head_kv_idx,
                    )
                    async_load(sK, desc_K, k_coords, kv_ready)
                    async_load(sV, desc_V, k_coords, kv_ready)
                pipeline_state = pipeline_state.advance_tile()

                # Process m_block
                for iter in range(block_sched.num_m_blocks):
                    m_block = block_sched.get_m_block(iter)
                    row = m_block * self.config.TILE_M
                    q_coords = tma_coords(
                        desc_Q,
                        work.batch_idx,
                        work.offset_q,
                        work.actual_seqlen_q,
                        row,
                        work.head_idx,
                    )
                    stats_coords = tma_coords(
                        desc_LSE,
                        None if self.config.HAS_CU_SEQLENS_Q else work.batch_idx,
                        work.padded_offset_q,
                        None,
                        row,
                        work.head_idx,
                        HEAD_MAJOR=True,
                    )

                    # Load Q
                    (sQ,), q_ready = self.qdo_pipeline.producer_acquire(pipeline_state)
                    async_load(sQ, desc_Q, q_coords, q_ready)

                    # Load LSE
                    (sLSE,), lse_ready = self.lse_pipeline.producer_acquire(pipeline_state)
                    async_load(sLSE, desc_LSE, stats_coords, lse_ready)

                    # Load dO
                    (sdO,), do_ready = self.qdo_pipeline.producer_acquire(pipeline_state, OFFSET=1)
                    async_load(sdO, desc_dO, q_coords, do_ready)

                    # Load dPsum
                    (sdPsum,), dpsum_ready = self.dpsum_pipeline.producer_acquire(pipeline_state)
                    async_load(sdPsum, desc_dPsum, stats_coords, dpsum_ready)
                    pipeline_state = pipeline_state.advance()

            elif not self.config.is_n_empty(work):
                if ZERO_EMPTY_DKDV:
                    zero_pipeline = zero_pipeline.producer_acquire(pipeline_state)

                    # Store zero dK and zero dV
                    for k_stage in gl.static_range(self.config.K_STAGES):
                        row = self.config.get_k_block(work, k_stage) * (
                            self.config.TILE_N // self.config.K_STAGES
                        )
                        dk_coords = tma_coords(
                            desc_dK,
                            work.batch_idx,
                            work.offset_k,
                            work.actual_seqlen_k,
                            row,
                            work.head_kv_idx,
                        )
                        zero_pipeline.producer_commit(desc_dV, dk_coords)
                        zero_pipeline.producer_commit(desc_dK, dk_coords)

            # Claim the next work tile after issuing all TMA loads
            self.clc_sched.try_cancel(clc_state)
            clc_state = self.clc_sched.advance(clc_state)

        if ZERO_EMPTY_DKDV:
            zero_pipeline.producer_tail()

    @gluon.jit
    def fold_lse(self):
        clc_state = ClcState.create()
        pipeline_state = PipelineState.create()

        while clc_state.is_valid_tile:
            # Create work
            work = self.config.get_work(clc_state.program_ids, IS_LPT=True)

            # Create block scheduler
            block_sched = AttnBwdBlockScheduler.create(self.config, work)

            if (not self.config.is_n_empty(work)) & (not block_sched.is_m_empty()):
                for _ in range(block_sched.num_m_blocks):
                    rLSE, tile, ready = self.lse_pipeline.fold_acquire(pipeline_state)
                    x = -rLSE / self.config.softmax_scale_log2
                    self.lse_pipeline.fold_commit(tile, x, ready)
                    pipeline_state = pipeline_state.advance()
            clc_state = self.clc_sched.advance(clc_state)
        self.lse_pipeline.fold_tail(pipeline_state)

    @gluon.jit
    def fold_dpsum(self):
        clc_state = ClcState.create()
        pipeline_state = PipelineState.create()

        while clc_state.is_valid_tile:
            # Create work
            work = self.config.get_work(clc_state.program_ids, IS_LPT=True)

            # Create block scheduler
            block_sched = AttnBwdBlockScheduler.create(self.config, work)

            if (not self.config.is_n_empty(work)) & (not block_sched.is_m_empty()):
                for _ in range(block_sched.num_m_blocks):
                    rdPsum, tile, ready = self.dpsum_pipeline.fold_acquire(pipeline_state)
                    self.dpsum_pipeline.fold_commit(tile, -rdPsum, ready)
                    pipeline_state = pipeline_state.advance()
            clc_state = self.clc_sched.advance(clc_state)
        self.dpsum_pipeline.fold_tail(pipeline_state)

    @gluon.jit
    def mma_s(self, sK, sQ, pipeline_state: PipelineState, OFFSET: gl.constexpr = 0):
        # Compute S and fold in LSE
        tS, ready = self.sp_pipeline.producer_acquire()
        gemm(sK, sQ.permute((1, 0)), tS)
        (sOnes, sLSEFold), release = self.lse_pipeline.consumer_wait(pipeline_state, OFFSET=OFFSET)
        gemm(sOnes.permute((1, 0)), sLSEFold, tS, use_acc=True, mbarriers=(ready, release))

    @gluon.jit
    def mma_dp(self, sV, sdO, pipeline_state: PipelineState):
        # Compute dP and fold in dPsum
        tdP, ready = self.dp_pipeline.producer_acquire()
        gemm(sV, sdO.permute((1, 0)), tdP)
        (sOnes, sdPsumFold), release = self.dpsum_pipeline.consumer_wait(pipeline_state)
        gemm(sOnes.permute((1, 0)), sdPsumFold, tdP, use_acc=True, mbarriers=(ready, release))

    @gluon.jit
    def mma_dv(self, tP, sdO, tdV, use_acc, is_skip, do_release, K_STAGE: gl.constexpr):
        # Compute dV
        if not is_skip:
            gemm_ts(tP, sdO, tdV.index(K_STAGE), use_acc=use_acc, mbarriers=(do_release,))
        else:
            self.qdo_pipeline.consumer_release(do_release)

    @gluon.jit
    def mma_dk(self, tdS, sQ, tdK, use_acc, is_skip, q_release, K_STAGE: gl.constexpr):
        # Compute dK
        if not is_skip:
            gemm_ts(tdS, sQ, tdK.index(K_STAGE), use_acc=use_acc, mbarriers=(q_release,))
        else:
            self.qdo_pipeline.consumer_release(q_release)

    @gluon.jit
    def mma_dq(self, sdS, sK, tdQ, is_skip, dq_ready, dkv_ready, K_STAGE: gl.constexpr):
        # TODO: Use native descriptor rematerialization once supported upstream.
        # https://github.com/triton-lang/triton/issues/13387
        # Compute dQ
        if not is_skip:
            gemm(
                sdS.permute((1, 0)),
                sK,
                tdQ,
                use_acc=K_STAGE != 0,
                mbarriers=(dq_ready, dkv_ready),
            )
        else:
            self.dq_pipeline.producer_commit()
            self.dkv_pipeline.producer_commit()

    @gluon.jit
    def mma(self):
        clc_state = ClcState.create()
        pipeline_state = PipelineState.create()

        while clc_state.is_valid_tile:
            # Create work
            work = self.config.get_work(clc_state.program_ids, IS_LPT=True)

            # Create block scheduler
            block_sched = AttnBwdBlockScheduler.create(self.config, work)

            if (not self.config.is_n_empty(work)) & (not block_sched.is_m_empty()):
                # K and V stay resident until the dKV epilogue releases them.
                # TODO: Rematerialize K/V descriptors at each S/dP MMA to reduce register pressure
                # once supported upstream: https://github.com/triton-lang/triton/issues/13387
                (sK, sV), _ = self.kv_pipeline.consumer_wait(pipeline_state, 0)
                pipeline_state = pipeline_state.advance_tile()
                (tdK, tdV), dkv_ready = self.dkv_pipeline.producer_acquire()

                # Compute the first S
                (sQ,), q_release = self.qdo_pipeline.consumer_wait(pipeline_state)
                self.mma_s(sK, sQ, pipeline_state)

                # Process m_block
                for iter in range(block_sched.num_m_blocks):
                    # dQ aliases dP, so S can overlap the previous reduction
                    tdQ, dq_ready = self.dq_pipeline.producer_acquire(pipeline_state)
                    (sdO,), do_release = self.qdo_pipeline.consumer_wait(pipeline_state, OFFSET=1)
                    self.mma_dp(sV, sdO, pipeline_state)

                    is_skip = self.skip_barrier.reduce_and() if self.config.IS_SPARSE else False
                    (tP,) = self.sp_pipeline.consumer_wait_operands(pipeline_state)
                    use_acc = iter != 0
                    self.mma_dv(tP, sdO, tdV, use_acc, is_skip, do_release, 0)

                    # Issue dV before the next S overwrites P in TMEM
                    sQ_next, q_release_next = sQ, q_release
                    if iter + 1 < block_sched.num_m_blocks:
                        (sQ_next,), q_release_next = self.qdo_pipeline.consumer_wait(
                            pipeline_state, OFFSET=2
                        )
                        self.mma_s(sK, sQ_next, pipeline_state, OFFSET=1)

                    tdS, sdS = self.dp_pipeline.consumer_wait_operands(pipeline_state)
                    self.mma_dk(tdS, sQ, tdK, use_acc, is_skip, q_release, 0)
                    self.mma_dq(sdS, sK, tdQ, is_skip, dq_ready, dkv_ready, 0)
                    sQ, q_release = sQ_next, q_release_next
                    pipeline_state = pipeline_state.advance()

            clc_state = self.clc_sched.advance(clc_state)

    @gluon.jit
    def compute(self, desc_dK, desc_dV):
        clc_state = ClcState.create()
        pipeline_state = PipelineState.create()

        while clc_state.is_valid_tile:
            # Create work
            work = self.config.get_work(clc_state.program_ids, IS_LPT=True)

            # Create block scheduler
            block_sched = AttnBwdBlockScheduler.create(self.config, work)

            if (not self.config.is_n_empty(work)) & (not block_sched.is_m_empty()):
                pipeline_state = self.mainloop(work, block_sched, pipeline_state)
                self.epilogue(work, pipeline_state, desc_dK, desc_dV)
                pipeline_state = pipeline_state.advance_tile()
            clc_state = self.clc_sched.advance(clc_state)

    @gluon.jit
    def mainloop(
        self,
        work: AttnBwdWork,
        block_sched: AttnBwdBlockScheduler,
        pipeline_state: PipelineState,
    ):
        # Process m_block
        for iter in range(block_sched.num_m_blocks):
            m_block = block_sched.get_m_block(iter)

            # Create softmax scheduler
            softmax_sched = AttnSoftmaxScheduler.create(
                self.config, work, m_block=m_block, SWAP_AB=True
            )

            for k_stage in gl.static_range(self.config.K_STAGES):
                # Create mask scheduler
                mask_sched = AttnMaskScheduler.create(
                    self.config, work, block_sched, SWAP_AB=True, STAGE=k_stage
                )

                # Wait for S load it from TMEM
                tS = self.sp_pipeline.consumer_wait_acc(pipeline_state, OFFSET=k_stage)
                acc_S = tS.load(self.config.mma_s_layout)

                # Apply mask to S
                acc_S = mask_sched.apply_mask(self.config, work, acc_S, m_block)

                # Compute Plog2
                rPlog2 = softmax_sched.compute_plog2(acc_S)

                if self.config.IS_SPARSE:
                    # The first iteration initializes dK and dV even if all rows vote to skip
                    is_skip = self.skip_barrier.reduce_and(
                        (iter != 0) & softmax_sched.prob_skip(rPlog2, PRED_SCOPE="partition")
                    )
                else:
                    is_skip = False

                # Compute P by fragment
                rPlog2_split = split_n(rPlog2)
                rP_fragments = ()
                (tP,) = self.sp_pipeline.get_operands(k_stage)
                for i in gl.static_range(2):
                    if not is_skip:
                        # TODO: Compare exp2_mixed with gl.exp2 for P reconstruction,
                        # checking gradient accuracy, register spills and latency.
                        rP_i = compute_p(rPlog2_split[i])
                        if i == 0:
                            # All warps must finish reading S before P overwrites it
                            gl.barrier()
                        store_tmem(tP, rP_i, FRAGMENT_IDX=i)
                    else:
                        rP_i = gl.zeros_like(rPlog2_split[i])
                    rP_fragments += (rP_i,)
                self.sp_pipeline.producer_commit_operands()

                # Compute dS
                rP = join_n(rP_fragments)
                rP = gl.convert_layout(rP, self.config.mma_dp_layout, assert_trivial=True)
                # Wait for the previous dQ to finish reading sdS
                if iter > 0:
                    self.dkv_pipeline.consumer_wait(
                        pipeline_state,
                        OFFSET=-1,
                        deps=self.dp_pipeline.get_smem_deps(),
                    )
                tdP = self.dp_pipeline.consumer_wait_acc(pipeline_state, OFFSET=k_stage)
                tdS, sdS = self.dp_pipeline.get_operands(k_stage)
                if not is_skip:
                    acc_dP = tdP.load(self.config.mma_dp_layout)
                    rdS = compute_ds(rP, acc_dP)
                    rdS = rdS.to(tdS.dtype)
                    # All warps must finish reading dP before dS overwrites it
                    gl.barrier()
                    tdS.store(rdS)
                    sdS.store(rdS)
                    fence_async_shared()
                self.dp_pipeline.producer_commit_operands()

            pipeline_state = pipeline_state.advance()

        return pipeline_state

    @gluon.jit
    def epilogue(
        self,
        work: AttnBwdWork,
        pipeline_state: PipelineState,
        desc_dK,
        desc_dV,
    ):
        num_fragments: gl.constexpr = self.config.TILE_K // desc_dK.block_shape[-1]

        # Wait for the final dQ before reusing sdS and KV
        tdK, tdV = self.dkv_pipeline.consumer_wait(
            pipeline_state,
            OFFSET=-1,
            deps=self.dp_pipeline.get_smem_deps() + self.kv_pipeline.get_smem_deps(),
        )

        for k_stage in gl.static_range(self.config.K_STAGES):
            row = (
                self.config.get_k_block(work, k_stage) * self.config.TILE_N // self.config.K_STAGES
            )
            if self.config.IS_SPLIT_QO:
                dk_coords = tma_coords(
                    desc_dK,
                    None if self.config.HAS_CU_SEQLENS_K else work.batch_idx,
                    work.padded_offset_k,
                    None,
                    row,
                    work.head_kv_idx,
                    HEAD_MAJOR=True,
                    split_idx=work.split_idx,
                )
            else:
                dk_coords = tma_coords(
                    desc_dK,
                    work.batch_idx,
                    work.offset_k,
                    work.actual_seqlen_k,
                    row,
                    work.head_kv_idx,
                )

            # Store dV
            acc_dV = tdV.index(k_stage).load(self.config.mma_dv_layout)
            rdV = split_n(acc_dV, num_fragments)
            for i in gl.static_range(num_fragments):
                sdV = self.epi_pipeline.producer_acquire(i, STAGE=k_stage, TILE_IDX=0)
                store_smem(sdV, rdV[i])
                self.epi_pipeline.producer_commit(
                    sdV,
                    desc_dV,
                    dk_coords,
                    FRAGMENT_IDX=i,
                    ADD=self.config.QHEAD_PER_KVHEAD > 1,
                )

            # Store dK
            acc_dK = tdK.index(k_stage).load(self.config.mma_dk_layout)
            acc_dK = acc_dK * self.config.softmax_scale
            rdK = split_n(acc_dK, num_fragments)
            for i in gl.static_range(num_fragments):
                sdK = self.epi_pipeline.producer_acquire(i, STAGE=k_stage, TILE_IDX=1)
                store_smem(sdK, rdK[i])
                self.epi_pipeline.producer_commit(
                    sdK,
                    desc_dK,
                    dk_coords,
                    FRAGMENT_IDX=i,
                    ADD=self.config.QHEAD_PER_KVHEAD > 1,
                )

            self.epi_pipeline.producer_tail(k_stage)
            self.kv_pipeline.consumer_release_async(pipeline_state, k_stage)

    @gluon.jit
    def reduce(self, desc_dQ):
        clc_state = ClcState.create()
        pipeline_state = PipelineState.create()
        num_fragments: gl.constexpr = self.config.TILE_K // desc_dQ.block_shape[-1]

        while clc_state.is_valid_tile:
            # Create work
            work = self.config.get_work(clc_state.program_ids, IS_LPT=True)

            # Create block scheduler
            block_sched = AttnBwdBlockScheduler.create(self.config, work)

            if (not self.config.is_n_empty(work)) & (not block_sched.is_m_empty()):
                # Process m_block
                for iter in range(block_sched.num_m_blocks):
                    m_block = block_sched.get_m_block(iter)
                    dq_coords = tma_coords(
                        desc_dQ,
                        None if self.config.HAS_CU_SEQLENS_Q else work.batch_idx,
                        work.padded_offset_q,
                        None,
                        m_block * self.config.TILE_M,
                        work.head_idx,
                        HEAD_MAJOR=True,
                    )

                    # Load dQ from TMEM
                    is_skip = self.skip_barrier.reduce_and() if self.config.IS_SPARSE else False
                    tdQ = self.dq_pipeline.consumer_wait(pipeline_state)
                    if is_skip:
                        self.dq_pipeline.consumer_release()
                    else:
                        acc_dQ = tdQ.load(self.config.mma_dq_layout)

                        # Release the TMEM alias before waiting for either SMEM slot
                        self.dq_pipeline.consumer_release()

                        # Reduce dQ to GMEM
                        rdQ = split_n(acc_dQ, num_fragments)
                        for i in gl.static_range(num_fragments):
                            sdQ = self.reduce_pipeline.producer_acquire(i)
                            store_smem(sdQ, rdQ[i])
                            self.reduce_pipeline.producer_commit(
                                sdQ, desc_dQ, dq_coords, FRAGMENT_IDX=i, ADD=True
                            )
                    pipeline_state = pipeline_state.advance()

            clc_state = self.clc_sched.advance(clc_state)

        # Drain outstanding reductions across all work tiles
        self.reduce_pipeline.producer_tail()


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
def _bwd_sm100_kernel(
    desc_Q,
    desc_K,
    desc_V,
    desc_LSE,
    desc_dO,
    desc_dPsum,
    desc_dQ,
    desc_dK,
    desc_dV,
    mWindowSizes,
    mCuSeqlensQ,
    mCuSeqlensK,
    mSeqUsedQ,
    mSeqUsedK,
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
    K_STAGES: gl.constexpr,
    TILE_M: gl.constexpr,
    TILE_N: gl.constexpr,
    TILE_K: gl.constexpr,
    warp_size: gl.constexpr,
    num_warps: gl.constexpr,
):
    CTA_GROUP_SIZE: gl.constexpr = gl.num_ctas()
    USE_2CTA_INSTRS: gl.constexpr = CTA_GROUP_SIZE == 2
    gl.static_assert(CTA_GROUP_SIZE == 1 and not USE_2CTA_INSTRS)
    gl.static_assert(TILE_M == 128 and TILE_N == 128 and K_STAGES == 1)
    gl.static_assert(TILE_K == 64 or TILE_K == 128)

    SMEM_BUDGET: gl.constexpr = 226 * 1024
    kv_bytes: gl.constexpr = K_STAGES * (desc_K.nbytes_per_cta + desc_V.nbytes_per_cta)
    stats_bytes: gl.constexpr = desc_LSE.nbytes_per_cta + desc_dPsum.nbytes_per_cta
    fold_bytes: gl.constexpr = (
        (desc_K.block_shape[-3] + desc_LSE.block_shape[-1] + desc_dPsum.block_shape[-1]) * 16 * 2
    )
    ds_bytes: gl.constexpr = (
        desc_K.block_shape[-3] * desc_Q.block_shape[-3] * desc_Q.dtype.primitive_bitwidth // 8
    )
    qo_capacity: gl.constexpr = (
        SMEM_BUDGET - kv_bytes - ds_bytes - 2 * desc_dQ.nbytes_per_cta - stats_bytes - fold_bytes
    ) // desc_Q.nbytes_per_cta
    QO_STAGES: gl.constexpr = min(2, (qo_capacity + 1) // 2)
    QO_SLOTS: gl.constexpr = QO_STAGES * 2 - 1

    # Shared memory layouts
    sKV_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [desc_K.block_shape[-3], desc_K.block_shape[-1]],
        desc_K.dtype,
    )
    sQdO_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [desc_Q.block_shape[-3], desc_Q.block_shape[-1]],
        desc_Q.dtype,
    )
    sdQ_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [desc_dQ.block_shape[-2], desc_dQ.block_shape[-1]],
        desc_dQ.dtype,
    )
    sdKdV_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [desc_K.block_shape[-3], desc_dK.block_shape[-1]],
        desc_dK.dtype,
    )
    sdS_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [desc_K.block_shape[-3], desc_Q.block_shape[-3]],
        desc_Q.dtype,
    )
    sLSE_layout: gl.constexpr = gl.NVMMASharedLayout(0, 32, rank=1)
    sdPsum_layout: gl.constexpr = gl.NVMMASharedLayout(0, 32, rank=1)
    fold_layout: gl.constexpr = gl.NVMMASharedLayout(128, 16)

    # Tensor memory layouts
    tS_layout: gl.constexpr = TensorMemoryLayout(
        (desc_K.block_shape[-3], desc_Q.block_shape[-3]), col_stride=1
    )
    tdKdV_layout: gl.constexpr = TensorMemoryLayout(
        (desc_K.block_shape[-3], desc_K.block_shape[-1]), col_stride=1
    )

    # Allocate shared memory
    # TODO: Use independent allocations for both head dims once Gluon supports
    # placing UMMA operands and LSU/TMA buffers in separate SMEM partitions.
    # https://github.com/triton-lang/triton/issues/13398
    if gl.constexpr(TILE_K == 128):
        sK = gl.allocate_shared_memory(
            desc_K.dtype, [K_STAGES, desc_K.block_shape[-3], desc_K.block_shape[-1]], sKV_layout
        )
        sV = gl.allocate_shared_memory(
            desc_V.dtype, [K_STAGES, desc_V.block_shape[-3], desc_V.block_shape[-1]], sKV_layout
        )
        sQdO = gl.allocate_shared_memory(
            desc_Q.dtype, [QO_SLOTS, desc_Q.block_shape[-3], desc_Q.block_shape[-1]], sQdO_layout
        )
        sdS = gl.allocate_shared_memory(
            desc_Q.dtype, [K_STAGES, desc_K.block_shape[-3], desc_Q.block_shape[-3]], sdS_layout
        )
    else:
        # Place dS at offset 64 KiB, separating the Q/dO ring from resident K/V.
        smem = gl.allocate_shared_memory(
            desc_Q.dtype, [8, desc_Q.block_shape[-3], desc_Q.block_shape[-1]], sQdO_layout
        )
        sQdO = smem.slice(0, QO_SLOTS)
        sdS = smem.slice(4, 2).reinterpret(
            shape=[1, desc_K.block_shape[-3], desc_Q.block_shape[-3]], layout=sdS_layout
        )
        sK = smem.slice(6, 1)
        sV = smem.slice(7, 1)
    sLSE = gl.allocate_shared_memory(desc_LSE.dtype, [1, desc_LSE.block_shape[-1]], sLSE_layout)
    sdPsum = gl.allocate_shared_memory(
        desc_dPsum.dtype, [1, desc_dPsum.block_shape[-1]], sdPsum_layout
    )
    sdQ = gl.allocate_shared_memory(
        desc_dQ.dtype, [2, desc_dQ.block_shape[-2], desc_dQ.block_shape[-1]], sdQ_layout
    )
    sdK = sK.reinterpret(
        desc_dK.dtype, [K_STAGES, desc_K.block_shape[-3], desc_dK.block_shape[-1]], sdKdV_layout
    )
    sdV = sV.reinterpret(
        desc_dV.dtype, [K_STAGES, desc_V.block_shape[-3], desc_dV.block_shape[-1]], sdKdV_layout
    )

    sOnes = gl.allocate_shared_memory(gl.bfloat16, [1, 16, desc_K.block_shape[-3]], fold_layout)
    sLSEFold = gl.allocate_shared_memory(
        gl.bfloat16, [1, 16, desc_LSE.block_shape[-1]], fold_layout
    )
    sdPsumFold = gl.allocate_shared_memory(
        gl.bfloat16, [1, 16, desc_dPsum.block_shape[-1]], fold_layout
    )

    # Allocate tensor memory
    tS = allocate_tensor_memory(
        gl.float32, [desc_K.block_shape[-3], desc_Q.block_shape[-3]], tS_layout
    )
    tdP = allocate_tensor_memory(
        gl.float32, [desc_V.block_shape[-3], desc_dO.block_shape[-3]], tS_layout
    )
    tdK = allocate_tensor_memory(
        gl.float32, [K_STAGES, desc_K.block_shape[-3], desc_K.block_shape[-1]], tdKdV_layout
    )
    tdV = allocate_tensor_memory(
        gl.float32, [K_STAGES, desc_V.block_shape[-3], desc_V.block_shape[-1]], tdKdV_layout
    )
    # Reuse S and dP once all compute warps have loaded them
    tP = tS.reinterpret(
        desc_dO.dtype, [desc_K.block_shape[-3], 2 * desc_Q.block_shape[-3]], tS_layout
    ).slice(0, desc_Q.block_shape[-3])
    tdS = tdP.reinterpret(
        desc_Q.dtype, [desc_K.block_shape[-3], 2 * desc_Q.block_shape[-3]], tS_layout
    ).slice(0, desc_Q.block_shape[-3])
    # dQ reuses dP after dK has consumed dS
    tdQ = tdP.slice(0, desc_Q.block_shape[-1])

    # MMA register layouts
    # Each compute warp owns 32 columns in each half of S/dP (LDTM.x32, STTM.x16)
    mma_s_layout: gl.constexpr = tS.get_reg_layout(num_warps=8, instr_variant="32x32b_splitn")
    mma_dp_layout: gl.constexpr = tdP.get_reg_layout(num_warps=8, instr_variant="32x32b_splitn")
    mma_dq_layout: gl.constexpr = tdQ.get_reg_layout(num_warps=4, instr_variant="32x32b_splitn")
    mma_dk_layout: gl.constexpr = tdK.index(0).get_reg_layout(
        num_warps=8, instr_variant="32x32b_splitn"
    )
    mma_dv_layout: gl.constexpr = tdV.index(0).get_reg_layout(
        num_warps=8, instr_variant="32x32b_splitn"
    )

    # Initialize pipelines
    kv_pipeline = PipelineTmaUmmaSM100.create((sK, sV), USE_TILE_EPOCH=True)
    qdo_pipeline = PipelineTmaUmmaSM100.create((sQdO,), STRIDE=2)
    lse_pipeline = PipelineTmaFoldUmmaSM100.create((sLSE,), (sLSEFold,), sOnes, INIT_ONES=True)
    dpsum_pipeline = PipelineTmaFoldUmmaSM100.create((sdPsum,), (sdPsumFold,), sOnes)
    sp_pipeline = PipelineUmmaSoftmaxSM100.create(tS, (tP,), STRIDE=K_STAGES)
    dp_pipeline = PipelineUmmaSoftmaxSM100.create(tdP, (tdS, sdS), STRIDE=K_STAGES)
    dq_pipeline = PipelineUmmaAsyncSM100.create(tdQ, HAS_RELEASE=True)
    dkv_pipeline = PipelineUmmaAsyncSM100.create((tdK, tdV))
    reduce_pipeline = PipelineTmaStoreSM100.create((sdQ,))
    epi_pipeline = PipelineTmaStoreSM100.create((sdV, sdK), SYNC_THREADS=True)

    # Create the CLC scheduler
    # All partitions consume the CLC response, but only the load warp claims work.
    clc_sched = ClcScheduler.create()
    clc_sched.init(NUM_CONSUMERS=6)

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
        mma_s_layout=mma_s_layout,
        mma_dp_layout=mma_dp_layout,
        mma_dq_layout=mma_dq_layout,
        mma_dk_layout=mma_dk_layout,
        mma_dv_layout=mma_dv_layout,
        QHEAD_PER_KVHEAD=QHEAD_PER_KVHEAD,
        NUM_SPLITS=NUM_SPLITS,
        K_STAGES=K_STAGES,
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

    # Compute warps decide whether to skip
    skip_barrier = NamedBarrier(14, (8 + 1 + 4) * 32)

    # Create kernel
    kernel = FlashAttentionBackwardSm100(
        config,
        clc_sched,
        skip_barrier,
        kv_pipeline,
        qdo_pipeline,
        lse_pipeline,
        dpsum_pipeline,
        sp_pipeline,
        dp_pipeline,
        dq_pipeline,
        dkv_pipeline,
        reduce_pipeline,
        epi_pipeline,
    )

    # Launch warp-specialized kernel
    # Keep compute in the default partition. The last two warps fold LSE and dPsum.
    # TODO: Reduce D128 register spills, especially for sparse local attention.
    # TODO: Pass bound methods directly to gl.warp_specialize once supported upstream.
    # https://github.com/triton-lang/triton/issues/13395
    gl.warp_specialize(
        [
            (FlashAttentionBackwardSm100.compute, (kernel, desc_dK, desc_dV)),
            (FlashAttentionBackwardSm100.reduce, (kernel, desc_dQ)),
            (FlashAttentionBackwardSm100.mma, (kernel,)),
            (
                FlashAttentionBackwardSm100.load,
                (kernel, desc_Q, desc_K, desc_V, desc_LSE, desc_dO, desc_dPsum, desc_dK, desc_dV),
            ),
            (FlashAttentionBackwardSm100.fold_lse, (kernel,)),
            (FlashAttentionBackwardSm100.fold_dpsum, (kernel,)),
        ],
        [4, 1, 1, 1, 1],
        [136 if TILE_K == 128 else 88, 40, 40, 40, 40],
    )

    # Invalidate barriers
    kv_pipeline.invalidate()
    qdo_pipeline.invalidate()
    lse_pipeline.invalidate()
    dpsum_pipeline.invalidate()
    sp_pipeline.invalidate()
    dp_pipeline.invalidate()
    dq_pipeline.invalidate()
    dkv_pipeline.invalidate()
    clc_sched.invalidate()


def _flash_attn_backward_sm100(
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
    TILE_M = tile_m if tile_m is not None else 128
    TILE_K = max(triton.next_power_of_2(head_dim), 32)
    TILE_N = tile_n if tile_n is not None else 128
    K_STAGES = 1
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
    elif not is_split_qo and seqused_k is None:
        dk = torch.empty_like(k, dtype=dout.dtype)
        dv = torch.empty_like(v, dtype=dout.dtype)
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

    # Setup TMA block shapes
    q_block_shape = [1, TILE_M, 1, TILE_K]
    k_block_shape = (
        [1, 1, TILE_N // K_STAGES, 1, TILE_K]
        if seqused_k is not None
        else [1, TILE_N // K_STAGES, 1, TILE_K]
    )
    v_block_shape = (
        [1, 1, TILE_N // K_STAGES, 1, TILE_K]
        if seqused_k is not None
        else [1, TILE_N // K_STAGES, 1, TILE_K]
    )
    lse_block_shape = [1, 1, TILE_M]
    do_block_shape = [1, TILE_M, 1, TILE_K]
    dpsum_block_shape = [1, 1, TILE_M]
    dq_block_shape = [1, 1, TILE_M, 16 if TILE_K == 128 else 32]
    dk_block_shape = (
        [1, 1, 1, TILE_N // K_STAGES, TILE_K * k.element_size() // dk_partial.element_size()]
        if is_split_qo
        else [1, TILE_N // K_STAGES, 1, TILE_K * k.element_size() // dk.element_size()]
    )
    dv_block_shape = (
        [1, 1, 1, TILE_N // K_STAGES, TILE_K * v.element_size() // dv_partial.element_size()]
        if is_split_qo
        else [1, TILE_N // K_STAGES, 1, TILE_K * v.element_size() // dv.element_size()]
    )

    # Setup TMA descriptors
    desc_q = make_tma_desc(q, q_block_shape)
    desc_k = make_tma_desc(
        k.flatten(0, 1) if seqused_k is not None else k,
        k_block_shape,
        ragged=seqused_k is not None,
    )
    desc_v = make_tma_desc(
        v.flatten(0, 1) if seqused_k is not None else v,
        v_block_shape,
        ragged=seqused_k is not None,
    )
    desc_lse = make_tma_desc(lse_log2, lse_block_shape)
    desc_do = make_tma_desc(dout, do_block_shape)
    desc_dpsum = make_tma_desc(dpsum, dpsum_block_shape)
    desc_dq = make_tma_desc(dq_accum, dq_block_shape)
    desc_dk = make_tma_desc(dk_partial if is_split_qo else dk, dk_block_shape)
    desc_dv = make_tma_desc(dv_partial if is_split_qo else dv, dv_block_shape)
    triton.set_allocator(alloc_fn)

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
    _bwd_sm100_kernel[grid](
        desc_q,
        desc_k,
        desc_v,
        desc_lse,
        desc_do,
        desc_dpsum,
        desc_dq,
        desc_dk,
        desc_dv,
        window_sizes,
        None,  # cu_seqlens_q
        None,  # cu_seqlens_k
        None,  # seqused_q
        seqused_k,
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
        K_STAGES=K_STAGES,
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


def _flash_attn_varlen_backward_sm100(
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
    TILE_M = tile_m if tile_m is not None else 128
    TILE_K = max(triton.next_power_of_2(head_dim), 32)
    K_STAGES = 1
    TILE_N = tile_n if tile_n is not None else 128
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
    elif not is_split_qo and seqused_q is None and seqused_k is None:
        dk = torch.empty_like(k, dtype=dout.dtype)
        dv = torch.empty_like(v, dtype=dout.dtype)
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

    # Setup TMA block shapes
    q_block_shape = [1, 1, TILE_M, 1, TILE_K]
    k_block_shape = [1, 1, TILE_N // K_STAGES, 1, TILE_K]
    v_block_shape = [1, 1, TILE_N // K_STAGES, 1, TILE_K]
    lse_block_shape = [1, TILE_M]
    do_block_shape = [1, 1, TILE_M, 1, TILE_K]
    dpsum_block_shape = [1, TILE_M]
    dq_block_shape = [1, TILE_M, 16 if TILE_K == 128 else 32]
    dk_block_shape = (
        [1, 1, TILE_N // K_STAGES, TILE_K * k.element_size() // dk_partial.element_size()]
        if is_split_qo
        else [1, 1, TILE_N // K_STAGES, 1, TILE_K * k.element_size() // dk.element_size()]
    )
    dv_block_shape = (
        [1, 1, TILE_N // K_STAGES, TILE_K * v.element_size() // dv_partial.element_size()]
        if is_split_qo
        else [1, 1, TILE_N // K_STAGES, 1, TILE_K * v.element_size() // dv.element_size()]
    )

    # Setup TMA descriptors
    desc_q = make_tma_desc(q, q_block_shape, ragged=True)
    desc_k = make_tma_desc(k, k_block_shape, ragged=True)
    desc_v = make_tma_desc(v, v_block_shape, ragged=True)
    desc_lse = make_tma_desc(lse_log2, lse_block_shape)
    desc_do = make_tma_desc(dout, do_block_shape, ragged=True)
    desc_dpsum = make_tma_desc(dpsum, dpsum_block_shape)
    desc_dq = make_tma_desc(dq_accum, dq_block_shape)
    desc_dk = make_tma_desc(
        dk_partial if is_split_qo else dk, dk_block_shape, ragged=not is_split_qo
    )
    desc_dv = make_tma_desc(
        dv_partial if is_split_qo else dv, dv_block_shape, ragged=not is_split_qo
    )
    triton.set_allocator(alloc_fn)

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
    _bwd_sm100_kernel[grid](
        desc_q,
        desc_k,
        desc_v,
        desc_lse,
        desc_do,
        desc_dpsum,
        desc_dq,
        desc_dk,
        desc_dv,
        window_sizes,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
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
        K_STAGES=K_STAGES,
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
