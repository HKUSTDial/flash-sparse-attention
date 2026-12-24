# Copyright (c) 2026, Jingze Shi.
from typing import Optional, Tuple

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    fma2,
)

from flash_sparse_attn.ops.gluon.pipeline import (
    PipelineAsyncTmaSM100,
    PipelineSoftmaxCorrectionSM100,
    PipelineSoftmaxUmmaSM100,
    PipelineState,
    PipelineTmaUmmaSM100,
    PipelineTmaZeroSM100,
    PipelineUmmaAsyncSM100,
)
from flash_sparse_attn.ops.gluon.hopper_helpers import (
    make_tma_desc,
    async_load,
    tma_coords,
)
from flash_sparse_attn.ops.gluon.blackwell_helpers import (
    ClcScheduler,
    ClcState,
    gemm,
    gemm_ts,
    fragment_operand,
    load_tmem,
    split_n,
    store_smem,
    store_tmem,
    warp_sync,
)
from flash_sparse_attn.ops.gluon.scheduler import (
    AttnFwdConfig,
    AttnFwdWork,
    AttnFwdBlockScheduler,
    AttnFwdPointerScheduler,
    AttnMaskScheduler,
    AttnSoftmaxScheduler,
)
from flash_sparse_attn.ops.gluon.softmax import compute_p, accumulate_row_sum, rescale_o

from flash_sparse_attn.ops.gluon.assert_inputs import assert_fwd_inputs
from flash_sparse_attn.ops.gluon.utils import (
    get_device_num_sms,
    window_sizes_heuristic,
    num_splits_heuristic,
    alloc_fn,
)
from flash_sparse_attn.ops.gluon.launch_grid import get_fwd_grid
from flash_sparse_attn.ops.gluon.kernel_repr import fwd_repr
from flash_sparse_attn.ops.gluon.flash_fwd_combine import _flash_attn_fwd_combine


@gluon.aggregate
class FlashAttentionForwardSm100:
    config: AttnFwdConfig
    clc_sched: ClcScheduler
    ptrs_sched: AttnFwdPointerScheduler
    q_pipeline: PipelineTmaUmmaSM100
    kv_pipeline: PipelineTmaUmmaSM100
    s_pipeline: PipelineUmmaAsyncSM100
    p_pipeline: PipelineSoftmaxUmmaSM100
    o_pipeline: PipelineUmmaAsyncSM100
    stats_pipeline: PipelineSoftmaxCorrectionSM100
    epi_pipeline: PipelineAsyncTmaSM100

    @gluon.jit
    def load(self, desc_Q, desc_K, desc_V, desc_O):
        clc_state = ClcState.create()
        pipeline_state = PipelineState.create()
        zero_pipeline = PipelineTmaZeroSM100.create(self.q_pipeline)

        while clc_state.is_valid_tile:
            # Create work
            work = self.config.get_work(clc_state.program_ids, IS_LPT=True)

            # Create block scheduler
            block_sched = AttnFwdBlockScheduler.create(self.config, work)

            if (not self.config.is_m_empty(work)) & (not block_sched.is_n_empty()):
                zero_pipeline = zero_pipeline.producer_drain()

                # Load Q
                for q_stage in gl.static_range(self.config.Q_STAGES):
                    (sQ,), q_ready = self.q_pipeline.producer_acquire(pipeline_state, q_stage)
                    row = self.config.get_q_block(work, q_stage) * (
                        self.config.TILE_M // self.config.Q_STAGES
                    )
                    group_idx = row % self.config.QHEAD_PER_KVHEAD_PACKGQA
                    q_coords = tma_coords(
                        desc_Q,
                        work.batch_idx,
                        work.offset_q,
                        work.actual_seqlen_q,
                        row // self.config.QHEAD_PER_KVHEAD_PACKGQA,
                        work.head_idx * self.config.QHEAD_PER_KVHEAD_PACKGQA + group_idx
                        if self.config.HAS_CU_SEQLENS_Q
                        else work.head_idx,
                        group_idx=group_idx
                        if self.config.PACK_GQA and not self.config.HAS_CU_SEQLENS_Q
                        else None,
                    )
                    async_load(sQ, desc_Q, q_coords, q_ready)
                pipeline_state = pipeline_state.advance_tile()

                # Process n_block
                for iter in range(block_sched.num_n_blocks):
                    n_block = block_sched.get_n_block(iter)
                    row = n_block * self.config.TILE_N
                    k_coords = tma_coords(
                        desc_K,
                        work.batch_idx,
                        work.offset_k,
                        work.actual_seqlen_k,
                        row,
                        work.head_kv_idx,
                    )

                    # Load K
                    (sK,), k_ready = self.kv_pipeline.producer_acquire(pipeline_state)
                    async_load(sK, desc_K, k_coords, k_ready)

                    # Load V
                    (sV,), v_ready = self.kv_pipeline.producer_acquire(pipeline_state, OFFSET=1)
                    async_load(sV, desc_V, k_coords, v_ready)
                    pipeline_state = pipeline_state.advance()

            elif not self.config.is_m_empty(work):
                zero_pipeline = zero_pipeline.producer_acquire(pipeline_state)

                # Store -infinity LSE and zero O
                batch_idx = work.batch_idx
                head_idx = work.head_idx
                if self.config.IS_SPLIT_KV:
                    if self.config.HAS_CU_SEQLENS_Q:
                        head_idx += work.split_idx * self.config.num_heads
                    else:
                        batch_idx += work.split_idx * (desc_O.shape[0] // self.config.NUM_SPLITS)
                for q_stage in gl.static_range(self.config.Q_STAGES):
                    row = self.config.get_q_block(work, q_stage) * (
                        self.config.TILE_M // self.config.Q_STAGES
                    )
                    group_idx = row % self.config.QHEAD_PER_KVHEAD_PACKGQA
                    o_coords = tma_coords(
                        desc_O,
                        batch_idx,
                        work.offset_q,
                        work.actual_seqlen_q,
                        row // self.config.QHEAD_PER_KVHEAD_PACKGQA,
                        head_idx * self.config.QHEAD_PER_KVHEAD_PACKGQA + group_idx
                        if self.config.HAS_CU_SEQLENS_Q
                        else head_idx,
                        group_idx=group_idx
                        if self.config.PACK_GQA and not self.config.HAS_CU_SEQLENS_Q
                        else None,
                    )
                    pLSE = self.ptrs_sched.make_lse_predicate(self.config, work, Q_STAGE=q_stage)
                    gLSE = self.ptrs_sched.make_lse_ptrs(self.config, work, Q_STAGE=q_stage)
                    gl.store(gLSE, float("-inf"), mask=pLSE)
                    zero_pipeline.producer_commit(desc_O, o_coords)

            # Claim the next work tile after issuing all TMA loads
            self.clc_sched.try_cancel(clc_state)
            clc_state = self.clc_sched.advance(clc_state)

        zero_pipeline.producer_tail()

    @gluon.jit
    def mma_qk(self, sQ, sK, k_release, Q_STAGE: gl.constexpr):
        # Compute S
        tS, ready = self.s_pipeline.producer_acquire(STAGE=Q_STAGE)
        gemm(
            sQ,
            sK.permute((1, 0)),
            tS,
            mbarriers=(k_release, ready) if k_release is not None else (ready,),
        )

    @gluon.jit
    def mma_pv(self, sV, v_release, pipeline_state: PipelineState, use_acc, Q_STAGE: gl.constexpr):
        # Wait for O
        tO = self.o_pipeline.get_tile(Q_STAGE)

        # Wait for first P
        tP, is_skip = self.p_pipeline.consumer_wait_first(pipeline_state, Q_STAGE, tO)

        if not is_skip:
            # Compute O
            # Waiting for the last P fragment just before its K step
            gemm_ts(
                tP,
                sV,
                tO,
                use_acc=use_acc,
                K_STEPS=self.p_pipeline.K_STEPS,
                hook_fn=PipelineSoftmaxUmmaSM100.consumer_wait_last,
                hook_args=(self.p_pipeline, pipeline_state, Q_STAGE),
            )
        else:
            # Wait for the last P fragments even on skip to keep both barrier phases in sync
            self.p_pipeline.consumer_wait_last(pipeline_state, Q_STAGE)

        # Only the last Q stage releases V
        if v_release is not None:
            self.kv_pipeline.consumer_release(v_release)

    @gluon.jit
    def mma(self):
        clc_state = ClcState.create()
        pipeline_state = PipelineState.create()

        while clc_state.is_valid_tile:
            # Create work
            work = self.config.get_work(clc_state.program_ids, IS_LPT=True)

            # Create block scheduler
            block_sched = AttnFwdBlockScheduler.create(self.config, work)

            if (not self.config.is_m_empty(work)) & (not block_sched.is_n_empty()):
                # Compute first S for both Q stages
                (sQ0,), q0_release = self.q_pipeline.consumer_wait(pipeline_state, 0)
                (sK,), k_releases = self.kv_pipeline.consumer_wait(
                    pipeline_state,
                    NUM_CONSUMERS=self.config.Q_STAGES,
                )
                self.mma_qk(sQ0, sK, k_releases[0], 0)
                (sQ1,), q1_release = self.q_pipeline.consumer_wait(pipeline_state, 1)
                self.mma_qk(sQ1, sK, k_releases[1], 1)

                # Process n_block
                for iter in range(block_sched.num_n_blocks - 1):
                    (sV,), v_releases = self.kv_pipeline.consumer_wait(
                        pipeline_state,
                        OFFSET=1,
                        NUM_CONSUMERS=self.config.Q_STAGES,
                    )
                    self.mma_pv(sV, v_releases[0], pipeline_state, iter != 0, 0)
                    (sK,), k_releases = self.kv_pipeline.consumer_wait(
                        pipeline_state,
                        OFFSET=2,
                        NUM_CONSUMERS=self.config.Q_STAGES,
                    )
                    self.mma_qk(sQ0, sK, k_releases[0], 0)
                    self.mma_pv(sV, v_releases[1], pipeline_state, iter != 0, 1)
                    self.mma_qk(sQ1, sK, k_releases[1], 1)
                    pipeline_state = pipeline_state.advance()

                # Release Q after the last QK
                self.q_pipeline.consumer_release(q0_release)
                self.q_pipeline.consumer_release(q1_release)

                # Compute the final PV and signal O for each Q stage
                iter = block_sched.num_n_blocks - 1
                (sV,), v_releases = self.kv_pipeline.consumer_wait(
                    pipeline_state,
                    OFFSET=1,
                    NUM_CONSUMERS=self.config.Q_STAGES,
                )
                self.mma_pv(sV, v_releases[0], pipeline_state, iter != 0, 0)
                self.o_pipeline.producer_commit(0)
                self.mma_pv(sV, v_releases[1], pipeline_state, iter != 0, 1)
                self.o_pipeline.producer_commit(1)

                pipeline_state = pipeline_state.advance()
                pipeline_state = pipeline_state.advance_tile()
            clc_state = self.clc_sched.advance(clc_state)

    @gluon.jit
    def compute(self, Q_STAGE: gl.constexpr):
        clc_state = ClcState.create()
        pipeline_state = PipelineState.create()

        while clc_state.is_valid_tile:
            # Create work
            work = self.config.get_work(clc_state.program_ids, IS_LPT=True)

            # Create block scheduler
            block_sched = AttnFwdBlockScheduler.create(self.config, work)

            if (not self.config.is_m_empty(work)) & (not block_sched.is_n_empty()):
                pipeline_state = self.mainloop(work, block_sched, pipeline_state, Q_STAGE)
            clc_state = self.clc_sched.advance(clc_state)

    @gluon.jit
    def mainloop(
        self,
        work: AttnFwdWork,
        block_sched: AttnFwdBlockScheduler,
        pipeline_state: PipelineState,
        Q_STAGE: gl.constexpr,
    ):
        # Create mask scheduler
        mask_sched = AttnMaskScheduler.create(self.config, work, block_sched, STAGE=Q_STAGE)

        # Create softmax scheduler
        softmax_sched = AttnSoftmaxScheduler.create(
            self.config, work, block_sched.num_n_blocks, Q_STAGE=Q_STAGE
        )

        # Initialize accumulators
        row_max = gl.full(
            [self.config.TILE_M // self.config.Q_STAGES],
            float("-inf"),
            gl.float32,
            self.config.mma_s_row_layout,
        )
        row_sum = gl.zeros(
            [self.config.TILE_M // self.config.Q_STAGES],
            gl.float32,
            self.config.mma_s_row_layout,
        )

        sRowSum, sRowMax = self.stats_pipeline.producer_acquire(pipeline_state, Q_STAGE)

        # Process n_block
        for iter in range(block_sched.num_n_blocks):
            n_block = block_sched.get_n_block(iter)
            is_first = iter == 0

            # Wait for S and load it from TMEM
            tO = self.o_pipeline.get_tile(Q_STAGE)
            tS = self.s_pipeline.consumer_wait(pipeline_state, Q_STAGE, deps=(tO,))
            acc_S = tS.load(self.config.mma_s_layout)

            # Apply mask to S
            acc_S = mask_sched.apply_mask(self.config, work, acc_S, n_block)

            row_max_curr = gl.max(acc_S, axis=1)
            if self.config.IS_SPARSE:
                # Determine the skip condition for each row
                row_predicates = softmax_sched.score_skip(row_max_curr, row_max, row_sum)

            # Update the running row maximum and rescale factor
            row_max_new, safe_max, row_scale = softmax_sched.update_row_scale(
                row_max,
                row_max_curr,
                RESCALE_THRESHOLD=8.0,
            )
            if self.config.IS_SPARSE:
                # Reduce PV (bit 0) and O rescale (bit 1) requests together
                flags = gl.reduce_or(
                    gl.where(row_predicates, 0, 1) | gl.where(row_scale != 1.0, 2, 0), axis=0
                )
                # The first iteration initializes O even if all rows vote to skip
                is_skip = (not is_first) & ((flags & 1) == 0)
                rescale = (not is_skip) & ((flags & 2) != 0)
                self.p_pipeline.producer_store_skip(is_skip, Q_STAGE)
            else:
                is_skip: gl.constexpr = False

            # Rescale O accumulator
            # Waiting for S also covers the preceding PV issued by the same MMA warp.
            if not is_first:
                if not self.config.IS_SPARSE:
                    # Rows with no previous finite score still have a zero O accumulator.
                    # TODO: use gl.warp_any once Gluon supports warp-local control flow.
                    # https://github.com/triton-lang/triton/issues/13250
                    rescale = gl.any((row_scale != 1.0) & (row_sum > 0.0))
                if rescale:
                    for i in gl.static_range(self.config.TILE_K // 16):
                        acc_O = load_tmem(tO, i, 16)
                        acc_O = rescale_o(acc_O, row_scale)
                        store_tmem(tO, acc_O, FRAGMENT_IDX=i)
                self.p_pipeline.release_o(Q_STAGE)

            # Compute P, update the row sum and store P in TMEM
            if not is_skip:
                row_sum *= row_scale
                num_fragments: gl.constexpr = self.config.TILE_N // 32
                # Link the last fragment to a hardware EXP2 pair for causal D64.
                last_pair: gl.constexpr = (
                    6 if self.config.TILE_K == 64 and self.config.IS_CAUSAL else 7
                )

                softmax_scale_log2 = softmax_sched.softmax_scale_log2
                acc_S_fragments = split_n(acc_S, num_fragments)
                fragment_row_layout: gl.constexpr = gl.SliceLayout(
                    1, acc_S_fragments[0].type.layout
                )
                bias = gl.convert_layout(
                    -safe_max * softmax_scale_log2, fragment_row_layout, assert_trivial=True
                )
                row_sum = gl.convert_layout(row_sum, fragment_row_layout, assert_trivial=True)
                rP_prev = None

                # S/P share TMEM columns
                for i in gl.static_range(num_fragments):
                    acc_S_fragment = acc_S_fragments[num_fragments - 1 - i]
                    if i > 0:
                        # Link adjacent fragments to steer STTM and P96 scheduling.
                        scale = fragment_operand(
                            rP_prev,
                            softmax_scale_log2,
                            fragment_row_layout,
                            PAIR=(15, 0, last_pair)[i - 1],
                        )
                        rPlog2 = fma2(acc_S_fragment, scale[:, None], bias[:, None])
                    else:
                        rPlog2 = fma2(acc_S_fragment, softmax_scale_log2, bias[:, None])

                    # TODO: Compare uniform gl.exp2 and uniform exp2_mixed against this policy
                    # for P accuracy, P96 publication timing and latency.
                    # Emulate 0/8/8/0 values for D128 or local, and 8/8/8/8 otherwise.
                    if gl.constexpr(
                        (i == 0 or i == num_fragments - 1)
                        and (self.config.IS_LOCAL or self.config.TILE_K == 128)
                    ):
                        rP = compute_p(rPlog2)
                    else:
                        rP = compute_p(rPlog2, EXP2_GROUP_SIZE=8)
                    row_sum = accumulate_row_sum(row_sum, rP)
                    rP_prev = self.p_pipeline.producer_store(
                        rP, Q_STAGE, FRAGMENT_IDX=num_fragments - 1 - i
                    )
                row_sum = gl.convert_layout(
                    row_sum, self.config.mma_s_row_layout, assert_trivial=True
                )
                row_max = row_max_new
            else:
                # Signal the first P barrier even when no fragments are stored.
                self.p_pipeline.producer_commit_first(Q_STAGE)
            self.p_pipeline.producer_commit_last(Q_STAGE)

            pipeline_state = pipeline_state.advance()

        # Store final row statistics for the correction warps
        sRowSum.store(row_sum)
        sRowMax.store(row_max)
        self.stats_pipeline.producer_commit(Q_STAGE)

        return pipeline_state.advance_tile()

    @gluon.jit
    def correction(self):
        clc_state = ClcState.create()
        pipeline_state = PipelineState.create()
        num_fragments: gl.constexpr = self.config.TILE_K // 16

        # Release O for the first PV of each Q stage
        for q_stage in gl.static_range(self.config.Q_STAGES):
            self.p_pipeline.release_o(q_stage)

        while clc_state.is_valid_tile:
            # Create work
            work = self.config.get_work(clc_state.program_ids, IS_LPT=True)

            # Create block scheduler
            block_sched = AttnFwdBlockScheduler.create(self.config, work)
            if (not self.config.is_m_empty(work)) & (not block_sched.is_n_empty()):
                for q_stage in gl.static_range(self.config.Q_STAGES):
                    # Load final row statistics
                    sRowSum, sRowMax = self.stats_pipeline.consumer_wait(pipeline_state, q_stage)
                    row_sum = sRowSum.load(self.config.mma_o_row_layout)
                    row_max = sRowMax.load(self.config.mma_o_row_layout)
                    self.stats_pipeline.consumer_release(q_stage)

                    # Finalize softmax
                    row_scale = AttnSoftmaxScheduler.finalize_scale(self.config, row_sum)
                    tO = self.o_pipeline.consumer_wait(pipeline_state, q_stage)

                    # Store LSE
                    pLSE = self.ptrs_sched.make_lse_predicate(self.config, work, Q_STAGE=q_stage)
                    gLSE = self.ptrs_sched.make_lse_ptrs(self.config, work, Q_STAGE=q_stage)
                    rLSE = AttnSoftmaxScheduler.finalize_lse(
                        self.config, row_max, row_sum, FAST_MATH=False
                    )
                    gl.store(gLSE, rLSE, mask=pLSE)

                    # Normalize O and store it in shared memory
                    (sO,), ready = self.epi_pipeline.producer_acquire(pipeline_state, q_stage)
                    for i in gl.static_range(num_fragments):
                        # Bound the number of live fragments during normalization.
                        if i != 0 and i % 2 == 0:
                            row_scale = warp_sync(row_scale)
                        acc_O = load_tmem(tO, i, 16)
                        # Release O immediately after the last TMEM read.
                        if i == num_fragments - 1:
                            self.p_pipeline.release_o(q_stage)
                        acc_O = rescale_o(acc_O, row_scale)
                        store_smem(sO, acc_O, FRAGMENT_IDX=i)
                    self.epi_pipeline.producer_commit(ready)
                pipeline_state = pipeline_state.advance_tile()
            clc_state = self.clc_sched.advance(clc_state)

    @gluon.jit
    def epilogue(self, desc_O):
        clc_state = ClcState.create()
        pipeline_state = PipelineState.create()

        while clc_state.is_valid_tile:
            # Create work
            work = self.config.get_work(clc_state.program_ids, IS_LPT=True)

            # Create block scheduler
            block_sched = AttnFwdBlockScheduler.create(self.config, work)

            if (not self.config.is_m_empty(work)) & (not block_sched.is_n_empty()):
                batch_idx = work.batch_idx
                head_idx = work.head_idx
                if self.config.IS_SPLIT_KV:
                    if self.config.HAS_CU_SEQLENS_Q:
                        head_idx += work.split_idx * self.config.num_heads
                    else:
                        batch_idx += work.split_idx * (desc_O.shape[0] // self.config.NUM_SPLITS)

                for q_stage in gl.static_range(self.config.Q_STAGES):
                    row = self.config.get_q_block(work, q_stage) * (
                        self.config.TILE_M // self.config.Q_STAGES
                    )
                    group_idx = row % self.config.QHEAD_PER_KVHEAD_PACKGQA
                    o_coords = tma_coords(
                        desc_O,
                        batch_idx,
                        work.offset_q,
                        work.actual_seqlen_q,
                        row // self.config.QHEAD_PER_KVHEAD_PACKGQA,
                        head_idx * self.config.QHEAD_PER_KVHEAD_PACKGQA + group_idx
                        if self.config.HAS_CU_SEQLENS_Q
                        else head_idx,
                        group_idx=group_idx
                        if self.config.PACK_GQA and not self.config.HAS_CU_SEQLENS_Q
                        else None,
                    )

                    # Store O
                    self.epi_pipeline.consumer_store(pipeline_state, q_stage, desc_O, o_coords)
                pipeline_state = pipeline_state.advance_tile()
            clc_state = self.clc_sched.advance(clc_state)


@triton.heuristics(
    {
        "EVEN_M": lambda args: (
            not args["HAS_CU_SEQLENS_Q"]
            and not args["HAS_SEQUSED_Q"]
            and args["seqlen_q"]
            % (args["TILE_M"] if args["IS_CAUSAL"] else args["TILE_M"] // args["Q_STAGES"])
            == 0
            and (not args["IS_CAUSAL"] or args["seqlen_q"] <= args["seqlen_k"])
        ),
        "EVEN_N": lambda args: (
            not args["HAS_CU_SEQLENS_K"]
            and not args["HAS_SEQUSED_K"]
            and args["seqlen_k"] % args["TILE_N"] == 0
        ),
    }
)
@gluon.jit(repr=fwd_repr)
def _fwd_sm100_kernel(
    desc_Q,
    desc_K,
    desc_V,
    desc_O,
    mLse,
    mWindowSizes,
    mCuSeqlensQ,
    mCuSeqlensK,
    mSeqUsedQ,
    mSeqUsedK,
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
    Q_STAGES: gl.constexpr,
    TILE_M: gl.constexpr,
    TILE_N: gl.constexpr,
    TILE_K: gl.constexpr,
    warp_size: gl.constexpr,
    num_warps: gl.constexpr,
):
    CTA_GROUP_SIZE: gl.constexpr = gl.num_ctas()
    USE_2CTA_INSTRS: gl.constexpr = CTA_GROUP_SIZE == 2
    gl.static_assert(CTA_GROUP_SIZE == 1 and not USE_2CTA_INSTRS)
    gl.static_assert(TILE_M == Q_STAGES * 128 and Q_STAGES == 2)
    gl.static_assert(TILE_K == 64 or TILE_K == 128)

    SMEM_BUDGET: gl.constexpr = 226 * 1024
    qo_bytes: gl.constexpr = Q_STAGES * (desc_Q.nbytes_per_cta + desc_O.nbytes_per_cta)
    stats_bytes: gl.constexpr = 2 * Q_STAGES * desc_Q.block_type.numel // desc_Q.block_shape[-1] * 4
    kv_capacity: gl.constexpr = (SMEM_BUDGET - qo_bytes - stats_bytes) // desc_K.nbytes_per_cta
    KV_STAGES: gl.constexpr = min(3, (kv_capacity + 1) // 2)
    KV_SLOTS: gl.constexpr = KV_STAGES * 2 - 1

    # Shared memory layouts
    sQO_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [desc_Q.block_type.numel // desc_Q.block_shape[-1], desc_Q.block_shape[-1]],
        desc_Q.dtype,
    )
    sKV_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [desc_K.block_shape[-3], desc_K.block_shape[-1]],
        desc_K.dtype,
    )
    sRowSum_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    sRowMax_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    # Tensor memory layouts
    tS_layout: gl.constexpr = TensorMemoryLayout(
        (desc_Q.block_type.numel // desc_Q.block_shape[-1], desc_K.block_shape[-3]),
        col_stride=1,
    )
    tO_layout: gl.constexpr = TensorMemoryLayout(
        (desc_Q.block_type.numel // desc_Q.block_shape[-1], desc_O.block_shape[-1]),
        col_stride=1,
    )

    # Allocate shared memory
    sQ = gl.allocate_shared_memory(
        desc_Q.dtype,
        [Q_STAGES, desc_Q.block_type.numel // desc_Q.block_shape[-1], desc_Q.block_shape[-1]],
        sQO_layout,
    )
    sO = gl.allocate_shared_memory(
        desc_O.dtype,
        [Q_STAGES, desc_Q.block_type.numel // desc_Q.block_shape[-1], desc_O.block_shape[-1]],
        sQO_layout,
    )
    sKV = gl.allocate_shared_memory(
        desc_K.dtype, [KV_SLOTS, desc_K.block_shape[-3], desc_K.block_shape[-1]], sKV_layout
    )
    sRowSum = gl.allocate_shared_memory(
        gl.float32, [Q_STAGES, desc_Q.block_type.numel // desc_Q.block_shape[-1]], sRowSum_layout
    )
    sRowMax = gl.allocate_shared_memory(
        gl.float32, [Q_STAGES, desc_Q.block_type.numel // desc_Q.block_shape[-1]], sRowMax_layout
    )

    # Allocate tensor memory
    tS = allocate_tensor_memory(
        gl.float32,
        [Q_STAGES, desc_Q.block_type.numel // desc_Q.block_shape[-1], desc_K.block_shape[-3]],
        tS_layout,
    )
    tO = allocate_tensor_memory(
        gl.float32,
        [Q_STAGES, desc_Q.block_type.numel // desc_Q.block_shape[-1], desc_O.block_shape[-1]],
        tO_layout,
    )
    tP = ()
    for q_stage in gl.static_range(Q_STAGES):
        tP += (
            tS.index(q_stage)
            .reinterpret(
                desc_V.dtype,
                [desc_Q.block_type.numel // desc_Q.block_shape[-1], 2 * desc_K.block_shape[-3]],
                tS_layout,
            )
            .slice(desc_K.block_shape[-3], desc_K.block_shape[-3]),
        )

    # MMA register layouts
    mma_s_layout: gl.constexpr = tS.index(0).get_reg_layout(
        num_warps=4, instr_variant="32x32b_splitn"
    )
    mma_o_layout: gl.constexpr = tO.index(0).get_reg_layout(num_warps=4)

    # Initialize pipelines
    q_pipeline = PipelineTmaUmmaSM100.create((sQ,), USE_TILE_EPOCH=True)
    kv_pipeline = PipelineTmaUmmaSM100.create((sKV,), STRIDE=2)
    s_pipeline = PipelineUmmaAsyncSM100.create(tS)
    p_pipeline = PipelineSoftmaxUmmaSM100.create(tP, IS_SPARSE)
    o_pipeline = PipelineUmmaAsyncSM100.create(tO, USE_TILE_EPOCH=True)
    stats_pipeline = PipelineSoftmaxCorrectionSM100.create(sRowSum, sRowMax)
    epi_pipeline = PipelineAsyncTmaSM100.create((sO,))

    # Create the CLC scheduler
    clc_sched = ClcScheduler.create()
    # TODO: Revisit implicit padding and five CLC consumers once padding no longer
    # moves the MMA/load warps from 12/14 to 14/15.
    # https://github.com/triton-lang/triton/issues/13348
    # All seven partitions consume the CLC response, but only the load warp claims work.
    clc_sched.init(NUM_CONSUMERS=7)

    # Create config
    config = AttnFwdConfig.create(
        softmax_scale=softmax_scale,
        softmax_threshold=softmax_threshold,
        window_sizes=mWindowSizes,
        stride_wh=stride_wh,
        QHEAD_PER_KVHEAD=QHEAD_PER_KVHEAD,
        PACK_GQA=PACK_GQA,
        QHEAD_PER_KVHEAD_PACKGQA=QHEAD_PER_KVHEAD_PACKGQA,
        head_dim=head_dim,
        num_heads=num_heads,
        cu_seqlens_q=mCuSeqlensQ,
        cu_seqlens_k=mCuSeqlensK,
        seqused_q=mSeqUsedQ,
        seqused_k=mSeqUsedK,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        mma_s_layout=mma_s_layout,
        mma_o_layout=mma_o_layout,
        Q_STAGES=Q_STAGES,
        TILE_M=TILE_M,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        EVEN_M=EVEN_M,
        EVEN_N=EVEN_N,
        IS_CAUSAL=IS_CAUSAL,
        IS_LOCAL=IS_LOCAL,
        IS_SPARSE=IS_SPARSE,
        IS_SPLIT_KV=IS_SPLIT_KV,
        NUM_SPLITS=NUM_SPLITS,
        HAS_CU_SEQLENS_Q=HAS_CU_SEQLENS_Q,
        HAS_CU_SEQLENS_K=HAS_CU_SEQLENS_K,
        HAS_SEQUSED_Q=HAS_SEQUSED_Q,
        HAS_SEQUSED_K=HAS_SEQUSED_K,
    )

    # Create pointer scheduler
    ptrs_sched = AttnFwdPointerScheduler.create(
        Lse=mLse,
        stride_lb=stride_lb,
        stride_lh=stride_lh,
        stride_ls=stride_ls,
    )

    # Create kernel
    kernel = FlashAttentionForwardSm100(
        config,
        clc_sched,
        ptrs_sched,
        q_pipeline,
        kv_pipeline,
        s_pipeline,
        p_pipeline,
        o_pipeline,
        stats_pipeline,
        epi_pipeline,
    )

    # Launch warp-specialized kernel
    # Keep correction in the default partition to avoid spilling the thread ID.
    # TODO: Pass bound methods directly to gl.warp_specialize once supported upstream.
    # https://github.com/triton-lang/triton/issues/13395
    gl.warp_specialize(
        [
            (FlashAttentionForwardSm100.correction, (kernel,)),
            (FlashAttentionForwardSm100.compute, (kernel, 1)),
            (FlashAttentionForwardSm100.compute, (kernel, 0)),
            (FlashAttentionForwardSm100.mma, (kernel,)),
            (FlashAttentionForwardSm100.epilogue, (kernel, desc_O)),
            (FlashAttentionForwardSm100.load, (kernel, desc_Q, desc_K, desc_V, desc_O)),
            (ClcScheduler.consume, (clc_sched,)),
        ],
        [4, 4, 1, 1, 1, 1],
        [200, 200, 56, 56, 56, 56],
    )

    # Invalidate barriers
    q_pipeline.invalidate()
    kv_pipeline.invalidate()
    s_pipeline.invalidate()
    p_pipeline.invalidate()
    o_pipeline.invalidate()
    stats_pipeline.invalidate()
    epi_pipeline.invalidate()
    clc_sched.invalidate()


def _flash_attn_forward_sm100(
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
    qhead_per_kvhead_packgqa = qhead_per_kvhead if pack_gqa else 1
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
    TILE_M = tile_m if tile_m is not None else 256
    TILE_K = max(triton.next_power_of_2(head_dim), 32)
    TILE_N = tile_n if tile_n is not None else 128
    Q_STAGES = TILE_M // 128
    SPLIT_M = TILE_M // Q_STAGES
    num_warps = num_threads // warp_size if num_threads is not None else 4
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
            dtype=q.dtype,
            device=q.device,
        )
        lse_partial = torch.empty(
            (num_splits, batch_size, num_heads_q, seqlen_q),
            dtype=torch.float32,
            device=q.device,
        )

    # Setup TMA block shapes
    q_block_shape = (
        [1, SPLIT_M, 1, TILE_K]
        if not pack_gqa
        else [1, max(SPLIT_M // qhead_per_kvhead, 1), 1, min(qhead_per_kvhead, SPLIT_M), TILE_K]
    )
    k_block_shape = [1, TILE_N, 1, TILE_K] if seqused_k is None else [1, 1, TILE_N, 1, TILE_K]
    v_block_shape = [1, TILE_N, 1, TILE_K] if seqused_k is None else [1, 1, TILE_N, 1, TILE_K]
    o_block_shape = (
        [1, SPLIT_M, 1, TILE_K]
        if not pack_gqa
        else [1, max(SPLIT_M // qhead_per_kvhead, 1), 1, min(qhead_per_kvhead, SPLIT_M), TILE_K]
    )

    # Setup TMA descriptors
    desc_q = make_tma_desc(
        q.unflatten(-2, (num_heads_kv, qhead_per_kvhead)) if pack_gqa else q, q_block_shape
    )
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
    desc_o = make_tma_desc(
        (out_partial.flatten(0, 1).transpose(1, 2) if is_split_kv else out).unflatten(
            -2, (num_heads_kv, qhead_per_kvhead)
        )
        if pack_gqa
        else (out_partial.flatten(0, 1).transpose(1, 2) if is_split_kv else out),
        o_block_shape,
    )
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
        is_lpt=True,
    )

    # Launch the kernel
    _fwd_sm100_kernel[grid](
        desc_q,
        desc_k,
        desc_v,
        desc_o,
        lse if not is_split_kv else lse_partial,
        window_sizes,
        None,  # cu_seqlens_q
        None,  # cu_seqlens_k
        None,  # seqused_q
        seqused_k,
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
        Q_STAGES=Q_STAGES,
        TILE_M=TILE_M,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        warp_size=warp_size,
        num_warps=num_warps,
        num_stages=1,  # only change compiler metadata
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


def _flash_attn_varlen_forward_sm100(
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = q.device
    num_SMs = get_device_num_sms(device)
    total_q, num_heads_q, head_dim = q.shape
    _, num_heads_kv, _ = k.shape
    batch_size = cu_seqlens_q.shape[0] - 1
    seqlen_q = max_seqlen_q
    seqlen_k = max_seqlen_k
    softmax_scale = softmax_scale if softmax_scale is not None else 1.0 / (head_dim**0.5)
    qhead_per_kvhead = num_heads_q // num_heads_kv
    qhead_per_kvhead_packgqa = qhead_per_kvhead if pack_gqa else 1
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
    TILE_M = tile_m if tile_m is not None else 256
    TILE_K = max(triton.next_power_of_2(head_dim), 32)
    TILE_N = tile_n if tile_n is not None else min(128, 16384 // TILE_K)
    Q_STAGES = TILE_M // 128
    SPLIT_M = TILE_M // Q_STAGES
    num_warps = num_threads // warp_size if num_threads is not None else 4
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
            dtype=q.dtype,
            device=q.device,
        )
        lse_partial = torch.empty(
            (num_splits, num_heads_q, total_q),
            dtype=torch.float32,
            device=q.device,
        )

    # Setup TMA block shapes
    q_block_shape = [
        1,
        1,
        max(SPLIT_M // qhead_per_kvhead_packgqa, 1),
        min(qhead_per_kvhead_packgqa, SPLIT_M),
        TILE_K,
    ]
    k_block_shape = [1, 1, TILE_N, 1, TILE_K]
    v_block_shape = [1, 1, TILE_N, 1, TILE_K]
    o_block_shape = [
        1,
        1,
        max(SPLIT_M // qhead_per_kvhead_packgqa, 1),
        min(qhead_per_kvhead_packgqa, SPLIT_M),
        TILE_K,
    ]

    # Setup TMA descriptors
    desc_q = make_tma_desc(q, q_block_shape, ragged=True)
    desc_k = make_tma_desc(k, k_block_shape, ragged=True)
    desc_v = make_tma_desc(v, v_block_shape, ragged=True)
    desc_o = make_tma_desc(
        out_partial.flatten(0, 1).transpose(0, 1) if is_split_kv else out,
        o_block_shape,
        ragged=True,
    )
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
        is_lpt=True,
    )

    # Launch the kernel
    _fwd_sm100_kernel[grid](
        desc_q,
        desc_k,
        desc_v,
        desc_o,
        lse if not is_split_kv else lse_partial,
        window_sizes,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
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
        Q_STAGES=Q_STAGES,
        TILE_M=TILE_M,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        warp_size=warp_size,
        num_warps=num_warps,
        num_stages=1,  # only change compiler metadata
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
