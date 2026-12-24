# Copyright (c) 2026, Jingze Shi.
from typing import Optional, Tuple

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared

from flash_sparse_attn.ops.gluon.scheduler import (
    AttnBwdConfig,
    AttnBwdWork,
    AttnBwdBlockScheduler,
    AttnMaskScheduler,
    AttnSoftmaxScheduler,
)
from flash_sparse_attn.ops.gluon.assert_inputs import assert_bwd_inputs
from flash_sparse_attn.ops.gluon.utils import (
    get_device_num_sms,
    window_sizes_heuristic,
    num_splits_heuristic,
    alloc_fn,
)
from flash_sparse_attn.ops.gluon.launch_grid import get_bwd_grid
from flash_sparse_attn.ops.gluon.kernel_repr import bwd_repr
from flash_sparse_attn.ops.gluon.pipeline import (
    PipelineTmaAsyncSM90,
    PipelineAsyncWgmmaSM90,
    PipelineTmaStoreSM90,
)
from flash_sparse_attn.ops.gluon.hopper_helpers import (
    make_tma_desc,
    async_load,
    tma_coords,
    gemm,
    gemm_rs,
    pack_mma_operand,
    warpgroup_mma_wait,
)
from flash_sparse_attn.ops.gluon.softmax import compute_p, compute_ds
from flash_sparse_attn.ops.gluon.flash_bwd_preprocess import _flash_attn_bwd_preprocess
from flash_sparse_attn.ops.gluon.flash_bwd_postprocess import _flash_attn_bwd_postprocess
from flash_sparse_attn.ops.gluon.flash_bwd_combine import _flash_attn_bwd_combine


@gluon.aggregate
class FlashAttentionBackwardSm90:
    config: AttnBwdConfig
    work: AttnBwdWork
    block_sched: AttnBwdBlockScheduler
    mask_sched: AttnMaskScheduler
    q_pipeline: PipelineTmaAsyncSM90
    k_pipeline: PipelineTmaAsyncSM90
    v_pipeline: PipelineTmaAsyncSM90
    lse_pipeline: PipelineTmaAsyncSM90
    do_pipeline: PipelineTmaAsyncSM90
    dpsum_pipeline: PipelineTmaAsyncSM90
    ds_pipeline: PipelineAsyncWgmmaSM90
    dq_pipeline: PipelineTmaStoreSM90
    dkv_pipeline: PipelineTmaStoreSM90

    @gluon.jit
    def load(self, desc_Q, desc_K, desc_V, desc_LSE, desc_dO, desc_dPsum):
        # Load K and V
        k_coords = tma_coords(
            desc_K,
            self.work.batch_idx,
            self.work.offset_k,
            self.work.actual_seqlen_k,
            self.work.n_block * self.config.TILE_N,
            self.work.head_kv_idx,
        )
        (sK,), k_ready = self.k_pipeline.producer_acquire()
        async_load(sK, desc_K, k_coords, k_ready)
        (sV,), v_ready = self.v_pipeline.producer_acquire()
        async_load(sV, desc_V, k_coords, v_ready)

        # Process m_block
        for iter in range(self.block_sched.num_m_blocks):
            m_block = self.block_sched.get_m_block(iter)

            # Load LSE
            stats_coords = tma_coords(
                desc_LSE,
                None if self.config.HAS_CU_SEQLENS_Q else self.work.batch_idx,
                self.work.padded_offset_q,
                None,
                m_block * self.config.TILE_M,
                self.work.head_idx,
                HEAD_MAJOR=True,
            )
            (sLSE,), lse_ready = self.lse_pipeline.producer_acquire(iter)
            async_load(sLSE, desc_LSE, stats_coords, lse_ready)

            # Load dPsum
            (sdPsum,), dpsum_ready = self.dpsum_pipeline.producer_acquire(iter)
            async_load(sdPsum, desc_dPsum, stats_coords, dpsum_ready)

            # Load Q
            q_coords = tma_coords(
                desc_Q,
                self.work.batch_idx,
                self.work.offset_q,
                self.work.actual_seqlen_q,
                m_block * self.config.TILE_M,
                self.work.head_idx,
            )
            (sQ,), q_ready = self.q_pipeline.producer_acquire(iter)
            async_load(sQ, desc_Q, q_coords, q_ready)

            # Load dO
            (sdO,), do_ready = self.do_pipeline.producer_acquire(iter)
            async_load(sdO, desc_dO, q_coords, do_ready)

    @gluon.jit
    def compute(self, desc_dQ, desc_dK, desc_dV):
        # Prologue
        self.k_pipeline.consumer_wait()
        self.v_pipeline.consumer_wait()

        # Mainloop
        acc_dK, acc_dV = self.mainloop(desc_dQ)

        # Epilogue
        self.epilogue(desc_dK, desc_dV, acc_dK, acc_dV)

    @gluon.jit
    def mainloop(self, desc_dQ):
        (sK,) = self.k_pipeline.get_tile()
        (sV,) = self.v_pipeline.get_tile()

        # MMA operand layouts
        mma_dk_lhs_layout: gl.constexpr = gl.DotOperandLayout(
            operand_index=0,
            parent=self.config.mma_dk_layout,
            k_width=max(32 // sK.dtype.primitive_bitwidth, 1),
        )
        mma_dv_lhs_layout: gl.constexpr = gl.DotOperandLayout(
            operand_index=0,
            parent=self.config.mma_dv_layout,
            k_width=max(32 // sV.dtype.primitive_bitwidth, 1),
        )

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

            # Wait for Q
            (sQ,) = self.q_pipeline.consumer_wait(iter)

            # Compute S
            S_pending = gemm(
                gl.zeros(
                    [self.config.TILE_N, self.config.TILE_M], gl.float32, self.config.mma_s_layout
                ),
                sK,
                sQ.permute((1, 0)),
            )
            if not self.config.IS_SPARSE:
                # Wait for dO
                (sdO,) = self.do_pipeline.consumer_wait(iter)

                # Compute dP
                dP_pending = gemm(
                    gl.zeros(
                        [self.config.TILE_N, self.config.TILE_M],
                        gl.float32,
                        self.config.mma_dp_layout,
                    ),
                    sV,
                    sdO.permute((1, 0)),
                )

                # Wait for S
                acc_S = warpgroup_mma_wait(1, (S_pending,))
            else:
                # Wait for S
                acc_S = warpgroup_mma_wait(0, (S_pending,))

            # Apply mask to S
            acc_S = self.mask_sched.apply_mask(self.config, self.work, acc_S, m_block)

            # Wait for LSE
            (sLSE,) = self.lse_pipeline.consumer_wait(iter)

            # Load LSE
            rLSE = sLSE.load(self.config.mma_s_col_layout)
            fence_async_shared()

            # Release LSE
            self.lse_pipeline.consumer_release(iter)

            # Create softmax scheduler
            softmax_sched = AttnSoftmaxScheduler.create(
                self.config, self.work, m_block=m_block, SWAP_AB=True
            )

            # Compute Plog2
            rPlog2 = softmax_sched.compute_plog2(acc_S, rLSE=rLSE)

            if not self.config.IS_SPARSE:
                is_skip: gl.constexpr = False
            else:
                # Determine skip condition
                is_skip = softmax_sched.prob_skip(rPlog2, PRED_SCOPE="partition")

                # Wait for dO
                (sdO,) = self.do_pipeline.consumer_wait(iter)

            if not is_skip:
                if self.config.IS_SPARSE:
                    # Compute dP
                    dP_pending = gemm(
                        gl.zeros(
                            [self.config.TILE_N, self.config.TILE_M],
                            gl.float32,
                            self.config.mma_dp_layout,
                        ),
                        sV,
                        sdO.permute((1, 0)),
                    )

                # Compute P
                rP = compute_p(rPlog2)

                # Pack P for dV
                rP_packed = pack_mma_operand(rP, sQ.dtype, mma_dv_lhs_layout)

                # Wait for dP
                acc_dP = warpgroup_mma_wait(0, (dP_pending,))

                # Wait for dPsum
                (sdPsum,) = self.dpsum_pipeline.consumer_wait(iter)

                # Load dPsum
                rdPsum = sdPsum.load(self.config.mma_dp_col_layout)
                fence_async_shared()

                # Release dPsum
                self.dpsum_pipeline.consumer_release(iter)

                # Compute dS
                rdS = compute_ds(gl.convert_layout(rP, self.config.mma_dp_layout), acc_dP, rdPsum)

                # Pack dS
                rdS_packed = pack_mma_operand(rdS, sQ.dtype, mma_dk_lhs_layout)

                # NOTE: dQ changes warpgroup ownership, so dS crosses shared memory.
                # Store dS
                (sdS,) = self.ds_pipeline.producer_acquire(iter)
                sdS.store(rdS.to(sQ.dtype))

                # Compute dV
                dV_pending, rP = gemm_rs(acc_dV, rP_packed, sdO, lhs_layout=mma_dv_lhs_layout)

                # Synchronize dS
                self.ds_pipeline.producer_commit()

                # Compute dQ
                dQ_pending = gemm(
                    gl.zeros(
                        [self.config.TILE_K, self.config.TILE_M],
                        gl.float32,
                        self.config.mma_dq_layout,
                    ),
                    sK.permute((1, 0)),
                    sdS,
                )

                # Wait for dV
                acc_dV, rP = warpgroup_mma_wait(1, (dV_pending, rP))

                # Release dO
                self.do_pipeline.consumer_release(iter)

                # Compute dK
                dK_pending, rdS = gemm_rs(acc_dK, rdS_packed, sQ, lhs_layout=mma_dk_lhs_layout)

                # Wait for dQ
                acc_dQ = warpgroup_mma_wait(1, (dQ_pending,))

                # Store dQ
                dq_coords = tma_coords(
                    desc_dQ,
                    None if self.config.HAS_CU_SEQLENS_Q else self.work.batch_idx,
                    self.work.padded_offset_q,
                    None,
                    m_block * self.config.TILE_M,
                    self.work.head_idx,
                    HEAD_MAJOR=True,
                )
                (sdQ,) = self.dq_pipeline.producer_acquire(iter)
                sdQ.store(acc_dQ.permute((1, 0)))
                self.dq_pipeline.producer_commit(sdQ, desc_dQ, dq_coords, ADD=True)

                # Wait for dK
                acc_dK, rdS = warpgroup_mma_wait(0, (dK_pending, rdS))
            else:
                # Wait for dPsum
                (sdPsum,) = self.dpsum_pipeline.consumer_wait(iter)

                # Release dPsum
                self.dpsum_pipeline.consumer_release(iter)

                # Release dO
                self.do_pipeline.consumer_release(iter)

                # A skipped iteration advances the slot without issuing a dQ store.
                self.dq_pipeline.producer_tail(READ_ONLY=True)

            # Release Q
            self.q_pipeline.consumer_release(iter)

        return acc_dK, acc_dV

    @gluon.jit
    def epilogue(self, desc_dK, desc_dV, acc_dK, acc_dV):
        # Compute dK and dV coordinates
        if self.config.IS_SPLIT_QO:
            dkv_coords = tma_coords(
                desc_dK,
                None if self.config.HAS_CU_SEQLENS_K else self.work.batch_idx,
                self.work.padded_offset_k,
                None,
                self.work.n_block * self.config.TILE_N,
                self.work.head_kv_idx,
                HEAD_MAJOR=True,
                split_idx=self.work.split_idx,
            )
        else:
            dkv_coords = tma_coords(
                desc_dK,
                self.work.batch_idx,
                self.work.offset_k,
                self.work.actual_seqlen_k,
                self.work.n_block * self.config.TILE_N,
                self.work.head_kv_idx,
            )

        # Reuse dQ for the dK/dV epilogue after all pending reductions.
        self.dq_pipeline.producer_tail()
        gl.barrier()

        # Store dV
        (sdV,) = self.dkv_pipeline.producer_acquire(0)
        sdV.store(acc_dV.to(sdV.dtype))
        self.dkv_pipeline.producer_commit(
            sdV, desc_dV, dkv_coords, ADD=self.config.QHEAD_PER_KVHEAD > 1
        )

        # Store dK
        (sdK,) = self.dkv_pipeline.producer_acquire(1)
        sdK.store((acc_dK * self.config.softmax_scale).to(sdK.dtype))
        self.dkv_pipeline.producer_commit(
            sdK, desc_dK, dkv_coords, ADD=self.config.QHEAD_PER_KVHEAD > 1
        )
        self.dkv_pipeline.producer_tail()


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
def _bwd_sm90_kernel(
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
    TILE_M: gl.constexpr,
    TILE_N: gl.constexpr,
    TILE_K: gl.constexpr,
    warp_size: gl.constexpr,
    num_warps: gl.constexpr,
):
    mma_s_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0],
        warps_per_cta=[8, 1],
        instr_shape=[16, 64, 16],
    )
    mma_dp_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0],
        warps_per_cta=[8, 1],
        instr_shape=[16, 64, 16],
    )
    mma_dk_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0],
        warps_per_cta=[8, 1],
        instr_shape=[16, TILE_K, 16],
    )
    mma_dv_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0],
        warps_per_cta=[8, 1],
        instr_shape=[16, TILE_K, 16],
    )
    mma_dq_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0],
        warps_per_cta=[min(num_warps, TILE_K // 16), num_warps // min(num_warps, TILE_K // 16)],
        instr_shape=[16, min(TILE_M, TILE_K // 2), 16],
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

    # Create block scheduler
    block_sched = AttnBwdBlockScheduler.create(config, work)

    # Early exit if no m_blocks to process
    if block_sched.is_m_empty():
        return

    # Create mask scheduler
    mask_sched = AttnMaskScheduler.create(config, work, block_sched, SWAP_AB=True)

    # Shared memory layouts
    sQ_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[desc_Q.block_shape[-3], desc_Q.block_shape[-1]],
        dtype=desc_Q.block_type.element_ty,
    )
    sK_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[desc_K.block_shape[-3], desc_K.block_shape[-1]],
        dtype=desc_K.block_type.element_ty,
    )
    sV_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[desc_V.block_shape[-3], desc_V.block_shape[-1]],
        dtype=desc_V.block_type.element_ty,
    )
    sLSE_layout: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=0,
        element_bitwidth=32,
        rank=1,
    )
    sdO_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[desc_dO.block_shape[-3], desc_dO.block_shape[-1]],
        dtype=desc_dO.block_type.element_ty,
    )
    sdPsum_layout: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=0,
        element_bitwidth=32,
        rank=1,
    )
    sdS_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[desc_K.block_shape[-3], desc_Q.block_shape[-3]],
        dtype=desc_Q.block_type.element_ty,
    )
    sdQ_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[desc_dQ.block_shape[-2], desc_dQ.block_shape[-1]],
        dtype=desc_dQ.block_type.element_ty,
    )
    sdKV_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[desc_K.block_shape[-3], desc_dK.block_shape[-1]],
        dtype=desc_dK.block_type.element_ty,
    )

    # Allocate shared memory
    sQ = gl.allocate_shared_memory(
        element_ty=desc_Q.block_type.element_ty,
        shape=[2, desc_Q.block_shape[-3], desc_Q.block_shape[-1]],
        layout=sQ_layout,
    )
    sK = gl.allocate_shared_memory(
        element_ty=desc_K.block_type.element_ty,
        shape=[1, desc_K.block_shape[-3], desc_K.block_shape[-1]],
        layout=sK_layout,
    )
    sV = gl.allocate_shared_memory(
        element_ty=desc_V.block_type.element_ty,
        shape=[1, desc_V.block_shape[-3], desc_V.block_shape[-1]],
        layout=sV_layout,
    )
    sLSE = gl.allocate_shared_memory(
        element_ty=desc_LSE.block_type.element_ty,
        shape=[2, desc_LSE.block_shape[-1]],
        layout=sLSE_layout,
    )
    sdO = gl.allocate_shared_memory(
        element_ty=desc_dO.block_type.element_ty,
        shape=[2, desc_dO.block_shape[-3], desc_dO.block_shape[-1]],
        layout=sdO_layout,
    )
    sdPsum = gl.allocate_shared_memory(
        element_ty=desc_dPsum.block_type.element_ty,
        shape=[2, desc_dPsum.block_shape[-1]],
        layout=sdPsum_layout,
    )
    sdS = gl.allocate_shared_memory(
        element_ty=desc_Q.block_type.element_ty,
        shape=[2, desc_K.block_shape[-3], desc_Q.block_shape[-3]],
        layout=sdS_layout,
    )
    sdQ = gl.allocate_shared_memory(
        element_ty=desc_dQ.block_type.element_ty,
        shape=[2, desc_dQ.block_shape[-2], desc_dQ.block_shape[-1]],
        layout=sdQ_layout,
    )
    sdKV = sdQ.reinterpret(
        dtype=desc_dK.block_type.element_ty,
        shape=[1, desc_K.block_shape[-3], desc_dK.block_shape[-1]],
        layout=sdKV_layout,
    )

    # Initialize the load pipelines
    q_pipeline = PipelineTmaAsyncSM90.create((sQ,))
    k_pipeline = PipelineTmaAsyncSM90.create((sK,), SINGLE_USE=True)
    v_pipeline = PipelineTmaAsyncSM90.create((sV,), SINGLE_USE=True)
    lse_pipeline = PipelineTmaAsyncSM90.create((sLSE,))
    do_pipeline = PipelineTmaAsyncSM90.create((sdO,))
    dpsum_pipeline = PipelineTmaAsyncSM90.create((sdPsum,))

    # Initialize the WGMMA operand pipeline
    ds_pipeline = PipelineAsyncWgmmaSM90.create((sdS,))

    # Initialize the store pipelines
    dq_pipeline = PipelineTmaStoreSM90.create((sdQ,))
    dkv_pipeline = PipelineTmaStoreSM90.create((sdKV,))

    # Create kernel
    kernel = FlashAttentionBackwardSm90(
        config,
        work,
        block_sched,
        mask_sched,
        q_pipeline,
        k_pipeline,
        v_pipeline,
        lse_pipeline,
        do_pipeline,
        dpsum_pipeline,
        ds_pipeline,
        dq_pipeline,
        dkv_pipeline,
    )

    # Launch warp-specialized pipeline
    # TODO: Pass bound methods directly to gl.warp_specialize once supported upstream.
    # https://github.com/triton-lang/triton/issues/13395
    gl.warp_specialize(
        [
            (FlashAttentionBackwardSm90.compute, (kernel, desc_dQ, desc_dK, desc_dV)),
            (
                FlashAttentionBackwardSm90.load,
                (kernel, desc_Q, desc_K, desc_V, desc_LSE, desc_dO, desc_dPsum),
            ),
        ],
        [1],
        [24],
    )

    # Invalidate barriers
    q_pipeline.invalidate()
    k_pipeline.invalidate()
    v_pipeline.invalidate()
    lse_pipeline.invalidate()
    do_pipeline.invalidate()
    dpsum_pipeline.invalidate()


def _flash_attn_backward_sm90(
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
    TILE_M = tile_m if tile_m is not None else min(64, 8192 // TILE_K)
    num_warps = num_threads // warp_size if num_threads is not None else 8
    maxnreg = 168 if head_dim >= 128 else 152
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
    k_block_shape = [1, TILE_N, 1, TILE_K] if seqused_k is None else [1, 1, TILE_N, 1, TILE_K]
    v_block_shape = [1, TILE_N, 1, TILE_K] if seqused_k is None else [1, 1, TILE_N, 1, TILE_K]
    lse_block_shape = [1, 1, TILE_M]
    do_block_shape = [1, TILE_M, 1, TILE_K]
    dpsum_block_shape = [1, 1, TILE_M]
    dq_block_shape = [1, 1, TILE_M, TILE_K]
    dk_block_shape = [1, 1, 1, TILE_N, TILE_K] if is_split_qo else [1, TILE_N, 1, TILE_K]
    dv_block_shape = [1, 1, 1, TILE_N, TILE_K] if is_split_qo else [1, TILE_N, 1, TILE_K]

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
    _bwd_sm90_kernel[grid](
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
        TILE_M=TILE_M,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        warp_size=warp_size,
        num_warps=num_warps,
        num_stages=1,  # only change compiler metadata
        maxnreg=maxnreg,  # redistribute registers from the producer to compute warps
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

    return dq, dk, dv


def _flash_attn_varlen_backward_sm90(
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
    TILE_M = tile_m if tile_m is not None else min(64, 8192 // TILE_K)
    num_warps = num_threads // warp_size if num_threads is not None else 8
    maxnreg = 168 if head_dim >= 128 else 152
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

    # Setup TMA block shapes
    q_block_shape = [TILE_M, 1, TILE_K]
    k_block_shape = [1, 1, TILE_N, 1, TILE_K]
    v_block_shape = [1, 1, TILE_N, 1, TILE_K]
    lse_block_shape = [1, TILE_M]
    do_block_shape = [TILE_M, 1, TILE_K]
    dpsum_block_shape = [1, TILE_M]
    dq_block_shape = [1, TILE_M, TILE_K]
    dk_block_shape = [1, 1, TILE_N, TILE_K] if is_split_qo else [1, 1, TILE_N, 1, TILE_K]
    dv_block_shape = [1, 1, TILE_N, TILE_K] if is_split_qo else [1, 1, TILE_N, 1, TILE_K]

    # Setup TMA descriptors
    desc_q = make_tma_desc(q, q_block_shape)
    desc_k = make_tma_desc(k, k_block_shape, ragged=True)
    desc_v = make_tma_desc(v, v_block_shape, ragged=True)
    desc_lse = make_tma_desc(lse_log2, lse_block_shape)
    desc_do = make_tma_desc(dout, do_block_shape)
    desc_dpsum = make_tma_desc(dpsum, dpsum_block_shape)
    desc_dq = make_tma_desc(dq_accum, dq_block_shape)
    desc_dk = make_tma_desc(
        dk_partial if is_split_qo else dk, dk_block_shape, ragged=not is_split_qo
    )
    desc_dv = make_tma_desc(
        dv_partial if is_split_qo else dv, dv_block_shape, ragged=not is_split_qo
    )
    triton.set_allocator(alloc_fn)

    # Launch the kernel
    _bwd_sm90_kernel[grid](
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
        TILE_M=TILE_M,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        warp_size=warp_size,
        num_warps=num_warps,
        num_stages=1,  # only change compiler metadata
        maxnreg=maxnreg,  # redistribute registers from the producer to compute warps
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

    return dq, dk, dv
