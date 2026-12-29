# Copyright (c) 2026, Jingze Shi.
from typing import Optional, Tuple

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from flash_sparse_attn.ops.gluon.scheduler import (
    AttnFwdConfig,
    AttnFwdWork,
    AttnFwdBlockScheduler,
    AttnFwdPointerScheduler,
    AttnMaskScheduler,
    AttnSoftmaxScheduler,
)
from flash_sparse_attn.ops.gluon.softmax import (
    compute_p,
    accumulate_row_sum,
    rescale_o,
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
from flash_sparse_attn.ops.gluon.pipeline import PipelineTmaAsyncSM90
from flash_sparse_attn.ops.gluon.ampere_helpers import convert_layout_smem
from flash_sparse_attn.ops.gluon.hopper_helpers import (
    make_tma_desc,
    async_load,
    tma_coords,
    warpgroup_mma_wait,
    warpgroup_mma_wait_rs,
    gemm,
    gemm_rs,
    pack_mma_operand,
)
from flash_sparse_attn.ops.gluon.flash_fwd_combine import _flash_attn_fwd_combine


@gluon.aggregate
class FlashAttentionForwardSm90:
    config: AttnFwdConfig
    work: AttnFwdWork
    block_sched: AttnFwdBlockScheduler
    ptrs_sched: AttnFwdPointerScheduler
    mask_sched: AttnMaskScheduler
    q_pipeline: PipelineTmaAsyncSM90
    k_pipeline: PipelineTmaAsyncSM90
    v_pipeline: PipelineTmaAsyncSM90

    @gluon.jit
    def load(self, desc_Q, desc_K, desc_V):
        # Load Q
        q_coords = tma_coords(
            desc_Q,
            self.work.batch_idx,
            self.work.offset_q,
            self.work.actual_seqlen_q,
            self.work.m_block * self.config.TILE_M // self.config.QHEAD_PER_KVHEAD_PACKGQA,
            self.work.head_idx * self.config.QHEAD_PER_KVHEAD_PACKGQA
            if self.config.HAS_CU_SEQLENS_Q
            else self.work.head_idx,
            group_idx=self.work.m_block * self.config.TILE_M % self.config.QHEAD_PER_KVHEAD_PACKGQA
            if self.config.PACK_GQA and not self.config.HAS_CU_SEQLENS_Q
            else None,
        )
        (sQ,), q_ready = self.q_pipeline.producer_acquire()
        async_load(sQ, desc_Q, q_coords, q_ready)

        # Keep K one iteration ahead of V.
        prev_n_block = gl.to_tensor(0)

        # Process n_block
        for iter in range(self.block_sched.num_n_blocks):
            n_block = self.block_sched.get_n_block(iter)

            # Load K
            k_coords = tma_coords(
                desc_K,
                self.work.batch_idx,
                self.work.offset_k,
                self.work.actual_seqlen_k,
                n_block * self.config.TILE_N,
                self.work.head_kv_idx,
            )
            (sK,), k_ready = self.k_pipeline.producer_acquire(iter)
            async_load(sK, desc_K, k_coords, k_ready)

            # Load previous V
            if iter > 0:
                v_coords = tma_coords(
                    desc_V,
                    self.work.batch_idx,
                    self.work.offset_k,
                    self.work.actual_seqlen_k,
                    prev_n_block * self.config.TILE_N,
                    self.work.head_kv_idx,
                )
                (sV,), v_ready = self.v_pipeline.producer_acquire(iter - 1)
                async_load(sV, desc_V, v_coords, v_ready)
            prev_n_block = n_block

        # Load last V
        v_coords = tma_coords(
            desc_V,
            self.work.batch_idx,
            self.work.offset_k,
            self.work.actual_seqlen_k,
            prev_n_block * self.config.TILE_N,
            self.work.head_kv_idx,
        )
        (sV,), v_ready = self.v_pipeline.producer_acquire(self.block_sched.num_n_blocks - 1)
        async_load(sV, desc_V, v_coords, v_ready)

    @gluon.jit
    def compute(self):
        # Prologue
        self.q_pipeline.consumer_wait()

        # Mainloop
        rLSE, acc_O = self.mainloop()

        # Epilogue
        self.epilogue(rLSE, acc_O)

    @gluon.jit
    def mainloop(self):
        (sQ,) = self.q_pipeline.get_tile()

        # Create softmax scheduler
        softmax_sched = AttnSoftmaxScheduler.create(
            self.config, self.work, self.block_sched.num_n_blocks
        )

        # MMA operand layouts
        mma_o_lhs_layout: gl.constexpr = gl.DotOperandLayout(
            operand_index=0,
            parent=self.config.mma_o_layout,
            k_width=max(32 // sQ.dtype.primitive_bitwidth, 1),
        )

        # Initialize accumulators
        row_max = gl.full(
            [self.config.TILE_M], float("-inf"), gl.float32, self.config.mma_s_row_layout
        )
        row_sum_partial = gl.sum(
            gl.zeros([self.config.TILE_M, self.config.TILE_N], gl.float32, self.config.mma_s_layout)
            .reshape([self.config.TILE_M, self.config.TILE_N // 8, 4, 2])
            .sum(3),
            1,
        )
        acc_O = gl.zeros(
            [self.config.TILE_M, self.config.TILE_K], gl.float32, self.config.mma_o_layout
        )

        # The first iteration produces P without consuming a previous V.
        rP = pack_mma_operand(
            gl.zeros(
                [self.config.TILE_M, self.config.TILE_N], gl.float32, self.config.mma_s_layout
            ),
            self.v_pipeline.get_tile()[0].dtype,
            mma_o_lhs_layout,
        )
        is_skip = gl.full([], False, gl.int1)

        # Process n_block
        for iter in range(self.block_sched.num_n_blocks):
            n_block = self.block_sched.get_n_block(iter)
            is_first = iter == 0
            is_prev_skip = is_skip

            # Wait for K
            (sK,) = self.k_pipeline.consumer_wait(iter)

            # NOTE: Issue QK before PV so wait_group(1) leaves PV in flight.
            # Compute S
            acc_S = gl.zeros(
                [self.config.TILE_M, self.config.TILE_N], gl.float32, self.config.mma_s_layout
            )
            S_pending = gemm(
                acc_S,
                sQ,
                sK.permute((1, 0)),
                use_acc=False,
            )
            if self.config.IS_SPARSE:
                row_sum = gl.convert_layout(
                    gl.sum(row_sum_partial, 1), self.config.mma_s_row_layout
                )

            # Keep pending PV operands inside the branch to avoid WGMMA serialization
            if (iter != 0) & (~is_prev_skip):
                (sV,) = self.v_pipeline.consumer_wait(iter - 1)
                O_pending, rP_prev = gemm_rs(acc_O, rP, sV, lhs_layout=mma_o_lhs_layout)
                acc_S = warpgroup_mma_wait(num_outstanding=1, deps=(S_pending,))
                self.k_pipeline.consumer_release(iter)
                acc_S = self.mask_sched.apply_mask(self.config, self.work, acc_S, n_block)
                row_max_curr = gl.max(acc_S, axis=1)
                if self.config.IS_SPARSE:
                    row_skip, is_skip = softmax_sched.score_skip(
                        self.config,
                        row_max_curr,
                        row_max,
                        row_sum,
                    )
                else:
                    # Apply online softmax
                    row_max, safe_max, row_scale = softmax_sched.update_row_scale(
                        row_max, row_max_curr
                    )
                    rPlog2 = softmax_sched.compute_plog2(acc_S, row_max=safe_max)
                    rP_next = compute_p(rPlog2)
                    row_sum_partial = accumulate_row_sum(row_sum_partial, rP_next, row_scale)

                # Wait for O
                # TODO: Keep independent softmax and pack work before wait0 in SASS.
                # https://github.com/triton-lang/triton/issues/13133
                acc_O = warpgroup_mma_wait_rs(O_pending, rP_prev)
                self.v_pipeline.consumer_release(iter - 1)
            else:
                # A skipped PV still consumes its V slot
                if not is_first:
                    (sV,) = self.v_pipeline.consumer_wait(iter - 1)
                    self.v_pipeline.consumer_release(iter - 1)
                acc_S = warpgroup_mma_wait(num_outstanding=0, deps=(S_pending,))
                self.k_pipeline.consumer_release(iter)
                acc_S = self.mask_sched.apply_mask(self.config, self.work, acc_S, n_block)
                row_max_curr = gl.max(acc_S, axis=1)
                if self.config.IS_SPARSE:
                    row_skip, is_skip = softmax_sched.score_skip(
                        self.config,
                        row_max_curr,
                        row_max,
                        row_sum,
                    )
                else:
                    # Apply online softmax
                    row_max, safe_max, row_scale = softmax_sched.update_row_scale(
                        row_max, row_max_curr
                    )
                    rPlog2 = softmax_sched.compute_plog2(acc_S, row_max=safe_max)
                    rP_next = compute_p(rPlog2)
                    row_sum_partial = accumulate_row_sum(row_sum_partial, rP_next, row_scale)

            if not self.config.IS_SPARSE or not is_skip:
                if self.config.IS_SPARSE:
                    # Apply online softmax
                    row_max, safe_max, row_scale = softmax_sched.update_row_scale(
                        row_max, row_max_curr, row_skip=row_skip
                    )
                    rPlog2 = softmax_sched.compute_plog2(acc_S, row_max=safe_max)
                    rP_next = compute_p(rPlog2)
                    row_sum_partial = accumulate_row_sum(row_sum_partial, rP_next, row_scale)

                # Rescale O accumulator
                acc_O = rescale_o(acc_O, row_scale)

                # Pack P for the next iteration
                rP = pack_mma_operand(
                    rP_next, self.v_pipeline.get_tile()[0].dtype, mma_o_lhs_layout
                )
            else:
                # Initialize skipped P
                rP = gl.full(rP.shape, 0, rP.dtype, rP.type.layout)

        # Compute last O
        (sV,) = self.v_pipeline.consumer_wait(self.block_sched.num_n_blocks - 1)
        if not self.config.IS_SPARSE or not is_skip:
            O_pending, rP_prev = gemm_rs(acc_O, rP, sV, lhs_layout=mma_o_lhs_layout)
            acc_O = warpgroup_mma_wait(num_outstanding=0, deps=(O_pending,))

        row_sum = gl.convert_layout(gl.sum(row_sum_partial, 1), self.config.mma_s_row_layout)

        # Finalize softmax
        row_scale = AttnSoftmaxScheduler.finalize_scale(self.config, row_sum)
        rLSE = AttnSoftmaxScheduler.finalize_lse(self.config, row_max, row_sum)

        # Finalize rescale
        acc_O = rescale_o(acc_O, row_scale)

        return rLSE, acc_O

    @gluon.jit
    def epilogue(self, rLSE, acc_O):
        # Store LSE
        pLSE = self.ptrs_sched.make_lse_predicate(self.config, self.work)
        gLSE = self.ptrs_sched.make_lse_ptrs(self.config, self.work)
        rLSE = gl.convert_layout(rLSE, self.config.mma_o_row_layout)
        gl.store(gLSE, rLSE, mask=pLSE)

        # Reuse Q for the O epilogue
        self.q_pipeline.consumer_tail()
        (sO,) = self.q_pipeline.get_tile()
        rO = convert_layout_smem(sO, acc_O, self.config.copy_o_layout)
        pO = self.ptrs_sched.make_out_predicate(self.config, self.work)
        gO = self.ptrs_sched.make_out_ptrs(self.config, self.work)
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
        copy_o_layout=copy_o_layout,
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

    # Shared memory layouts
    sQ_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        block_shape=[desc_Q.block_type.numel // desc_Q.block_shape[-1], desc_Q.block_shape[-1]],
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

    # Allocate shared memory
    sQ = gl.allocate_shared_memory(
        element_ty=desc_Q.block_type.element_ty,
        shape=[1, desc_Q.block_type.numel // desc_Q.block_shape[-1], desc_Q.block_shape[-1]],
        layout=sQ_layout,
    )
    sK = gl.allocate_shared_memory(
        element_ty=desc_K.block_type.element_ty,
        shape=[2, desc_K.block_shape[-3], desc_K.block_shape[-1]],
        layout=sK_layout,
    )
    sV = gl.allocate_shared_memory(
        element_ty=desc_V.block_type.element_ty,
        shape=[2, desc_V.block_shape[-3], desc_V.block_shape[-1]],
        layout=sV_layout,
    )

    # Initialize pipelines
    q_pipeline = PipelineTmaAsyncSM90.create((sQ,), SINGLE_USE=True)
    k_pipeline = PipelineTmaAsyncSM90.create((sK,))
    v_pipeline = PipelineTmaAsyncSM90.create((sV,))

    # Create kernel
    kernel = FlashAttentionForwardSm90(
        config,
        work,
        block_sched,
        ptrs_sched,
        mask_sched,
        q_pipeline,
        k_pipeline,
        v_pipeline,
    )

    # Launch warp-specialized kernel
    # TODO: Pass bound methods directly to gl.warp_specialize once supported upstream.
    # https://github.com/triton-lang/triton/issues/13395
    gl.warp_specialize(
        [
            (FlashAttentionForwardSm90.compute, (kernel,)),
            (FlashAttentionForwardSm90.load, (kernel, desc_Q, desc_K, desc_V)),
        ],
        [1],
        [24],
    )

    # Invalidate barriers
    q_pipeline.invalidate()
    k_pipeline.invalidate()
    v_pipeline.invalidate()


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
        [1, TILE_M, 1, TILE_K]
        if not pack_gqa
        else [
            1,
            max(TILE_M // qhead_per_kvhead, 1),
            1,
            min(qhead_per_kvhead, TILE_M),
            TILE_K,
        ]
    )
    k_block_shape = [1, TILE_N, 1, TILE_K]
    v_block_shape = [1, TILE_N, 1, TILE_K] if seqused_k is None else [1, 1, TILE_N, 1, TILE_K]

    # Setup TMA descriptors
    desc_q = make_tma_desc(
        q.unflatten(-2, (num_heads_kv, qhead_per_kvhead)) if pack_gqa else q, q_block_shape
    )
    desc_k = make_tma_desc(k, k_block_shape)
    desc_v = make_tma_desc(
        v.flatten(0, 1) if seqused_k is not None else v,
        v_block_shape,
        ragged=seqused_k is not None,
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
        TILE_M // qhead_per_kvhead_packgqa,
        qhead_per_kvhead_packgqa,
        TILE_K,
    ]
    k_block_shape = [TILE_N, 1, TILE_K]
    v_block_shape = [1, 1, TILE_N, 1, TILE_K]

    # Setup TMA descriptors
    desc_q = make_tma_desc(q, q_block_shape, ragged=True)
    desc_k = make_tma_desc(k, k_block_shape)
    desc_v = make_tma_desc(v, v_block_shape, ragged=True)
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
