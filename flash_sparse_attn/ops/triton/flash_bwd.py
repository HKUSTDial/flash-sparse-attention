from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flash_sparse_attn.ops.triton import (
    assert_inputs,
    kernel_cache,
    utils,
    launch_grid,
    softmax,
    flash_bwd_preprocess,
    flash_bwd_postprocess,
    flash_bwd_combine,
    kernel_repr,
    autotuner,
)
from flash_sparse_attn.ops.triton.scheduler import (
    AttnBwdGridIndex,
    AttnBwdConfig,
    AttnBwdBlockScheduler,
    AttnBwdPointerScheduler,
    AttnMaskScheduler,
    SoftmaxScheduler,
)


@triton.jit
def _bwd_inner_dense_kernel(
    config: AttnBwdConfig,
    ptrs_sched: AttnBwdPointerScheduler,
    mask_sched: AttnMaskScheduler,
    softmax_sched: SoftmaxScheduler,
    q,
    k,
    v,
    lse,
    acc_dk,
    acc_dv,
    m_block,
    m_block_max,
    IS_MASK: tl.constexpr,
    MASK_SEQLEN: tl.constexpr,
    MASK_CAUSAL: tl.constexpr,
    MASK_LOCAL: tl.constexpr,
    MASK_SINK: tl.constexpr,
):
    # Compute S
    acc_s = tl.dot(k, q.T)

    if IS_MASK:
        # Apply mask to S
        acc_s = mask_sched.apply_mask(
            acc_s=acc_s,
            iter_block=m_block,
            offs_m=config.offs_m(),
            offs_n=config.offs_n(),
            MASK_SEQLEN=MASK_SEQLEN,
            MASK_CAUSAL=MASK_CAUSAL,
            MASK_LOCAL=MASK_LOCAL,
            MASK_SINK=MASK_SINK,
        )

    # Compute Plog2
    p_log2 = acc_s * config.softmax_scale_log2 - lse[None, :]

    if not config.IS_SPARSE:
        is_skip: tl.constexpr = False
    else:
        # Determine skip condition
        is_skip = softmax_sched.prob_skip(p_log2, config.get_softmax_threshold_log2(m_block))

    if not is_skip:
        # Load dO
        do = ptrs_sched.load_do(config, ptrs_sched.make_do_ptrs(config), m_block)

        # Load dPsum
        dpsum = ptrs_sched.load_dpsum(config, ptrs_sched.make_dpsum_ptrs(config), m_block)

        # Compute P
        p = softmax.exp2(p_log2).to(q.dtype)

        # Compute dV
        acc_dv += tl.dot(p, do)

        # Compute dP
        acc_dp = tl.dot(v, do.T)

        # Compute dS
        ds = p * (acc_dp - dpsum[None, :]).to(q.dtype)

        # Compute dQ
        dq = tl.dot(tl.trans(ds), k)

        # Store dQ
        ptrs_sched.store_dq(config, ptrs_sched.make_dq_accum_ptrs(config), m_block, dq)

        # Compute dK
        acc_dk += tl.dot(ds, q)

    if m_block < m_block_max - 1:
        # Load next Q
        q = ptrs_sched.load_q(config, ptrs_sched.make_q_ptrs(config), m_block + 1)

        # Load next LSE
        lse = ptrs_sched.load_lse(config, ptrs_sched.make_lse_ptrs(config), m_block + 1)

    return q, lse, acc_dk, acc_dv


@triton.jit(repr=kernel_repr.bwd_repr)
def _bwd_kernel(
    Q,
    K,
    V,
    LSELog2,
    dO,
    dPsum,
    dQaccum,
    dK,
    dV,
    WindowSizes,
    CuSeqlensQ,
    CuSeqlensK,
    SeqUsedQ,
    SeqUsedK,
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
    q_scale,
    k_scale,
    v_scale,
    head_dim,
    QHEAD_PER_KVHEAD: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    IS_LOCAL: tl.constexpr,
    IS_SPARSE: tl.constexpr,
    IS_SPLIT_QO: tl.constexpr,
    IS_QUANT: tl.constexpr,
    HAS_CU_SEQLENS_Q: tl.constexpr,
    HAS_CU_SEQLENS_K: tl.constexpr,
    HAS_SEQUSED_Q: tl.constexpr,
    HAS_SEQUSED_K: tl.constexpr,
    SEQLEN_Q_CACHE: tl.constexpr,
    SEQLEN_K_CACHE: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
):
    # Create grid index
    grid_idx = AttnBwdGridIndex.create(
        seqlen_q=seqlen_q,
        head_dim=head_dim,
        NUM_SPLITS=NUM_SPLITS,
        QHEAD_PER_KVHEAD=QHEAD_PER_KVHEAD,
        IS_SPLIT_QO=IS_SPLIT_QO,
        IS_SPT=False,
    )

    # Load window sizes
    window_size_sink, window_size_left, window_size_right, window_size_near = (
        grid_idx.load_window_sizes(WindowSizes, stride_wh, IS_LOCAL=IS_LOCAL)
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
        query_scale=q_scale,
        key_scale=k_scale,
        value_scale=v_scale,
        window_size_sink=window_size_sink,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        window_size_near=window_size_near,
        head_dim=head_dim,
        cu_seqlens_q=CuSeqlensQ,
        cu_seqlens_k=CuSeqlensK,
        seqused_q=SeqUsedQ,
        seqused_k=SeqUsedK,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        QHEAD_PER_KVHEAD=QHEAD_PER_KVHEAD,
        NUM_SPLITS=NUM_SPLITS,
        TILE_M=TILE_M,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        IS_CAUSAL=IS_CAUSAL,
        IS_LOCAL=IS_LOCAL,
        IS_SPARSE=IS_SPARSE,
        IS_SPLIT_QO=IS_SPLIT_QO,
        IS_QUANT=IS_QUANT,
        HAS_CU_SEQLENS_Q=HAS_CU_SEQLENS_Q,
        HAS_CU_SEQLENS_K=HAS_CU_SEQLENS_K,
        HAS_SEQUSED_Q=HAS_SEQUSED_Q,
        HAS_SEQUSED_K=HAS_SEQUSED_K,
    )

    # Create pointer scheduler
    ptrs_sched = AttnBwdPointerScheduler.create(
        config=config,
        Q=Q,
        K=K,
        V=V,
        LSELog2=LSELog2,
        dO=dO,
        dPsum=dPsum,
        dQaccum=dQaccum,
        dK=dK,
        dV=dV,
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
    if block_sched.is_empty():
        return

    # Initialize accumulators
    acc_dk = tl.zeros((TILE_N, TILE_K), dtype=tl.float32)
    acc_dv = tl.zeros((TILE_N, TILE_K), dtype=tl.float32)

    # Load K
    k = ptrs_sched.load_k(config, ptrs_sched.make_k_ptrs(config))

    # Load V
    v = ptrs_sched.load_v(config, ptrs_sched.make_v_ptrs(config))

    # Load Q
    q = ptrs_sched.load_q(config, ptrs_sched.make_q_ptrs(config), block_sched.m_block_min)

    # Load LSE
    lse = ptrs_sched.load_lse(config, ptrs_sched.make_lse_ptrs(config), block_sched.m_block_min)

    if IS_CAUSAL or IS_LOCAL:
        # Process m_blocks with causal masking
        m_block_mask_max = block_sched.m_block_max if IS_LOCAL else block_sched.m_block_min_no_mask
        for m_block in tl.range(block_sched.m_block_min, m_block_mask_max):
            q, lse, acc_dk, acc_dv = _bwd_inner_dense_kernel(
                config=config,
                ptrs_sched=ptrs_sched,
                mask_sched=mask_sched,
                softmax_sched=softmax_sched,
                q=q,
                k=k,
                v=v,
                lse=lse,
                acc_dk=acc_dk,
                acc_dv=acc_dv,
                m_block=m_block,
                m_block_max=block_sched.m_block_max,
                IS_MASK=True,
                MASK_SEQLEN=True,
                MASK_CAUSAL=IS_CAUSAL,
                MASK_LOCAL=IS_LOCAL,
                MASK_SINK=IS_LOCAL,
            )

    if not IS_LOCAL and block_sched.m_block_min_no_mask < block_sched.m_block_max:
        # Process m_blocks without masking
        for m_block in tl.range(block_sched.m_block_min_no_mask, block_sched.m_block_max):
            q, lse, acc_dk, acc_dv = _bwd_inner_dense_kernel(
                config=config,
                ptrs_sched=ptrs_sched,
                mask_sched=mask_sched,
                softmax_sched=softmax_sched,
                q=q,
                k=k,
                v=v,
                lse=lse,
                acc_dk=acc_dk,
                acc_dv=acc_dv,
                m_block=m_block,
                m_block_max=block_sched.m_block_max,
                IS_MASK=False,
                MASK_SEQLEN=False,
                MASK_CAUSAL=False,
                MASK_LOCAL=False,
                MASK_SINK=False,
            )

    if IS_LOCAL:
        if block_sched.m_block_window_min < block_sched.m_block_window_min_no_mask:
            # Load Q
            q = ptrs_sched.load_q(
                config, ptrs_sched.make_q_ptrs(config), block_sched.m_block_window_min
            )

            # Load LSE
            lse = ptrs_sched.load_lse(
                config, ptrs_sched.make_lse_ptrs(config), block_sched.m_block_window_min
            )

            # Process m_blocks with local right masking
            for m_block in tl.range(
                block_sched.m_block_window_min,
                block_sched.m_block_window_min_no_mask,
            ):
                q, lse, acc_dk, acc_dv = _bwd_inner_dense_kernel(
                    config=config,
                    ptrs_sched=ptrs_sched,
                    mask_sched=mask_sched,
                    softmax_sched=softmax_sched,
                    q=q,
                    k=k,
                    v=v,
                    lse=lse,
                    acc_dk=acc_dk,
                    acc_dv=acc_dv,
                    m_block=m_block,
                    m_block_max=block_sched.m_block_window_max,
                    IS_MASK=True,
                    MASK_SEQLEN=True,
                    MASK_CAUSAL=False,
                    MASK_LOCAL=True,
                    MASK_SINK=False,
                )

        # Process m_blocks without masking
        if block_sched.m_block_window_min_no_mask < block_sched.m_block_window_max_no_mask:
            for m_block in tl.range(
                block_sched.m_block_window_min_no_mask,
                block_sched.m_block_window_max_no_mask,
            ):
                q, lse, acc_dk, acc_dv = _bwd_inner_dense_kernel(
                    config=config,
                    ptrs_sched=ptrs_sched,
                    mask_sched=mask_sched,
                    softmax_sched=softmax_sched,
                    q=q,
                    k=k,
                    v=v,
                    lse=lse,
                    acc_dk=acc_dk,
                    acc_dv=acc_dv,
                    m_block=m_block,
                    m_block_max=block_sched.m_block_window_max,
                    IS_MASK=False,
                    MASK_SEQLEN=True,
                    MASK_CAUSAL=False,
                    MASK_LOCAL=False,
                    MASK_SINK=False,
                )

        # Process m_blocks with local left masking
        if block_sched.m_block_window_max_no_mask < block_sched.m_block_window_max:
            for m_block in tl.range(
                block_sched.m_block_window_max_no_mask,
                block_sched.m_block_window_max,
            ):
                q, lse, acc_dk, acc_dv = _bwd_inner_dense_kernel(
                    config=config,
                    ptrs_sched=ptrs_sched,
                    mask_sched=mask_sched,
                    softmax_sched=softmax_sched,
                    q=q,
                    k=k,
                    v=v,
                    lse=lse,
                    acc_dk=acc_dk,
                    acc_dv=acc_dv,
                    m_block=m_block,
                    m_block_max=block_sched.m_block_window_max,
                    IS_MASK=True,
                    MASK_SEQLEN=True,
                    MASK_CAUSAL=False,
                    MASK_LOCAL=True,
                    MASK_SINK=False,
                )

        if block_sched.m_block_sink_max > block_sched.m_block_sink_min:
            # Load Q
            q = ptrs_sched.load_q(
                config, ptrs_sched.make_q_ptrs(config), block_sched.m_block_sink_min
            )

            # Load LSE
            lse = ptrs_sched.load_lse(
                config, ptrs_sched.make_lse_ptrs(config), block_sched.m_block_sink_min
            )

            # Process m_blocks with pefix-sink masking
            for m_block in tl.range(
                block_sched.m_block_sink_min,
                block_sched.m_block_sink_max,
            ):
                q, lse, acc_dk, acc_dv = _bwd_inner_dense_kernel(
                    config=config,
                    ptrs_sched=ptrs_sched,
                    mask_sched=mask_sched,
                    softmax_sched=softmax_sched,
                    q=q,
                    k=k,
                    v=v,
                    lse=lse,
                    acc_dk=acc_dk,
                    acc_dv=acc_dv,
                    m_block=m_block,
                    m_block_max=block_sched.m_block_sink_max,
                    IS_MASK=True,
                    MASK_SEQLEN=True,
                    MASK_CAUSAL=False,
                    MASK_LOCAL=True,
                    MASK_SINK=True,
                )

    # Store dV
    ptrs_sched.store_dv(config, ptrs_sched.make_dv_ptrs(config), acc_dv)

    # Scale dK
    acc_dk = acc_dk * softmax_scale

    # Store dK
    ptrs_sched.store_dk(config, ptrs_sched.make_dk_ptrs(config), acc_dk)


_bwd_kernel_autotuned = None


def _get_autotuned_kernel():
    global _bwd_kernel_autotuned
    if _bwd_kernel_autotuned is None:
        autotuned = autotuner.make_bwd_autotuned_kernel(_bwd_kernel)
        _bwd_kernel_autotuned = autotuner.AutotunedKernel(autotuned)
    return _bwd_kernel_autotuned


def _flash_attn_backward(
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
    is_quant: bool = False,
    softmax_scale: Optional[float] = None,
    window_sizes: Optional[torch.Tensor] = None,
    softmax_threshold: Optional[float] = None,
    num_splits: Optional[int] = None,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    is_autotune: bool = True,
    skip_checks: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = q.device
    num_SMs = utils.get_device_num_sms(device)
    batch_size, seqlen_q, num_heads_q, head_dim = q.shape
    _, seqlen_k, num_heads_kv, _ = k.shape
    softmax_scale = softmax_scale if softmax_scale is not None else 1.0 / (head_dim**0.5)
    qhead_per_kvhead = num_heads_q // num_heads_kv
    if is_local and window_sizes is None:
        window_sizes = utils.window_sizes_heuristic(seqlen_k, num_heads_kv, device)
    if softmax_threshold is None:
        softmax_threshold = 1.0 if is_sparse else 0.0

    # Assert the validity of inputs
    if not skip_checks:
        assert_inputs.assert_bwd_inputs(
            q=q,
            k=k,
            v=v,
            out=out,
            lse=lse,
            dout=dout,
            window_sizes=window_sizes,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            seqused_k=seqused_k,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            device=device,
        )

    if (
        not is_autotune and is_causal and not (is_local or is_quant or is_split_qo)
        and batch_size == 1 and num_heads_q == 32 and num_heads_kv == 8 and head_dim == 128
        and seqlen_q == seqlen_k and seqlen_q in (1024, 2048, 4096, 8192, 16384, 32768)
        and softmax_scale in (128**-0.5, 1.0 / (128**0.5))
        and softmax_threshold == (1.0 if is_sparse else 0.0)
        and all(x is None for x in (window_sizes, num_splits, q_scale, k_scale, v_scale,
                                    seqused_k, tile_m, tile_n, num_warps, num_stages))
        and all(x.dtype == torch.bfloat16 and x.device == device and x.is_contiguous()
                for x in (q, k, v, out, dout))
        and lse.is_contiguous() and lse.dtype == torch.float32
        and utils.is_gfx936_triton37(device)
    ):
        from .hygon_backward import causal_backward

        with torch.cuda.device(device):
            return causal_backward(q, k, v, out, lse, dout, is_sparse)

    # Setup launch configuration
    TILE_K = max(triton.next_power_of_2(head_dim), 32)
    seqlen_q_cache = autotuner.get_seqlen_bucket(seqlen_q)
    seqlen_k_cache = autotuner.get_seqlen_bucket(seqlen_k)
    kernel_name = f"bwd{'_split' if is_split_qo else ''}"
    launch_config = None
    if not is_autotune:
        kernel = _bwd_kernel
        TILE_M = tile_m if tile_m is not None else 64
        TILE_N = tile_n if tile_n is not None else 128
        num_warps = num_warps if num_warps is not None else 8
        num_stages = num_stages if num_stages is not None else 1
        num_ctas = 1
    else:
        launch_config = kernel_cache._launch_config_cache.load(
            device=device,
            kernel_name=kernel_name,
            seqlen_q=seqlen_q_cache,
            seqlen_k=seqlen_k_cache,
            qhead_per_kvhead=qhead_per_kvhead,
            pack_gqa=False,
            is_causal=is_causal,
            is_local=is_local,
            is_quant=is_quant,
            tile_k=TILE_K,
        )
        if launch_config is not None:
            kernel = _bwd_kernel
            TILE_M, TILE_N, num_warps, num_stages, num_ctas = launch_config
        else:
            kernel = _get_autotuned_kernel()
            # Placeholder for pre-launch computations
            TILE_M = 64
            TILE_N = 128
            num_warps = num_stages = num_ctas = None
    if is_split_qo and num_splits is None:
        num_splits = utils.num_splits_heuristic(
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
    # On gfx936, atomically accumulating multiple query heads in BF16 loses
    # precision. Round only after every head has contributed to dK and dV.
    accum_dtype = dout.dtype
    if dout.dtype == torch.bfloat16 and qhead_per_kvhead > 1 and not is_split_qo and utils.is_gfx936(device):
        accum_dtype = torch.float32
    dk = torch.zeros_like(k, dtype=accum_dtype)
    dv = torch.zeros_like(v, dtype=accum_dtype)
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
    flash_bwd_preprocess._flash_attn_bwd_preprocess(
        out=out,
        dout=dout,
        dpsum=dpsum,
        lse=lse,
        lse_log2=lse_log2,
        dq_accum=dq_accum,
        padded_tile_m=TILE_M,
    )

    # Get the grid for the kernel launch
    grid = launch_grid.get_bwd_grid(
        seqlen_k=seqlen_k,
        num_heads_q=num_heads_q,
        batch_size=batch_size,
        num_splits=num_splits,
    )

    triton.set_allocator(utils.alloc_fn)

    kernel[grid](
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
        q_scale,
        k_scale,
        v_scale,
        head_dim,
        QHEAD_PER_KVHEAD=qhead_per_kvhead,
        NUM_SPLITS=num_splits,
        IS_CAUSAL=is_causal,
        IS_LOCAL=is_local,
        IS_SPARSE=is_sparse,
        IS_SPLIT_QO=is_split_qo and num_splits > 1,
        IS_QUANT=is_quant,
        HAS_CU_SEQLENS_Q=False,
        HAS_CU_SEQLENS_K=False,
        HAS_SEQUSED_Q=False,
        HAS_SEQUSED_K=seqused_k is not None,
        SEQLEN_Q_CACHE=seqlen_q_cache,
        SEQLEN_K_CACHE=seqlen_k_cache,
        TILE_M=TILE_M,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        num_warps=num_warps,
        num_stages=num_stages,
        num_ctas=num_ctas,
    )

    if is_autotune and launch_config is None:
        best_config = _get_autotuned_kernel().best_config
        if best_config is not None:
            kernel_cache._launch_config_cache.store(
                config=(
                    best_config.kwargs["TILE_M"],
                    best_config.kwargs["TILE_N"],
                    best_config.num_warps,
                    best_config.num_stages,
                    best_config.num_ctas,
                ),
                device=device,
                kernel_name=kernel_name,
                seqlen_q=seqlen_q_cache,
                seqlen_k=seqlen_k_cache,
                qhead_per_kvhead=qhead_per_kvhead,
                pack_gqa=False,
                is_causal=is_causal,
                is_local=is_local,
                is_quant=is_quant,
                tile_k=TILE_K,
            )

    # Postprocess dQ
    flash_bwd_postprocess._flash_attn_bwd_postprocess(
        dq_accum=dq_accum,
        dq=dq,
        scale=softmax_scale,
        padded_tile_m=TILE_M,
    )

    if is_split_qo:
        # Combine partial dK and dV
        flash_bwd_combine._flash_attn_bwd_combine(
            dk_partial=dk_partial,
            dv_partial=dv_partial,
            dk=dk,
            dv=dv,
            seqused_k=seqused_k,
            padded_tile_n=TILE_N,
        )

    return dq, dk.to(dout.dtype), dv.to(dout.dtype)


def _flash_attn_varlen_backward(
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
    is_quant: bool = False,
    softmax_scale: float = None,
    window_sizes: Optional[torch.Tensor] = None,
    softmax_threshold: Optional[float] = None,
    num_splits: Optional[int] = None,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    is_autotune: bool = True,
    skip_checks: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = q.device
    num_SMs = utils.get_device_num_sms(device)
    total_q, num_heads_q, head_dim = q.shape
    total_k, num_heads_kv, _ = k.shape
    batch_size = cu_seqlens_q.shape[0] - 1
    seqlen_q = max_seqlen_q
    seqlen_k = max_seqlen_k
    softmax_scale = softmax_scale if softmax_scale is not None else 1.0 / (head_dim**0.5)
    qhead_per_kvhead = num_heads_q // num_heads_kv
    if is_local and window_sizes is None:
        window_sizes = utils.window_sizes_heuristic(seqlen_k, num_heads_kv, device)
    if softmax_threshold is None:
        softmax_threshold = 1.0 if is_sparse else 0.0

    # Assert the validity of inputs
    if not skip_checks:
        assert_inputs.assert_bwd_inputs(
            q=q,
            k=k,
            v=v,
            out=out,
            lse=lse,
            dout=dout,
            window_sizes=window_sizes,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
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
    TILE_K = max(triton.next_power_of_2(head_dim), 32)
    seqlen_q_cache = autotuner.get_seqlen_bucket(seqlen_q)
    seqlen_k_cache = autotuner.get_seqlen_bucket(seqlen_k)
    kernel_name = f"bwd{'_split' if is_split_qo else ''}"
    launch_config = None
    if not is_autotune:
        kernel = _bwd_kernel
        TILE_M = tile_m if tile_m is not None else 64
        TILE_N = tile_n if tile_n is not None else 128
        num_warps = num_warps if num_warps is not None else 8
        num_stages = num_stages if num_stages is not None else 1
        num_ctas = 1
    else:
        launch_config = kernel_cache._launch_config_cache.load(
            device=device,
            kernel_name=kernel_name,
            seqlen_q=seqlen_q_cache,
            seqlen_k=seqlen_k_cache,
            qhead_per_kvhead=qhead_per_kvhead,
            pack_gqa=False,
            is_causal=is_causal,
            is_local=is_local,
            is_quant=is_quant,
            tile_k=TILE_K,
        )
        if launch_config is not None:
            kernel = _bwd_kernel
            TILE_M, TILE_N, num_warps, num_stages, num_ctas = launch_config
        else:
            kernel = _get_autotuned_kernel()
            # Placeholder for pre-launch computations
            TILE_M = 64
            TILE_N = 128
            num_warps = num_stages = num_ctas = None
    if is_split_qo and num_splits is None:
        num_splits = utils.num_splits_heuristic(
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
    # On gfx936, atomically accumulating multiple query heads in BF16 loses
    # precision. Round only after every head has contributed to dK and dV.
    accum_dtype = dout.dtype
    if dout.dtype == torch.bfloat16 and qhead_per_kvhead > 1 and not is_split_qo and utils.is_gfx936(device):
        accum_dtype = torch.float32
    dk = torch.zeros_like(k, dtype=accum_dtype)
    dv = torch.zeros_like(v, dtype=accum_dtype)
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
    flash_bwd_preprocess._flash_attn_bwd_preprocess(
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
    grid = launch_grid.get_bwd_grid(
        seqlen_k=seqlen_k,
        num_heads_q=num_heads_q,
        batch_size=batch_size,
        num_splits=num_splits,
    )

    triton.set_allocator(utils.alloc_fn)

    # Launch the kernel
    kernel[grid](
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
        q_scale,
        k_scale,
        v_scale,
        head_dim,
        QHEAD_PER_KVHEAD=qhead_per_kvhead,
        NUM_SPLITS=num_splits,
        IS_CAUSAL=is_causal,
        IS_LOCAL=is_local,
        IS_SPARSE=is_sparse,
        IS_SPLIT_QO=is_split_qo and num_splits > 1,
        IS_QUANT=is_quant,
        HAS_CU_SEQLENS_Q=True,
        HAS_CU_SEQLENS_K=True,
        HAS_SEQUSED_Q=seqused_q is not None,
        HAS_SEQUSED_K=seqused_k is not None,
        SEQLEN_Q_CACHE=seqlen_q_cache,
        SEQLEN_K_CACHE=seqlen_k_cache,
        TILE_M=TILE_M,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        num_warps=num_warps,
        num_stages=num_stages,
        num_ctas=num_ctas,
    )

    if is_autotune and launch_config is None:
        best_config = _get_autotuned_kernel().best_config
        if best_config is not None:
            kernel_cache._launch_config_cache.store(
                config=(
                    best_config.kwargs["TILE_M"],
                    best_config.kwargs["TILE_N"],
                    best_config.num_warps,
                    best_config.num_stages,
                    best_config.num_ctas,
                ),
                device=device,
                kernel_name=kernel_name,
                seqlen_q=seqlen_q_cache,
                seqlen_k=seqlen_k_cache,
                qhead_per_kvhead=qhead_per_kvhead,
                pack_gqa=False,
                is_causal=is_causal,
                is_local=is_local,
                is_quant=is_quant,
                tile_k=TILE_K,
            )

    # Postprocess dQ
    flash_bwd_postprocess._flash_attn_bwd_postprocess(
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
        flash_bwd_combine._flash_attn_bwd_combine(
            dk_partial=dk_partial,
            dv_partial=dv_partial,
            dk=dk,
            dv=dv,
            cu_seqlens_k=cu_seqlens_k,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
            padded_tile_n=TILE_N,
        )

    return dq, dk.to(dout.dtype), dv.to(dout.dtype)
