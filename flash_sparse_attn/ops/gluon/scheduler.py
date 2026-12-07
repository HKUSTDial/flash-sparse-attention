# Copyright (c) 2026, Jingze Shi.
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import _aggregate as aggregate

from flash_sparse_attn.ops.gluon.seqlen_info import (
    get_seqlen_info_qk,
    get_softmax_threshold,
    offset_batch_Q,
    offset_batch_K,
    make_ptrs,
    make_pack_gqa_ptrs,
    make_seqlen_predicate,
)
from flash_sparse_attn.ops.gluon.block_info import (
    get_n_block_min_max,
    get_m_block_min_max,
    get_n_block_max_no_causal_local_mask,
    get_m_block_min_no_causal_local_mask,
    get_n_block_min_before_local_mask,
    get_m_block_max_before_local_mask,
)
from flash_sparse_attn.ops.gluon.mask import apply_mask
from flash_sparse_attn.ops.gluon.softmax import (
    online_softmax,
    score_skip,
    prob_skip,
    rescale_o,
    finalize,
    reduce_pred,
)


@aggregate
class AttnFwdGridIndex:
    m_block: gl.tensor
    batch_idx: gl.tensor
    head_idx: gl.tensor
    head_kv_idx: gl.tensor
    split_idx: gl.tensor

    @gluon.constexpr_function
    def __init__(self, m_block, batch_idx, head_idx, head_kv_idx, split_idx):
        self.m_block = m_block
        self.batch_idx = batch_idx
        self.head_idx = head_idx
        self.head_kv_idx = head_kv_idx
        self.split_idx = split_idx

    @staticmethod
    @gluon.jit
    def create(
        seqlen_k: gl.tensor = None,
        head_dim: gl.tensor = None,
        NUM_SPLITS: gl.constexpr = None,
        QHEAD_PER_KVHEAD: gl.constexpr = None,
        PACK_GQA: gl.constexpr = False,
        IS_SPLIT_KV: gl.constexpr = False,
        IS_LPT: gl.constexpr = False,
    ) -> "AttnFwdGridIndex":
        """
        Decode the forward program IDs into attention grid indices.

        :param seqlen_k: sequence length of the key
        :type seqlen_k: tensor
        :param head_dim: attention head dimension
        :type head_dim: tensor
        :param NUM_SPLITS: number of KV splits
        :type NUM_SPLITS: int
        :param QHEAD_PER_KVHEAD: ratio of query heads to key/value heads
        :type QHEAD_PER_KVHEAD: int
        :param PACK_GQA: boolean flag indicating if packed GQA is enabled
        :type PACK_GQA: bool
        :param IS_SPLIT_KV: boolean flag indicating if the KV range is split
        :type IS_SPLIT_KV: bool
        :param IS_LPT: reverse M blocks within head groups
        :type IS_LPT: bool

        :return: forward grid indices for the current program
        """
        batch_split_idx = gl.program_id(2)
        if IS_SPLIT_KV:
            batch_idx = batch_split_idx // NUM_SPLITS
            split_idx = batch_split_idx % NUM_SPLITS
        else:
            batch_idx = batch_split_idx
            split_idx = gl.to_tensor(0)
        if IS_LPT:
            gl.static_assert(
                seqlen_k is not None and head_dim is not None,
                "LPT requires seqlen_k and head_dim",
            )
            num_m_blocks = gl.num_programs(0)
            num_heads = gl.num_programs(1)
            num_batches = gl.num_programs(2) // NUM_SPLITS if IS_SPLIT_KV else gl.num_programs(2)
            tile_idx = gl.program_id(0) + num_m_blocks * (gl.program_id(1) + num_heads * batch_idx)
            capacity = gl.maximum((50 * 1024 * 1024) // gl.maximum(seqlen_k * head_dim * 4, 1), 1)
            log2_capacity = gl.inline_asm_elementwise(
                "bfind.u32 $0, $1;",
                constraints="=r,r",
                args=[capacity],
                dtype=gl.int32,
                is_pure=True,
                pack=1,
            )
            swizzle = 1 << log2_capacity
            group_idx = tile_idx // (swizzle * num_m_blocks)
            within_group = tile_idx % (swizzle * num_m_blocks)
            group_heads = gl.where(
                group_idx < num_heads * num_batches // swizzle,
                swizzle,
                gl.maximum(num_heads * num_batches % swizzle, 1),
            )
            head_batch_idx = group_idx * swizzle + within_group % group_heads
            m_block = num_m_blocks - 1 - within_group // group_heads
            head_idx = head_batch_idx % num_heads
            return AttnFwdGridIndex(
                m_block,
                head_batch_idx // num_heads,
                head_idx,
                head_idx if PACK_GQA else head_idx // QHEAD_PER_KVHEAD,
                split_idx,
            )
        else:
            m_block = gl.program_id(0)
            head_idx = gl.program_id(1)
            head_kv_idx = head_idx if PACK_GQA else head_idx // QHEAD_PER_KVHEAD
            return AttnFwdGridIndex(
                m_block,
                batch_idx,
                head_idx,
                head_kv_idx,
                split_idx,
            )

    @gluon.jit
    def load_window_sizes(
        self,
        window_sizes: gl.tensor,
        stride_wh: gl.tensor,
        IS_LOCAL: gl.constexpr,
    ) -> tuple[gl.tensor, gl.tensor, gl.tensor, gl.tensor]:
        """
        Load the local-attention window sizes for the current KV head.

        :param window_sizes: base pointer to per-head window sizes
        :type window_sizes: tensor
        :param stride_wh: stride between window-size records for adjacent heads
        :type stride_wh: tensor
        :param IS_LOCAL: boolean flag indicating if local attention is enabled
        :type IS_LOCAL: bool

        :return window_size_sink: prefix-sink token count
        :return window_size_left: distant local band token count
        :return window_size_right: gap token count after the near-diagonal window
        :return window_size_near: near-diagonal local token count
        """
        if IS_LOCAL:
            window_size_sink = gl.load(window_sizes + self.head_kv_idx * stride_wh)
            window_size_left = gl.load(window_sizes + self.head_kv_idx * stride_wh + 1)
            window_size_right = gl.load(window_sizes + self.head_kv_idx * stride_wh + 2)
            window_size_near = gl.load(window_sizes + self.head_kv_idx * stride_wh + 3)
        else:
            window_size_sink = gl.to_tensor(0)
            window_size_left = gl.to_tensor(0)
            window_size_right = gl.to_tensor(0)
            window_size_near = gl.to_tensor(0)
        return window_size_sink, window_size_left, window_size_right, window_size_near


@aggregate
class AttnBwdGridIndex:
    n_block: gl.tensor
    batch_idx: gl.tensor
    head_idx: gl.tensor
    head_kv_idx: gl.tensor
    split_idx: gl.tensor

    @gluon.constexpr_function
    def __init__(self, n_block, batch_idx, head_idx, head_kv_idx, split_idx):
        self.n_block = n_block
        self.batch_idx = batch_idx
        self.head_idx = head_idx
        self.head_kv_idx = head_kv_idx
        self.split_idx = split_idx

    @staticmethod
    @gluon.jit
    def create(
        seqlen_q: gl.tensor = None,
        head_dim: gl.tensor = None,
        NUM_SPLITS: gl.constexpr = None,
        QHEAD_PER_KVHEAD: gl.constexpr = None,
        IS_SPLIT_QO: gl.constexpr = False,
        IS_LPT: gl.constexpr = False,
    ) -> "AttnBwdGridIndex":
        """
        Decode the backward program IDs into attention grid indices.

        :param seqlen_q: sequence length of the query
        :type seqlen_q: tensor
        :param head_dim: attention head dimension
        :type head_dim: tensor
        :param NUM_SPLITS: number of QO splits
        :type NUM_SPLITS: int
        :param QHEAD_PER_KVHEAD: ratio of query heads to key/value heads
        :type QHEAD_PER_KVHEAD: int
        :param IS_SPLIT_QO: boolean flag indicating if the QO range is split
        :type IS_SPLIT_QO: bool
        :param IS_LPT: reverse N blocks within head groups
        :type IS_LPT: bool

        :return: backward grid indices for the current program
        """
        batch_split_idx = gl.program_id(2)
        if IS_SPLIT_QO:
            batch_idx = batch_split_idx // NUM_SPLITS
            split_idx = batch_split_idx % NUM_SPLITS
        else:
            batch_idx = batch_split_idx
            split_idx = gl.to_tensor(0)
        if IS_LPT:
            gl.static_assert(
                seqlen_q is not None and head_dim is not None,
                "LPT requires seqlen_q and head_dim",
            )
            num_n_blocks = gl.num_programs(0)
            num_heads = gl.num_programs(1)
            num_batches = gl.num_programs(2) // NUM_SPLITS if IS_SPLIT_QO else gl.num_programs(2)
            tile_idx = gl.program_id(0) + num_n_blocks * (gl.program_id(1) + num_heads * batch_idx)
            capacity = gl.maximum((50 * 1024 * 1024) // gl.maximum(seqlen_q * head_dim * 8, 1), 1)
            log2_capacity = gl.inline_asm_elementwise(
                "bfind.u32 $0, $1;",
                constraints="=r,r",
                args=[capacity],
                dtype=gl.int32,
                is_pure=True,
                pack=1,
            )
            swizzle = 1 << log2_capacity
            group_idx = tile_idx // (swizzle * num_n_blocks)
            within_group = tile_idx % (swizzle * num_n_blocks)
            group_heads = gl.where(
                group_idx < num_heads * num_batches // swizzle,
                swizzle,
                gl.maximum(num_heads * num_batches % swizzle, 1),
            )
            head_batch_idx = group_idx * swizzle + within_group % group_heads
            n_block = within_group // group_heads
            head_idx = head_batch_idx % num_heads
            return AttnBwdGridIndex(
                n_block,
                head_batch_idx // num_heads,
                head_idx,
                head_idx // QHEAD_PER_KVHEAD,
                split_idx,
            )
        else:
            n_block = gl.program_id(0)
            head_idx = gl.program_id(1)
            head_kv_idx = head_idx // QHEAD_PER_KVHEAD
            return AttnBwdGridIndex(
                n_block,
                batch_idx,
                head_idx,
                head_kv_idx,
                split_idx,
            )

    @gluon.jit
    def load_window_sizes(
        self,
        window_sizes: gl.tensor,
        stride_wh: gl.tensor,
        IS_LOCAL: gl.constexpr,
    ) -> tuple[gl.tensor, gl.tensor, gl.tensor, gl.tensor]:
        """
        Load the local-attention window sizes for the current KV head.

        :param window_sizes: base pointer to per-head window sizes
        :type window_sizes: tensor
        :param stride_wh: stride between window-size records for adjacent heads
        :type stride_wh: tensor
        :param IS_LOCAL: boolean flag indicating if local attention is enabled
        :type IS_LOCAL: bool

        :return window_size_sink: prefix-sink token count
        :return window_size_left: distant local band token count
        :return window_size_right: gap token count after the near-diagonal window
        :return window_size_near: near-diagonal local token count
        """
        if IS_LOCAL:
            window_size_sink = gl.load(window_sizes + self.head_kv_idx * stride_wh)
            window_size_left = gl.load(window_sizes + self.head_kv_idx * stride_wh + 1)
            window_size_right = gl.load(window_sizes + self.head_kv_idx * stride_wh + 2)
            window_size_near = gl.load(window_sizes + self.head_kv_idx * stride_wh + 3)
        else:
            window_size_sink = gl.to_tensor(0)
            window_size_left = gl.to_tensor(0)
            window_size_right = gl.to_tensor(0)
            window_size_near = gl.to_tensor(0)
        return window_size_sink, window_size_left, window_size_right, window_size_near


@aggregate
class AttnFwdConfig:
    batch_idx: gl.tensor
    head_idx: gl.tensor
    head_kv_idx: gl.tensor
    split_idx: gl.tensor
    m_block: gl.tensor
    softmax_scale: gl.tensor
    softmax_scale_log2: gl.tensor
    softmax_threshold: gl.tensor
    value_scale: gl.tensor
    seqlen_q: gl.tensor
    seqlen_k: gl.tensor
    actual_seqlen_q: gl.tensor
    actual_seqlen_k: gl.tensor
    offset_q: gl.tensor
    offset_k: gl.tensor
    padded_offset_q: gl.tensor
    padded_offset_k: gl.tensor
    window_size_sink: gl.tensor
    window_size_left: gl.tensor
    window_size_right: gl.tensor
    window_size_near: gl.tensor
    head_dim: gl.tensor
    copy_q_layout: gl.constexpr
    copy_k_layout: gl.constexpr
    copy_v_layout: gl.constexpr
    copy_o_layout: gl.constexpr
    copy_q_row_layout: gl.constexpr
    copy_q_col_layout: gl.constexpr
    copy_k_row_layout: gl.constexpr
    copy_k_col_layout: gl.constexpr
    copy_v_row_layout: gl.constexpr
    copy_v_col_layout: gl.constexpr
    copy_o_row_layout: gl.constexpr
    copy_o_col_layout: gl.constexpr
    mma_s_layout: gl.constexpr
    mma_o_layout: gl.constexpr
    mma_s_row_layout: gl.constexpr
    mma_s_col_layout: gl.constexpr
    mma_o_row_layout: gl.constexpr
    mma_o_col_layout: gl.constexpr
    PACK_GQA: gl.constexpr
    QHEAD_PER_KVHEAD_PACKGQA: gl.constexpr
    NUM_SPLITS: gl.constexpr
    TILE_M: gl.constexpr
    TILE_N: gl.constexpr
    TILE_K: gl.constexpr
    IS_CAUSAL: gl.constexpr
    IS_LOCAL: gl.constexpr
    IS_SPARSE: gl.constexpr
    IS_SPLIT_KV: gl.constexpr
    HAS_CU_SEQLENS_Q: gl.constexpr
    HAS_CU_SEQLENS_K: gl.constexpr
    HAS_SEQUSED_Q: gl.constexpr
    HAS_SEQUSED_K: gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self,
        batch_idx,
        head_idx,
        head_kv_idx,
        split_idx,
        m_block,
        softmax_scale,
        softmax_scale_log2,
        softmax_threshold,
        value_scale,
        seqlen_q,
        seqlen_k,
        actual_seqlen_q,
        actual_seqlen_k,
        offset_q,
        offset_k,
        padded_offset_q,
        padded_offset_k,
        window_size_sink,
        window_size_left,
        window_size_right,
        window_size_near,
        head_dim,
        copy_q_layout,
        copy_k_layout,
        copy_v_layout,
        copy_o_layout,
        copy_q_row_layout,
        copy_q_col_layout,
        copy_k_row_layout,
        copy_k_col_layout,
        copy_v_row_layout,
        copy_v_col_layout,
        copy_o_row_layout,
        copy_o_col_layout,
        mma_s_layout,
        mma_o_layout,
        mma_s_row_layout,
        mma_s_col_layout,
        mma_o_row_layout,
        mma_o_col_layout,
        PACK_GQA,
        QHEAD_PER_KVHEAD_PACKGQA,
        NUM_SPLITS,
        TILE_M,
        TILE_N,
        TILE_K,
        IS_CAUSAL,
        IS_LOCAL,
        IS_SPARSE,
        IS_SPLIT_KV,
        HAS_CU_SEQLENS_Q,
        HAS_CU_SEQLENS_K,
        HAS_SEQUSED_Q,
        HAS_SEQUSED_K,
    ):
        self.batch_idx = batch_idx
        self.head_idx = head_idx
        self.head_kv_idx = head_kv_idx
        self.split_idx = split_idx
        self.m_block = m_block
        self.softmax_scale = softmax_scale
        self.softmax_scale_log2 = softmax_scale_log2
        self.softmax_threshold = softmax_threshold
        self.value_scale = value_scale
        self.seqlen_q = seqlen_q
        self.seqlen_k = seqlen_k
        self.actual_seqlen_q = actual_seqlen_q
        self.actual_seqlen_k = actual_seqlen_k
        self.offset_q = offset_q
        self.offset_k = offset_k
        self.padded_offset_q = padded_offset_q
        self.padded_offset_k = padded_offset_k
        self.window_size_sink = window_size_sink
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.window_size_near = window_size_near
        self.head_dim = head_dim
        self.copy_q_layout = gl.constexpr(copy_q_layout)
        self.copy_k_layout = gl.constexpr(copy_k_layout)
        self.copy_v_layout = gl.constexpr(copy_v_layout)
        self.copy_o_layout = gl.constexpr(copy_o_layout)
        self.copy_q_row_layout = gl.constexpr(copy_q_row_layout)
        self.copy_q_col_layout = gl.constexpr(copy_q_col_layout)
        self.copy_k_row_layout = gl.constexpr(copy_k_row_layout)
        self.copy_k_col_layout = gl.constexpr(copy_k_col_layout)
        self.copy_v_row_layout = gl.constexpr(copy_v_row_layout)
        self.copy_v_col_layout = gl.constexpr(copy_v_col_layout)
        self.copy_o_row_layout = gl.constexpr(copy_o_row_layout)
        self.copy_o_col_layout = gl.constexpr(copy_o_col_layout)
        self.mma_s_layout = gl.constexpr(mma_s_layout)
        self.mma_o_layout = gl.constexpr(mma_o_layout)
        self.mma_s_row_layout = gl.constexpr(mma_s_row_layout)
        self.mma_s_col_layout = gl.constexpr(mma_s_col_layout)
        self.mma_o_row_layout = gl.constexpr(mma_o_row_layout)
        self.mma_o_col_layout = gl.constexpr(mma_o_col_layout)
        self.PACK_GQA = gl.constexpr(PACK_GQA)
        self.QHEAD_PER_KVHEAD_PACKGQA = gl.constexpr(QHEAD_PER_KVHEAD_PACKGQA)
        self.NUM_SPLITS = gl.constexpr(NUM_SPLITS)
        self.TILE_M = gl.constexpr(TILE_M)
        self.TILE_N = gl.constexpr(TILE_N)
        self.TILE_K = gl.constexpr(TILE_K)
        self.IS_CAUSAL = gl.constexpr(IS_CAUSAL)
        self.IS_LOCAL = gl.constexpr(IS_LOCAL)
        self.IS_SPARSE = gl.constexpr(IS_SPARSE)
        self.IS_SPLIT_KV = gl.constexpr(IS_SPLIT_KV)
        self.HAS_CU_SEQLENS_Q = gl.constexpr(HAS_CU_SEQLENS_Q)
        self.HAS_CU_SEQLENS_K = gl.constexpr(HAS_CU_SEQLENS_K)
        self.HAS_SEQUSED_Q = gl.constexpr(HAS_SEQUSED_Q)
        self.HAS_SEQUSED_K = gl.constexpr(HAS_SEQUSED_K)

    @staticmethod
    @gluon.jit
    def create(
        batch_idx: gl.tensor,
        head_idx: gl.tensor,
        head_kv_idx: gl.tensor,
        split_idx: gl.tensor,
        m_block: gl.tensor,
        softmax_scale: gl.tensor = 0.0,
        softmax_threshold: gl.tensor = 0.0,
        query_scale: gl.tensor = None,
        key_scale: gl.tensor = None,
        value_scale: gl.tensor = None,
        window_size_sink: gl.tensor = 0,
        window_size_left: gl.tensor = 0,
        window_size_right: gl.tensor = 0,
        window_size_near: gl.tensor = 0,
        head_dim: gl.tensor = 0,
        cu_seqlens_q: gl.tensor = None,
        cu_seqlens_k: gl.tensor = None,
        seqused_q: gl.tensor = None,
        seqused_k: gl.tensor = None,
        seqlen_q: gl.tensor = 0,
        seqlen_k: gl.tensor = 0,
        copy_q_layout: gl.constexpr = None,
        copy_k_layout: gl.constexpr = None,
        copy_v_layout: gl.constexpr = None,
        copy_o_layout: gl.constexpr = None,
        mma_s_layout: gl.constexpr = None,
        mma_o_layout: gl.constexpr = None,
        PACK_GQA: gl.constexpr = False,
        QHEAD_PER_KVHEAD_PACKGQA: gl.constexpr = 1,
        NUM_SPLITS: gl.constexpr = 1,
        TILE_M: gl.constexpr = 64,
        TILE_N: gl.constexpr = 64,
        TILE_K: gl.constexpr = 64,
        IS_CAUSAL: gl.constexpr = False,
        IS_LOCAL: gl.constexpr = False,
        IS_SPARSE: gl.constexpr = False,
        IS_SPLIT_KV: gl.constexpr = False,
        IS_QUANT: gl.constexpr = False,
        HAS_CU_SEQLENS_Q: gl.constexpr = False,
        HAS_CU_SEQLENS_K: gl.constexpr = False,
        HAS_SEQUSED_Q: gl.constexpr = False,
        HAS_SEQUSED_K: gl.constexpr = False,
    ) -> "AttnFwdConfig":
        """
        Build the attention forward configuration for the current program.

        :param batch_idx: current batch index
        :type batch_idx: tensor
        :param head_idx: current query/output head index
        :type head_idx: tensor
        :param head_kv_idx: current key/value head index
        :type head_kv_idx: tensor
        :param split_idx: current KV split index
        :type split_idx: tensor
        :param m_block: current block index along the M dimension
        :type m_block: tensor
        :param softmax_scale: scale applied to attention scores
        :type softmax_scale: tensor
        :param softmax_threshold: dimensionless multiple of uniform attention
        :type softmax_threshold: tensor
        :param query_scale: pointer to the query quantization scale
        :type query_scale: tensor
        :param key_scale: pointer to the key quantization scale
        :type key_scale: tensor
        :param value_scale: pointer to the value quantization scale
        :type value_scale: tensor
        :param window_size_sink: prefix-sink token count
        :type window_size_sink: tensor
        :param window_size_left: distant local band token count
        :type window_size_left: tensor
        :param window_size_right: gap token count after the near-diagonal window
        :type window_size_right: tensor
        :param window_size_near: near-diagonal local token count
        :type window_size_near: tensor
        :param head_dim: attention head dimension
        :type head_dim: tensor
        :param cu_seqlens_q: cumulative query sequence lengths
        :type cu_seqlens_q: tensor
        :param cu_seqlens_k: cumulative key sequence lengths
        :type cu_seqlens_k: tensor
        :param seqused_q: actual query sequence lengths
        :type seqused_q: tensor
        :param seqused_k: actual key sequence lengths
        :type seqused_k: tensor
        :param seqlen_q: static query sequence length
        :type seqlen_q: tensor
        :param seqlen_k: static key sequence length
        :type seqlen_k: tensor
        :param copy_q_layout: layout for Q copy operations
        :type copy_q_layout: layout
        :param copy_k_layout: layout for K copy operations
        :type copy_k_layout: layout
        :param copy_v_layout: layout for V copy operations
        :type copy_v_layout: layout
        :param copy_o_layout: layout for O copy operations
        :type copy_o_layout: layout
        :param mma_s_layout: layout for S MMA operations
        :type mma_s_layout: layout
        :param mma_o_layout: layout for O MMA operations
        :type mma_o_layout: layout
        :param PACK_GQA: boolean flag indicating if packed GQA is enabled
        :type PACK_GQA: bool
        :param QHEAD_PER_KVHEAD_PACKGQA: packed query heads per KV head
        :type QHEAD_PER_KVHEAD_PACKGQA: int
        :param NUM_SPLITS: number of KV splits
        :type NUM_SPLITS: int
        :param TILE_M: tile size along the M dimension
        :type TILE_M: int
        :param TILE_N: tile size along the N dimension
        :type TILE_N: int
        :param TILE_K: tile size along the K dimension
        :type TILE_K: int
        :param IS_CAUSAL: boolean flag indicating if the attention is causal
        :type IS_CAUSAL: bool
        :param IS_LOCAL: boolean flag indicating if local attention is enabled
        :type IS_LOCAL: bool
        :param IS_SPARSE: boolean flag indicating if sparse attention is enabled
        :type IS_SPARSE: bool
        :param IS_SPLIT_KV: boolean flag indicating if the KV range is split
        :type IS_SPLIT_KV: bool
        :param IS_QUANT: boolean flag indicating if QKV quantization is enabled
        :type IS_QUANT: bool
        :param HAS_CU_SEQLENS_Q: boolean flag indicating if cu_seqlens_q is provided
        :type HAS_CU_SEQLENS_Q: bool
        :param HAS_CU_SEQLENS_K: boolean flag indicating if cu_seqlens_k is provided
        :type HAS_CU_SEQLENS_K: bool
        :param HAS_SEQUSED_Q: boolean flag indicating if seqused_q is provided
        :type HAS_SEQUSED_Q: bool
        :param HAS_SEQUSED_K: boolean flag indicating if seqused_k is provided
        :type HAS_SEQUSED_K: bool

        :return: attention forward configuration for the current program
        """
        copy_q_row_layout: gl.constexpr = (
            gl.SliceLayout(1, copy_q_layout) if copy_q_layout is not None else None
        )
        copy_q_col_layout: gl.constexpr = (
            gl.SliceLayout(0, copy_q_layout) if copy_q_layout is not None else None
        )
        copy_k_row_layout: gl.constexpr = (
            gl.SliceLayout(1, copy_k_layout) if copy_k_layout is not None else None
        )
        copy_k_col_layout: gl.constexpr = (
            gl.SliceLayout(0, copy_k_layout) if copy_k_layout is not None else None
        )
        copy_v_row_layout: gl.constexpr = (
            gl.SliceLayout(1, copy_v_layout) if copy_v_layout is not None else None
        )
        copy_v_col_layout: gl.constexpr = (
            gl.SliceLayout(0, copy_v_layout) if copy_v_layout is not None else None
        )
        copy_o_row_layout: gl.constexpr = (
            gl.SliceLayout(1, copy_o_layout) if copy_o_layout is not None else None
        )
        copy_o_col_layout: gl.constexpr = (
            gl.SliceLayout(0, copy_o_layout) if copy_o_layout is not None else None
        )
        mma_s_row_layout: gl.constexpr = (
            gl.SliceLayout(1, mma_s_layout) if mma_s_layout is not None else None
        )
        mma_s_col_layout: gl.constexpr = (
            gl.SliceLayout(0, mma_s_layout) if mma_s_layout is not None else None
        )
        mma_o_row_layout: gl.constexpr = (
            gl.SliceLayout(1, mma_o_layout) if mma_o_layout is not None else None
        )
        mma_o_col_layout: gl.constexpr = (
            gl.SliceLayout(0, mma_o_layout) if mma_o_layout is not None else None
        )

        # Get seqlen info for this batch
        (
            offset_q,
            offset_k,
            padded_offset_q,
            padded_offset_k,
            actual_seqlen_q,
            actual_seqlen_k,
        ) = get_seqlen_info_qk(
            batch_idx=batch_idx,
            seqlen_q_static=seqlen_q,
            seqlen_k_static=seqlen_k,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            TILE_M=TILE_M,
            TILE_N=TILE_N,
            HAS_CU_SEQLENS_Q=HAS_CU_SEQLENS_Q,
            HAS_CU_SEQLENS_K=HAS_CU_SEQLENS_K,
            HAS_SEQUSED_Q=HAS_SEQUSED_Q,
            HAS_SEQUSED_K=HAS_SEQUSED_K,
        )
        if IS_QUANT:
            q_scale = gl.load(query_scale)
            k_scale = gl.load(key_scale)
            v_scale = gl.load(value_scale)
        else:
            q_scale = gl.to_tensor(1.0)
            k_scale = gl.to_tensor(1.0)
            v_scale = gl.to_tensor(1.0)
        LOG2E: gl.constexpr = 1.44269504089
        softmax_scale_log2 = softmax_scale * LOG2E * q_scale * k_scale
        return AttnFwdConfig(
            gl.to_tensor(batch_idx),
            gl.to_tensor(head_idx),
            gl.to_tensor(head_kv_idx),
            gl.to_tensor(split_idx),
            gl.to_tensor(m_block),
            gl.to_tensor(softmax_scale),
            gl.to_tensor(softmax_scale_log2),
            gl.to_tensor(softmax_threshold),
            gl.to_tensor(v_scale),
            gl.to_tensor(seqlen_q),
            gl.to_tensor(seqlen_k),
            gl.to_tensor(actual_seqlen_q),
            gl.to_tensor(actual_seqlen_k),
            gl.to_tensor(offset_q),
            gl.to_tensor(offset_k),
            gl.to_tensor(padded_offset_q),
            gl.to_tensor(padded_offset_k),
            gl.to_tensor(window_size_sink),
            gl.to_tensor(window_size_left),
            gl.to_tensor(window_size_right),
            gl.to_tensor(window_size_near),
            gl.to_tensor(head_dim),
            copy_q_layout,
            copy_k_layout,
            copy_v_layout,
            copy_o_layout,
            copy_q_row_layout,
            copy_q_col_layout,
            copy_k_row_layout,
            copy_k_col_layout,
            copy_v_row_layout,
            copy_v_col_layout,
            copy_o_row_layout,
            copy_o_col_layout,
            mma_s_layout,
            mma_o_layout,
            mma_s_row_layout,
            mma_s_col_layout,
            mma_o_row_layout,
            mma_o_col_layout,
            PACK_GQA,
            QHEAD_PER_KVHEAD_PACKGQA,
            NUM_SPLITS,
            TILE_M,
            TILE_N,
            TILE_K,
            IS_CAUSAL,
            IS_LOCAL,
            IS_SPARSE,
            IS_SPLIT_KV,
            HAS_CU_SEQLENS_Q,
            HAS_CU_SEQLENS_K,
            HAS_SEQUSED_Q,
            HAS_SEQUSED_K,
        )

    @gluon.jit
    def is_m_empty(self) -> gl.tensor:
        """
        Check whether the current query-block lies entirely outside the sequence.

        :return: boolean tensor indicating whether there are no valid rows in the M tile
        """
        if self.HAS_CU_SEQLENS_Q or self.HAS_SEQUSED_Q:
            return (
                self.m_block * self.TILE_M >= self.actual_seqlen_q * self.QHEAD_PER_KVHEAD_PACKGQA
            )
        return gl.to_tensor(False)

    @gluon.jit
    def get_softmax_threshold_log2(self) -> gl.tensor:
        """
        Compute the log2-domain softmax threshold for the current M block.

        :return: softmax threshold in log2-domain for the current M block
        """
        return get_softmax_threshold(
            softmax_threshold=self.softmax_threshold,
            m_block=self.m_block,
            seqlen_q=self.actual_seqlen_q,
            seqlen_k=self.actual_seqlen_k,
            row_offsets=self.mma_s_row_m_offs(),
            IS_CAUSAL=self.IS_CAUSAL,
            QHEAD_PER_KVHEAD_PACKGQA=self.QHEAD_PER_KVHEAD_PACKGQA,
            IS_LOG2=True,
        )

    @gluon.jit
    def copy_q_row_m_offs(self):
        return gl.arange(0, self.TILE_M, self.copy_q_row_layout)

    @gluon.jit
    def copy_q_col_m_offs(self):
        return gl.arange(0, self.TILE_M, self.copy_q_col_layout)

    @gluon.jit
    def copy_q_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_q_row_layout)

    @gluon.jit
    def copy_q_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_q_col_layout)

    @gluon.jit
    def copy_k_row_n_offs(self):
        return gl.arange(0, self.TILE_N, self.copy_k_row_layout)

    @gluon.jit
    def copy_k_col_n_offs(self):
        return gl.arange(0, self.TILE_N, self.copy_k_col_layout)

    @gluon.jit
    def copy_k_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_k_row_layout)

    @gluon.jit
    def copy_k_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_k_col_layout)

    @gluon.jit
    def copy_v_row_n_offs(self):
        return gl.arange(0, self.TILE_N, self.copy_v_row_layout)

    @gluon.jit
    def copy_v_col_n_offs(self):
        return gl.arange(0, self.TILE_N, self.copy_v_col_layout)

    @gluon.jit
    def copy_v_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_v_row_layout)

    @gluon.jit
    def copy_v_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_v_col_layout)

    @gluon.jit
    def copy_o_row_m_offs(self):
        return gl.arange(0, self.TILE_M, self.copy_o_row_layout)

    @gluon.jit
    def copy_o_col_m_offs(self):
        return gl.arange(0, self.TILE_M, self.copy_o_col_layout)

    @gluon.jit
    def copy_o_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_o_row_layout)

    @gluon.jit
    def copy_o_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_o_col_layout)

    @gluon.jit
    def mma_s_row_m_offs(self):
        return gl.arange(0, self.TILE_M, self.mma_s_row_layout)

    @gluon.jit
    def mma_s_col_m_offs(self):
        return gl.arange(0, self.TILE_M, self.mma_s_col_layout)

    @gluon.jit
    def mma_s_row_n_offs(self):
        return gl.arange(0, self.TILE_N, self.mma_s_row_layout)

    @gluon.jit
    def mma_s_col_n_offs(self):
        return gl.arange(0, self.TILE_N, self.mma_s_col_layout)

    @gluon.jit
    def mma_o_row_m_offs(self):
        return gl.arange(0, self.TILE_M, self.mma_o_row_layout)

    @gluon.jit
    def mma_o_col_m_offs(self):
        return gl.arange(0, self.TILE_M, self.mma_o_col_layout)

    @gluon.jit
    def mma_o_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.mma_o_row_layout)

    @gluon.jit
    def mma_o_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.mma_o_col_layout)


@aggregate
class AttnBwdConfig:
    batch_idx: gl.tensor
    head_idx: gl.tensor
    head_kv_idx: gl.tensor
    split_idx: gl.tensor
    n_block: gl.tensor
    softmax_scale: gl.tensor
    softmax_scale_log2: gl.tensor
    softmax_threshold: gl.tensor
    query_scale: gl.tensor
    key_scale: gl.tensor
    value_scale: gl.tensor
    seqlen_q: gl.tensor
    seqlen_k: gl.tensor
    actual_seqlen_q: gl.tensor
    actual_seqlen_k: gl.tensor
    offset_q: gl.tensor
    offset_k: gl.tensor
    padded_offset_q: gl.tensor
    padded_offset_k: gl.tensor
    window_size_sink: gl.tensor
    window_size_left: gl.tensor
    window_size_right: gl.tensor
    window_size_near: gl.tensor
    head_dim: gl.tensor
    copy_q_layout: gl.constexpr
    copy_k_layout: gl.constexpr
    copy_v_layout: gl.constexpr
    copy_do_layout: gl.constexpr
    copy_dk_layout: gl.constexpr
    copy_dv_layout: gl.constexpr
    copy_q_row_layout: gl.constexpr
    copy_q_col_layout: gl.constexpr
    copy_k_row_layout: gl.constexpr
    copy_k_col_layout: gl.constexpr
    copy_v_row_layout: gl.constexpr
    copy_v_col_layout: gl.constexpr
    copy_do_row_layout: gl.constexpr
    copy_do_col_layout: gl.constexpr
    copy_dk_row_layout: gl.constexpr
    copy_dk_col_layout: gl.constexpr
    copy_dv_row_layout: gl.constexpr
    copy_dv_col_layout: gl.constexpr
    mma_s_layout: gl.constexpr
    mma_dp_layout: gl.constexpr
    mma_dq_layout: gl.constexpr
    mma_dk_layout: gl.constexpr
    mma_dv_layout: gl.constexpr
    mma_s_row_layout: gl.constexpr
    mma_s_col_layout: gl.constexpr
    mma_dp_row_layout: gl.constexpr
    mma_dp_col_layout: gl.constexpr
    mma_dq_row_layout: gl.constexpr
    mma_dq_col_layout: gl.constexpr
    mma_dk_row_layout: gl.constexpr
    mma_dk_col_layout: gl.constexpr
    mma_dv_row_layout: gl.constexpr
    mma_dv_col_layout: gl.constexpr
    QHEAD_PER_KVHEAD: gl.constexpr
    NUM_SPLITS: gl.constexpr
    TILE_M: gl.constexpr
    TILE_N: gl.constexpr
    TILE_K: gl.constexpr
    IS_CAUSAL: gl.constexpr
    IS_LOCAL: gl.constexpr
    IS_SPARSE: gl.constexpr
    IS_SPLIT_QO: gl.constexpr
    HAS_CU_SEQLENS_Q: gl.constexpr
    HAS_CU_SEQLENS_K: gl.constexpr
    HAS_SEQUSED_Q: gl.constexpr
    HAS_SEQUSED_K: gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self,
        batch_idx,
        head_idx,
        head_kv_idx,
        split_idx,
        n_block,
        softmax_scale,
        softmax_scale_log2,
        softmax_threshold,
        query_scale,
        key_scale,
        value_scale,
        seqlen_q,
        seqlen_k,
        actual_seqlen_q,
        actual_seqlen_k,
        offset_q,
        offset_k,
        padded_offset_q,
        padded_offset_k,
        window_size_sink,
        window_size_left,
        window_size_right,
        window_size_near,
        head_dim,
        copy_q_layout,
        copy_k_layout,
        copy_v_layout,
        copy_do_layout,
        copy_dk_layout,
        copy_dv_layout,
        copy_q_row_layout,
        copy_q_col_layout,
        copy_k_row_layout,
        copy_k_col_layout,
        copy_v_row_layout,
        copy_v_col_layout,
        copy_do_row_layout,
        copy_do_col_layout,
        copy_dk_row_layout,
        copy_dk_col_layout,
        copy_dv_row_layout,
        copy_dv_col_layout,
        mma_s_layout,
        mma_dp_layout,
        mma_dq_layout,
        mma_dk_layout,
        mma_dv_layout,
        mma_s_row_layout,
        mma_s_col_layout,
        mma_dp_row_layout,
        mma_dp_col_layout,
        mma_dq_row_layout,
        mma_dq_col_layout,
        mma_dk_row_layout,
        mma_dk_col_layout,
        mma_dv_row_layout,
        mma_dv_col_layout,
        QHEAD_PER_KVHEAD,
        NUM_SPLITS,
        TILE_M,
        TILE_N,
        TILE_K,
        IS_CAUSAL,
        IS_LOCAL,
        IS_SPARSE,
        IS_SPLIT_QO,
        HAS_CU_SEQLENS_Q,
        HAS_CU_SEQLENS_K,
        HAS_SEQUSED_Q,
        HAS_SEQUSED_K,
    ):
        self.batch_idx = batch_idx
        self.head_idx = head_idx
        self.head_kv_idx = head_kv_idx
        self.split_idx = split_idx
        self.n_block = n_block
        self.softmax_scale = softmax_scale
        self.softmax_scale_log2 = softmax_scale_log2
        self.softmax_threshold = softmax_threshold
        self.query_scale = query_scale
        self.key_scale = key_scale
        self.value_scale = value_scale
        self.seqlen_q = seqlen_q
        self.seqlen_k = seqlen_k
        self.actual_seqlen_q = actual_seqlen_q
        self.actual_seqlen_k = actual_seqlen_k
        self.offset_q = offset_q
        self.offset_k = offset_k
        self.padded_offset_q = padded_offset_q
        self.padded_offset_k = padded_offset_k
        self.window_size_sink = window_size_sink
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.window_size_near = window_size_near
        self.head_dim = head_dim
        self.copy_q_layout = gl.constexpr(copy_q_layout)
        self.copy_k_layout = gl.constexpr(copy_k_layout)
        self.copy_v_layout = gl.constexpr(copy_v_layout)
        self.copy_dk_layout = gl.constexpr(copy_dk_layout)
        self.copy_dv_layout = gl.constexpr(copy_dv_layout)
        self.copy_do_layout = gl.constexpr(copy_do_layout)
        self.copy_q_row_layout = gl.constexpr(copy_q_row_layout)
        self.copy_q_col_layout = gl.constexpr(copy_q_col_layout)
        self.copy_k_row_layout = gl.constexpr(copy_k_row_layout)
        self.copy_k_col_layout = gl.constexpr(copy_k_col_layout)
        self.copy_v_row_layout = gl.constexpr(copy_v_row_layout)
        self.copy_v_col_layout = gl.constexpr(copy_v_col_layout)
        self.copy_do_row_layout = gl.constexpr(copy_do_row_layout)
        self.copy_do_col_layout = gl.constexpr(copy_do_col_layout)
        self.copy_dk_row_layout = gl.constexpr(copy_dk_row_layout)
        self.copy_dk_col_layout = gl.constexpr(copy_dk_col_layout)
        self.copy_dv_row_layout = gl.constexpr(copy_dv_row_layout)
        self.copy_dv_col_layout = gl.constexpr(copy_dv_col_layout)
        self.mma_s_layout = gl.constexpr(mma_s_layout)
        self.mma_dp_layout = gl.constexpr(mma_dp_layout)
        self.mma_dq_layout = gl.constexpr(mma_dq_layout)
        self.mma_dk_layout = gl.constexpr(mma_dk_layout)
        self.mma_dv_layout = gl.constexpr(mma_dv_layout)
        self.mma_s_row_layout = gl.constexpr(mma_s_row_layout)
        self.mma_s_col_layout = gl.constexpr(mma_s_col_layout)
        self.mma_dp_row_layout = gl.constexpr(mma_dp_row_layout)
        self.mma_dp_col_layout = gl.constexpr(mma_dp_col_layout)
        self.mma_dq_row_layout = gl.constexpr(mma_dq_row_layout)
        self.mma_dq_col_layout = gl.constexpr(mma_dq_col_layout)
        self.mma_dk_row_layout = gl.constexpr(mma_dk_row_layout)
        self.mma_dk_col_layout = gl.constexpr(mma_dk_col_layout)
        self.mma_dv_row_layout = gl.constexpr(mma_dv_row_layout)
        self.mma_dv_col_layout = gl.constexpr(mma_dv_col_layout)
        self.QHEAD_PER_KVHEAD = gl.constexpr(QHEAD_PER_KVHEAD)
        self.NUM_SPLITS = gl.constexpr(NUM_SPLITS)
        self.TILE_M = gl.constexpr(TILE_M)
        self.TILE_N = gl.constexpr(TILE_N)
        self.TILE_K = gl.constexpr(TILE_K)
        self.IS_CAUSAL = gl.constexpr(IS_CAUSAL)
        self.IS_LOCAL = gl.constexpr(IS_LOCAL)
        self.IS_SPARSE = gl.constexpr(IS_SPARSE)
        self.IS_SPLIT_QO = gl.constexpr(IS_SPLIT_QO)
        self.HAS_CU_SEQLENS_Q = gl.constexpr(HAS_CU_SEQLENS_Q)
        self.HAS_CU_SEQLENS_K = gl.constexpr(HAS_CU_SEQLENS_K)
        self.HAS_SEQUSED_Q = gl.constexpr(HAS_SEQUSED_Q)
        self.HAS_SEQUSED_K = gl.constexpr(HAS_SEQUSED_K)

    @staticmethod
    @gluon.jit
    def create(
        batch_idx: gl.tensor,
        head_idx: gl.tensor,
        head_kv_idx: gl.tensor,
        split_idx: gl.tensor,
        n_block: gl.tensor,
        softmax_scale: gl.tensor = 0.0,
        softmax_threshold: gl.tensor = 0.0,
        query_scale: gl.tensor = None,
        key_scale: gl.tensor = None,
        value_scale: gl.tensor = None,
        window_size_sink: gl.tensor = 0,
        window_size_left: gl.tensor = 0,
        window_size_right: gl.tensor = 0,
        window_size_near: gl.tensor = 0,
        head_dim: gl.tensor = 0,
        cu_seqlens_q: gl.tensor = None,
        cu_seqlens_k: gl.tensor = None,
        seqused_q: gl.tensor = None,
        seqused_k: gl.tensor = None,
        seqlen_q: gl.tensor = 0,
        seqlen_k: gl.tensor = 0,
        copy_q_layout: gl.constexpr = None,
        copy_k_layout: gl.constexpr = None,
        copy_v_layout: gl.constexpr = None,
        copy_do_layout: gl.constexpr = None,
        copy_dk_layout: gl.constexpr = None,
        copy_dv_layout: gl.constexpr = None,
        mma_s_layout: gl.constexpr = None,
        mma_dp_layout: gl.constexpr = None,
        mma_dq_layout: gl.constexpr = None,
        mma_dk_layout: gl.constexpr = None,
        mma_dv_layout: gl.constexpr = None,
        QHEAD_PER_KVHEAD: gl.constexpr = 1,
        NUM_SPLITS: gl.constexpr = 1,
        TILE_M: gl.constexpr = 64,
        TILE_N: gl.constexpr = 64,
        TILE_K: gl.constexpr = 64,
        IS_CAUSAL: gl.constexpr = False,
        IS_LOCAL: gl.constexpr = False,
        IS_SPARSE: gl.constexpr = False,
        IS_SPLIT_QO: gl.constexpr = False,
        IS_QUANT: gl.constexpr = False,
        HAS_CU_SEQLENS_Q: gl.constexpr = False,
        HAS_CU_SEQLENS_K: gl.constexpr = False,
        HAS_SEQUSED_Q: gl.constexpr = False,
        HAS_SEQUSED_K: gl.constexpr = False,
    ) -> "AttnBwdConfig":
        """
        Build the attention backward configuration for the current program.

        :param batch_idx: current batch index
        :type batch_idx: tensor
        :param head_idx: current query/output head index
        :type head_idx: tensor
        :param head_kv_idx: current key/value head index
        :type head_kv_idx: tensor
        :param split_idx: current QO split index
        :type split_idx: tensor
        :param n_block: current block index along the N dimension
        :type n_block: tensor
        :param softmax_scale: scale applied to attention scores
        :type softmax_scale: tensor
        :param softmax_threshold: dimensionless multiple of uniform attention
        :type softmax_threshold: tensor
        :param query_scale: pointer to the query quantization scale
        :type query_scale: tensor
        :param key_scale: pointer to the key quantization scale
        :type key_scale: tensor
        :param value_scale: pointer to the value quantization scale
        :type value_scale: tensor
        :param window_size_sink: prefix-sink token count
        :type window_size_sink: tensor
        :param window_size_left: distant local band token count
        :type window_size_left: tensor
        :param window_size_right: gap token count after the near-diagonal window
        :type window_size_right: tensor
        :param window_size_near: near-diagonal local token count
        :type window_size_near: tensor
        :param head_dim: attention head dimension
        :type head_dim: tensor
        :param cu_seqlens_q: cumulative query sequence lengths
        :type cu_seqlens_q: tensor
        :param cu_seqlens_k: cumulative key sequence lengths
        :type cu_seqlens_k: tensor
        :param seqused_q: actual query sequence lengths
        :type seqused_q: tensor
        :param seqused_k: actual key sequence lengths
        :type seqused_k: tensor
        :param seqlen_q: static query sequence length
        :type seqlen_q: tensor
        :param seqlen_k: static key sequence length
        :type seqlen_k: tensor
        :param copy_q_layout: layout for Q copy operations
        :type copy_q_layout: layout
        :param copy_k_layout: layout for K copy operations
        :type copy_k_layout: layout
        :param copy_v_layout: layout for V copy operations
        :type copy_v_layout: layout
        :param copy_do_layout: layout for dO copy operations
        :type copy_do_layout: layout
        :param copy_dk_layout: layout for dK copy operations
        :type copy_dk_layout: layout
        :param copy_dv_layout: layout for dV copy operations
        :type copy_dv_layout: layout
        :param mma_s_layout: layout for S MMA operations
        :type mma_s_layout: layout
        :param mma_dp_layout: layout for dP MMA operations
        :type mma_dp_layout: layout
        :param mma_dq_layout: layout for dQ MMA operations
        :type mma_dq_layout: layout
        :param mma_dk_layout: layout for dK MMA operations
        :type mma_dk_layout: layout
        :param mma_dv_layout: layout for dV MMA operations
        :type mma_dv_layout: layout
        :param QHEAD_PER_KVHEAD: ratio of query heads to key/value heads
        :type QHEAD_PER_KVHEAD: int
        :param NUM_SPLITS: number of QO splits
        :type NUM_SPLITS: int
        :param TILE_M: tile size along the M dimension
        :type TILE_M: int
        :param TILE_N: tile size along the N dimension
        :type TILE_N: int
        :param TILE_K: tile size along the K dimension
        :type TILE_K: int
        :param IS_CAUSAL: boolean flag indicating if the attention is causal
        :type IS_CAUSAL: bool
        :param IS_LOCAL: boolean flag indicating if local attention is enabled
        :type IS_LOCAL: bool
        :param IS_SPARSE: boolean flag indicating if sparse attention is enabled
        :type IS_SPARSE: bool
        :param IS_SPLIT_QO: boolean flag indicating if the QO range is split
        :type IS_SPLIT_QO: bool
        :param IS_QUANT: boolean flag indicating if QKV quantization is enabled
        :type IS_QUANT: bool
        :param HAS_CU_SEQLENS_Q: boolean flag indicating if cu_seqlens_q is provided
        :type HAS_CU_SEQLENS_Q: bool
        :param HAS_CU_SEQLENS_K: boolean flag indicating if cu_seqlens_k is provided
        :type HAS_CU_SEQLENS_K: bool
        :param HAS_SEQUSED_Q: boolean flag indicating if seqused_q is provided
        :type HAS_SEQUSED_Q: bool
        :param HAS_SEQUSED_K: boolean flag indicating if seqused_k is provided
        :type HAS_SEQUSED_K: bool

        :return: attention backward configuration for the current program
        """
        copy_q_row_layout: gl.constexpr = (
            gl.SliceLayout(1, copy_q_layout) if copy_q_layout is not None else None
        )
        copy_q_col_layout: gl.constexpr = (
            gl.SliceLayout(0, copy_q_layout) if copy_q_layout is not None else None
        )
        copy_k_row_layout: gl.constexpr = (
            gl.SliceLayout(1, copy_k_layout) if copy_k_layout is not None else None
        )
        copy_k_col_layout: gl.constexpr = (
            gl.SliceLayout(0, copy_k_layout) if copy_k_layout is not None else None
        )
        copy_v_row_layout: gl.constexpr = (
            gl.SliceLayout(1, copy_v_layout) if copy_v_layout is not None else None
        )
        copy_v_col_layout: gl.constexpr = (
            gl.SliceLayout(0, copy_v_layout) if copy_v_layout is not None else None
        )
        copy_do_row_layout: gl.constexpr = (
            gl.SliceLayout(1, copy_do_layout) if copy_do_layout is not None else None
        )
        copy_do_col_layout: gl.constexpr = (
            gl.SliceLayout(0, copy_do_layout) if copy_do_layout is not None else None
        )
        copy_dk_row_layout: gl.constexpr = (
            gl.SliceLayout(1, copy_dk_layout) if copy_dk_layout is not None else None
        )
        copy_dk_col_layout: gl.constexpr = (
            gl.SliceLayout(0, copy_dk_layout) if copy_dk_layout is not None else None
        )
        copy_dv_row_layout: gl.constexpr = (
            gl.SliceLayout(1, copy_dv_layout) if copy_dv_layout is not None else None
        )
        copy_dv_col_layout: gl.constexpr = (
            gl.SliceLayout(0, copy_dv_layout) if copy_dv_layout is not None else None
        )
        mma_s_row_layout: gl.constexpr = (
            gl.SliceLayout(1, mma_s_layout) if mma_s_layout is not None else None
        )
        mma_s_col_layout: gl.constexpr = (
            gl.SliceLayout(0, mma_s_layout) if mma_s_layout is not None else None
        )
        mma_dp_row_layout: gl.constexpr = (
            gl.SliceLayout(1, mma_dp_layout) if mma_dp_layout is not None else None
        )
        mma_dp_col_layout: gl.constexpr = (
            gl.SliceLayout(0, mma_dp_layout) if mma_dp_layout is not None else None
        )
        mma_dq_row_layout: gl.constexpr = (
            gl.SliceLayout(1, mma_dq_layout) if mma_dq_layout is not None else None
        )
        mma_dq_col_layout: gl.constexpr = (
            gl.SliceLayout(0, mma_dq_layout) if mma_dq_layout is not None else None
        )
        mma_dk_row_layout: gl.constexpr = (
            gl.SliceLayout(1, mma_dk_layout) if mma_dk_layout is not None else None
        )
        mma_dk_col_layout: gl.constexpr = (
            gl.SliceLayout(0, mma_dk_layout) if mma_dk_layout is not None else None
        )
        mma_dv_row_layout: gl.constexpr = (
            gl.SliceLayout(1, mma_dv_layout) if mma_dv_layout is not None else None
        )
        mma_dv_col_layout: gl.constexpr = (
            gl.SliceLayout(0, mma_dv_layout) if mma_dv_layout is not None else None
        )

        # Get seqlen info for this batch
        (
            offset_q,
            offset_k,
            padded_offset_q,
            padded_offset_k,
            actual_seqlen_q,
            actual_seqlen_k,
        ) = get_seqlen_info_qk(
            batch_idx=batch_idx,
            seqlen_q_static=seqlen_q,
            seqlen_k_static=seqlen_k,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            TILE_M=TILE_M,
            TILE_N=TILE_N,
            HAS_CU_SEQLENS_Q=HAS_CU_SEQLENS_Q,
            HAS_CU_SEQLENS_K=HAS_CU_SEQLENS_K,
            HAS_SEQUSED_Q=HAS_SEQUSED_Q,
            HAS_SEQUSED_K=HAS_SEQUSED_K,
        )
        if IS_QUANT:
            q_scale = gl.load(query_scale)
            k_scale = gl.load(key_scale)
            v_scale = gl.load(value_scale)
        else:
            q_scale = gl.to_tensor(1.0)
            k_scale = gl.to_tensor(1.0)
            v_scale = gl.to_tensor(1.0)
        LOG2E: gl.constexpr = 1.44269504089
        softmax_scale_log2 = softmax_scale * LOG2E
        return AttnBwdConfig(
            gl.to_tensor(batch_idx),
            gl.to_tensor(head_idx),
            gl.to_tensor(head_kv_idx),
            gl.to_tensor(split_idx),
            gl.to_tensor(n_block),
            gl.to_tensor(softmax_scale),
            gl.to_tensor(softmax_scale_log2),
            gl.to_tensor(softmax_threshold),
            gl.to_tensor(q_scale),
            gl.to_tensor(k_scale),
            gl.to_tensor(v_scale),
            gl.to_tensor(seqlen_q),
            gl.to_tensor(seqlen_k),
            gl.to_tensor(actual_seqlen_q),
            gl.to_tensor(actual_seqlen_k),
            gl.to_tensor(offset_q),
            gl.to_tensor(offset_k),
            gl.to_tensor(padded_offset_q),
            gl.to_tensor(padded_offset_k),
            gl.to_tensor(window_size_sink),
            gl.to_tensor(window_size_left),
            gl.to_tensor(window_size_right),
            gl.to_tensor(window_size_near),
            gl.to_tensor(head_dim),
            copy_q_layout,
            copy_k_layout,
            copy_v_layout,
            copy_do_layout,
            copy_dk_layout,
            copy_dv_layout,
            copy_q_row_layout,
            copy_q_col_layout,
            copy_k_row_layout,
            copy_k_col_layout,
            copy_v_row_layout,
            copy_v_col_layout,
            copy_do_row_layout,
            copy_do_col_layout,
            copy_dk_row_layout,
            copy_dk_col_layout,
            copy_dv_row_layout,
            copy_dv_col_layout,
            mma_s_layout,
            mma_dp_layout,
            mma_dq_layout,
            mma_dk_layout,
            mma_dv_layout,
            mma_s_row_layout,
            mma_s_col_layout,
            mma_dp_row_layout,
            mma_dp_col_layout,
            mma_dq_row_layout,
            mma_dq_col_layout,
            mma_dk_row_layout,
            mma_dk_col_layout,
            mma_dv_row_layout,
            mma_dv_col_layout,
            QHEAD_PER_KVHEAD,
            NUM_SPLITS,
            TILE_M,
            TILE_N,
            TILE_K,
            IS_CAUSAL,
            IS_LOCAL,
            IS_SPARSE,
            IS_SPLIT_QO,
            HAS_CU_SEQLENS_Q,
            HAS_CU_SEQLENS_K,
            HAS_SEQUSED_Q,
            HAS_SEQUSED_K,
        )

    @gluon.jit
    def is_n_empty(self) -> gl.tensor:
        """
        Check whether the current key-block lies entirely outside the sequence.

        :return: boolean tensor indicating whether there are no valid rows in the N tile
        """
        if self.HAS_CU_SEQLENS_K or self.HAS_SEQUSED_K:
            return self.n_block * self.TILE_N >= self.actual_seqlen_k
        return gl.to_tensor(False)

    @gluon.jit
    def get_softmax_threshold_log2(self, m_block: gl.tensor) -> gl.tensor:
        """
        Compute the log2-domain softmax threshold for an given block.

        :param m_block: current block index along the M dimension
        :type m_block: tensor

        :return: softmax threshold in log2-domain for the given block
        """
        return get_softmax_threshold(
            softmax_threshold=self.softmax_threshold,
            m_block=m_block,
            seqlen_q=self.actual_seqlen_q,
            seqlen_k=self.actual_seqlen_k,
            row_offsets=self.mma_s_col_m_offs(),
            IS_CAUSAL=self.IS_CAUSAL,
            QHEAD_PER_KVHEAD_PACKGQA=1,
            IS_LOG2=True,
        )

    @gluon.jit
    def copy_q_row_m_offs(self):
        return gl.arange(0, self.TILE_M, self.copy_q_row_layout)

    @gluon.jit
    def copy_q_col_m_offs(self):
        return gl.arange(0, self.TILE_M, self.copy_q_col_layout)

    @gluon.jit
    def copy_q_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_q_row_layout)

    @gluon.jit
    def copy_q_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_q_col_layout)

    @gluon.jit
    def copy_k_row_n_offs(self):
        return gl.arange(0, self.TILE_N, self.copy_k_row_layout)

    @gluon.jit
    def copy_k_col_n_offs(self):
        return gl.arange(0, self.TILE_N, self.copy_k_col_layout)

    @gluon.jit
    def copy_k_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_k_row_layout)

    @gluon.jit
    def copy_k_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_k_col_layout)

    @gluon.jit
    def copy_v_row_n_offs(self):
        return gl.arange(0, self.TILE_N, self.copy_v_row_layout)

    @gluon.jit
    def copy_v_col_n_offs(self):
        return gl.arange(0, self.TILE_N, self.copy_v_col_layout)

    @gluon.jit
    def copy_v_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_v_row_layout)

    @gluon.jit
    def copy_v_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_v_col_layout)

    @gluon.jit
    def copy_do_row_m_offs(self):
        return gl.arange(0, self.TILE_M, self.copy_do_row_layout)

    @gluon.jit
    def copy_do_col_m_offs(self):
        return gl.arange(0, self.TILE_M, self.copy_do_col_layout)

    @gluon.jit
    def copy_do_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_do_row_layout)

    @gluon.jit
    def copy_do_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_do_col_layout)

    @gluon.jit
    def copy_dk_row_n_offs(self):
        return gl.arange(0, self.TILE_N, self.copy_dk_row_layout)

    @gluon.jit
    def copy_dk_col_n_offs(self):
        return gl.arange(0, self.TILE_N, self.copy_dk_col_layout)

    @gluon.jit
    def copy_dk_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_dk_row_layout)

    @gluon.jit
    def copy_dk_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_dk_col_layout)

    @gluon.jit
    def copy_dv_row_n_offs(self):
        return gl.arange(0, self.TILE_N, self.copy_dv_row_layout)

    @gluon.jit
    def copy_dv_col_n_offs(self):
        return gl.arange(0, self.TILE_N, self.copy_dv_col_layout)

    @gluon.jit
    def copy_dv_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_dv_row_layout)

    @gluon.jit
    def copy_dv_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.copy_dv_col_layout)

    @gluon.jit
    def mma_s_row_m_offs(self):
        return gl.arange(0, self.TILE_M, self.mma_s_row_layout)

    @gluon.jit
    def mma_s_col_m_offs(self):
        return gl.arange(0, self.TILE_M, self.mma_s_col_layout)

    @gluon.jit
    def mma_s_row_n_offs(self):
        return gl.arange(0, self.TILE_N, self.mma_s_row_layout)

    @gluon.jit
    def mma_s_col_n_offs(self):
        return gl.arange(0, self.TILE_N, self.mma_s_col_layout)

    @gluon.jit
    def mma_dq_row_m_offs(self):
        return gl.arange(0, self.TILE_M, self.mma_dq_row_layout)

    @gluon.jit
    def mma_dq_col_m_offs(self):
        return gl.arange(0, self.TILE_M, self.mma_dq_col_layout)

    @gluon.jit
    def mma_dq_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.mma_dq_row_layout)

    @gluon.jit
    def mma_dq_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.mma_dq_col_layout)

    @gluon.jit
    def mma_dk_row_n_offs(self):
        return gl.arange(0, self.TILE_N, self.mma_dk_row_layout)

    @gluon.jit
    def mma_dk_col_n_offs(self):
        return gl.arange(0, self.TILE_N, self.mma_dk_col_layout)

    @gluon.jit
    def mma_dk_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.mma_dk_row_layout)

    @gluon.jit
    def mma_dk_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.mma_dk_col_layout)

    @gluon.jit
    def mma_dv_row_n_offs(self):
        return gl.arange(0, self.TILE_N, self.mma_dv_row_layout)

    @gluon.jit
    def mma_dv_col_n_offs(self):
        return gl.arange(0, self.TILE_N, self.mma_dv_col_layout)

    @gluon.jit
    def mma_dv_row_k_offs(self):
        return gl.arange(0, self.TILE_K, self.mma_dv_row_layout)

    @gluon.jit
    def mma_dv_col_k_offs(self):
        return gl.arange(0, self.TILE_K, self.mma_dv_col_layout)


@aggregate
class AttnFwdBlockScheduler:
    n_block_min: gl.tensor
    n_block_max: gl.tensor
    n_block_max_no_mask: gl.tensor
    n_block_window_min: gl.tensor
    n_block_window_max: gl.tensor
    n_block_window_min_no_mask: gl.tensor
    n_block_window_max_no_mask: gl.tensor
    n_block_sink_min: gl.tensor
    n_block_sink_max: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        n_block_min,
        n_block_max,
        n_block_max_no_mask,
        n_block_window_min,
        n_block_window_max,
        n_block_window_min_no_mask,
        n_block_window_max_no_mask,
        n_block_sink_min,
        n_block_sink_max,
    ):
        self.n_block_min = n_block_min
        self.n_block_max = n_block_max
        self.n_block_max_no_mask = n_block_max_no_mask
        self.n_block_window_min = n_block_window_min
        self.n_block_window_max = n_block_window_max
        self.n_block_window_min_no_mask = n_block_window_min_no_mask
        self.n_block_window_max_no_mask = n_block_window_max_no_mask
        self.n_block_sink_min = n_block_sink_min
        self.n_block_sink_max = n_block_sink_max

    @staticmethod
    @gluon.jit
    def create(config: AttnFwdConfig) -> "AttnFwdBlockScheduler":
        """
        Compute the forward key-block ranges for the current query block.

        :param config: attention forward configuration
        :type config: AttnFwdConfig

        :return: forward block scheduler containing diagonal, window, and sink ranges
        """
        # Compute causal n_block range for this m_block
        (
            n_block_min,
            n_block_max,
            n_block_window_min,
            n_block_window_max,
            n_block_sink_min,
            n_block_sink_max,
        ) = get_n_block_min_max(
            seqlen_q=config.actual_seqlen_q,
            seqlen_k=config.actual_seqlen_k,
            m_block=config.m_block,
            split_idx=config.split_idx,
            window_size_sink=config.window_size_sink,
            window_size_left=config.window_size_left,
            window_size_right=config.window_size_right,
            window_size_near=config.window_size_near,
            NUM_SPLITS=config.NUM_SPLITS,
            TILE_N=config.TILE_N,
            TILE_M=config.TILE_M,
            IS_CAUSAL=config.IS_CAUSAL,
            IS_LOCAL=config.IS_LOCAL,
            IS_SPLIT_KV=config.IS_SPLIT_KV,
            QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA,
        )
        n_block_max_no_mask = get_n_block_max_no_causal_local_mask(
            seqlen_q=config.actual_seqlen_q,
            seqlen_k=config.actual_seqlen_k,
            m_block=config.m_block,
            n_block_min=n_block_min,
            n_block_max=n_block_max - 1,
            window_size_right=0,
            window_size_near=config.window_size_near,
            TILE_N=config.TILE_N,
            TILE_M=config.TILE_M,
            IS_CAUSAL=config.IS_CAUSAL,
            IS_LOCAL=config.IS_LOCAL,
            QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA,
        )

        if config.IS_LOCAL:
            # Compute local n_block range for this m_block
            n_block_window_max_no_mask = get_n_block_max_no_causal_local_mask(
                seqlen_q=config.actual_seqlen_q,
                seqlen_k=config.actual_seqlen_k,
                m_block=config.m_block,
                n_block_min=n_block_window_min,
                n_block_max=n_block_window_max,
                window_size_right=config.window_size_right,
                window_size_near=config.window_size_near,
                TILE_N=config.TILE_N,
                TILE_M=config.TILE_M,
                IS_CAUSAL=False,
                IS_LOCAL=True,
                QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA,
            )
            n_block_window_min_no_mask = get_n_block_min_before_local_mask(
                seqlen_q=config.actual_seqlen_q,
                seqlen_k=config.actual_seqlen_k,
                m_block=config.m_block,
                n_block_min=n_block_window_min,
                n_block_max=n_block_window_max_no_mask,
                window_size_left=config.window_size_left,
                window_size_right=config.window_size_right,
                window_size_near=config.window_size_near,
                TILE_N=config.TILE_N,
                TILE_M=config.TILE_M,
                IS_LOCAL=True,
                QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA,
            )
        else:
            n_block_window_min = gl.to_tensor(0)
            n_block_window_max = gl.to_tensor(0)
            n_block_window_min_no_mask = gl.to_tensor(0)
            n_block_window_max_no_mask = gl.to_tensor(0)

        return AttnFwdBlockScheduler(
            n_block_min,
            n_block_max,
            n_block_max_no_mask,
            n_block_window_min,
            n_block_window_max,
            n_block_window_min_no_mask,
            n_block_window_max_no_mask,
            n_block_sink_min,
            n_block_sink_max,
        )

    @gluon.jit
    def is_n_empty(self) -> gl.tensor:
        """
        Check whether all forward key-block ranges are empty.

        :return: boolean tensor indicating whether there are no N blocks to process
        """
        return (
            (self.n_block_max <= self.n_block_min)
            & (self.n_block_window_max <= self.n_block_window_min)
            & (self.n_block_sink_max <= self.n_block_sink_min)
        )


@aggregate
class AttnBwdBlockScheduler:
    m_block_min: gl.tensor
    m_block_max: gl.tensor
    m_block_min_no_mask: gl.tensor
    m_block_window_min: gl.tensor
    m_block_window_max: gl.tensor
    m_block_window_min_no_mask: gl.tensor
    m_block_window_max_no_mask: gl.tensor
    m_block_sink_min: gl.tensor
    m_block_sink_max: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        m_block_min,
        m_block_max,
        m_block_min_no_mask,
        m_block_window_min,
        m_block_window_max,
        m_block_window_min_no_mask,
        m_block_window_max_no_mask,
        m_block_sink_min,
        m_block_sink_max,
    ):
        self.m_block_min = m_block_min
        self.m_block_max = m_block_max
        self.m_block_min_no_mask = m_block_min_no_mask
        self.m_block_window_min = m_block_window_min
        self.m_block_window_max = m_block_window_max
        self.m_block_window_min_no_mask = m_block_window_min_no_mask
        self.m_block_window_max_no_mask = m_block_window_max_no_mask
        self.m_block_sink_min = m_block_sink_min
        self.m_block_sink_max = m_block_sink_max

    @staticmethod
    @gluon.jit
    def create(config: AttnBwdConfig) -> "AttnBwdBlockScheduler":
        """
        Compute the backward query-block ranges for the current key block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig

        :return: backward block scheduler containing diagonal, window, and sink ranges
        """
        # Compute causal m_block range for this n_block
        (
            m_block_min,
            m_block_max,
            m_block_window_min,
            m_block_window_max,
            m_block_sink_min,
            m_block_sink_max,
        ) = get_m_block_min_max(
            seqlen_q=config.actual_seqlen_q,
            seqlen_k=config.actual_seqlen_k,
            n_block=config.n_block,
            split_idx=config.split_idx,
            window_size_sink=config.window_size_sink,
            window_size_left=config.window_size_left,
            window_size_right=config.window_size_right,
            window_size_near=config.window_size_near,
            NUM_SPLITS=config.NUM_SPLITS,
            TILE_N=config.TILE_N,
            TILE_M=config.TILE_M,
            IS_CAUSAL=config.IS_CAUSAL,
            IS_LOCAL=config.IS_LOCAL,
            IS_SPLIT_QO=config.IS_SPLIT_QO,
        )
        m_block_min_no_mask = get_m_block_min_no_causal_local_mask(
            seqlen_q=config.actual_seqlen_q,
            seqlen_k=config.actual_seqlen_k,
            n_block=config.n_block,
            m_block_min=m_block_min,
            m_block_max=m_block_max - 1,
            window_size_right=0,
            window_size_near=config.window_size_near,
            TILE_N=config.TILE_N,
            TILE_M=config.TILE_M,
            IS_CAUSAL=config.IS_CAUSAL or config.IS_LOCAL,
            IS_LOCAL=config.IS_LOCAL,
        )

        if config.IS_LOCAL:
            # Compute local m_block range for this n_block
            m_block_window_min_no_mask = get_m_block_min_no_causal_local_mask(
                seqlen_q=config.actual_seqlen_q,
                seqlen_k=config.actual_seqlen_k,
                n_block=config.n_block,
                m_block_min=m_block_window_min,
                m_block_max=m_block_window_max,
                window_size_right=config.window_size_right,
                window_size_near=config.window_size_near,
                TILE_N=config.TILE_N,
                TILE_M=config.TILE_M,
                IS_CAUSAL=False,
                IS_LOCAL=True,
            )
            m_block_window_max_no_mask = get_m_block_max_before_local_mask(
                seqlen_q=config.actual_seqlen_q,
                seqlen_k=config.actual_seqlen_k,
                n_block=config.n_block,
                m_block_min=m_block_window_min_no_mask,
                m_block_max=m_block_window_max,
                window_size_left=config.window_size_left,
                window_size_right=config.window_size_right,
                window_size_near=config.window_size_near,
                TILE_N=config.TILE_N,
                TILE_M=config.TILE_M,
                IS_LOCAL=True,
            )
        else:
            m_block_window_min_no_mask = gl.to_tensor(0)
            m_block_window_max_no_mask = gl.to_tensor(0)
            m_block_sink_min = gl.to_tensor(0)
            m_block_sink_max = gl.to_tensor(0)

        return AttnBwdBlockScheduler(
            m_block_min,
            m_block_max,
            m_block_min_no_mask,
            m_block_window_min,
            m_block_window_max,
            m_block_window_min_no_mask,
            m_block_window_max_no_mask,
            m_block_sink_min,
            m_block_sink_max,
        )

    @gluon.jit
    def is_m_empty(self) -> gl.tensor:
        """
        Check whether all backward query-block ranges are empty.

        :return: boolean tensor indicating whether there are no M blocks to process
        """
        return (
            (self.m_block_max <= self.m_block_min)
            & (self.m_block_window_max <= self.m_block_window_min)
            & (self.m_block_sink_max <= self.m_block_sink_min)
        )


@aggregate
class AttnFwdPointerScheduler:
    q_base_ptr: gl.tensor | gl.constexpr
    k_base_ptr: gl.tensor | gl.constexpr
    v_base_ptr: gl.tensor | gl.constexpr
    out_base_ptr: gl.tensor | gl.constexpr
    lse_base_ptr: gl.tensor | gl.constexpr
    stride_qh: gl.tensor
    stride_qm: gl.tensor
    stride_kb: gl.tensor
    stride_kn: gl.tensor
    stride_vb: gl.tensor
    stride_vn: gl.tensor
    stride_oh: gl.tensor
    stride_om: gl.tensor
    stride_lh: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        q_base_ptr,
        k_base_ptr,
        v_base_ptr,
        out_base_ptr,
        lse_base_ptr,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kn,
        stride_vb,
        stride_vn,
        stride_oh,
        stride_om,
        stride_lh,
    ):
        self.q_base_ptr = q_base_ptr if q_base_ptr is not None else gl.constexpr(None)
        self.k_base_ptr = k_base_ptr if k_base_ptr is not None else gl.constexpr(None)
        self.v_base_ptr = v_base_ptr if v_base_ptr is not None else gl.constexpr(None)
        self.out_base_ptr = out_base_ptr if out_base_ptr is not None else gl.constexpr(None)
        self.lse_base_ptr = lse_base_ptr if lse_base_ptr is not None else gl.constexpr(None)
        self.stride_qh = stride_qh
        self.stride_qm = stride_qm
        self.stride_kb = stride_kb
        self.stride_kn = stride_kn
        self.stride_vb = stride_vb
        self.stride_vn = stride_vn
        self.stride_oh = stride_oh
        self.stride_om = stride_om
        self.stride_lh = stride_lh

    @staticmethod
    @gluon.jit
    def create(
        config: AttnFwdConfig,
        Q: gl.tensor = None,
        K: gl.tensor = None,
        V: gl.tensor = None,
        Out: gl.tensor = None,
        Lse: gl.tensor = None,
        stride_qb: gl.tensor = 0,
        stride_qh: gl.tensor = 0,
        stride_qm: gl.tensor = 0,
        stride_kb: gl.tensor = 0,
        stride_kh: gl.tensor = 0,
        stride_kn: gl.tensor = 0,
        stride_vb: gl.tensor = 0,
        stride_vh: gl.tensor = 0,
        stride_vn: gl.tensor = 0,
        stride_ob: gl.tensor = 0,
        stride_oh: gl.tensor = 0,
        stride_om: gl.tensor = 0,
        stride_os: gl.tensor = 0,
        stride_lb: gl.tensor = 0,
        stride_lh: gl.tensor = 0,
        stride_ls: gl.tensor = 0,
    ) -> "AttnFwdPointerScheduler":
        """
        Build forward base pointers.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param Q: Q tensor base pointer
        :type Q: tensor
        :param K: K tensor base pointer
        :type K: tensor
        :param V: V tensor base pointer
        :type V: tensor
        :param Out: O tensor base pointer
        :type Out: tensor
        :param Lse: LSE tensor base pointer
        :type Lse: tensor
        :param stride_qb: Q batch stride
        :type stride_qb: tensor
        :param stride_qh: Q head stride
        :type stride_qh: tensor
        :param stride_qm: Q sequence stride
        :type stride_qm: tensor
        :param stride_kb: K batch stride
        :type stride_kb: tensor
        :param stride_kh: K head stride
        :type stride_kh: tensor
        :param stride_kn: K sequence stride
        :type stride_kn: tensor
        :param stride_vb: V batch stride
        :type stride_vb: tensor
        :param stride_vh: V head stride
        :type stride_vh: tensor
        :param stride_vn: V sequence stride
        :type stride_vn: tensor
        :param stride_ob: O batch stride
        :type stride_ob: tensor
        :param stride_oh: O head stride
        :type stride_oh: tensor
        :param stride_om: O sequence stride
        :type stride_om: tensor
        :param stride_os: O split stride
        :type stride_os: tensor
        :param stride_lb: LSE batch stride
        :type stride_lb: tensor
        :param stride_lh: LSE head stride
        :type stride_lh: tensor
        :param stride_ls: LSE split stride
        :type stride_ls: tensor

        :return: forward pointer scheduler for the selected batch, head, and split
        """
        # Initialize base pointers
        q_base_ptr = (
            offset_batch_Q(
                base_ptr=Q + config.head_idx * stride_qh if not config.PACK_GQA else Q,
                batch_idx=config.batch_idx,
                offset=config.offset_q,
                padded_offset=config.padded_offset_q,
                stride_batch=stride_qb,
                stride_seq=stride_qm,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
                USE_PADDED=False,
            )
            if Q is not None
            else None
        )
        k_base_ptr = (
            offset_batch_K(
                base_ptr=K + config.head_kv_idx * stride_kh,
                batch_idx=config.batch_idx,
                offset=config.offset_k,
                padded_offset=config.padded_offset_k,
                stride_batch=stride_kb,
                stride_seq=stride_kn,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_K,
                USE_PADDED=False,
            )
            if K is not None
            else None
        )
        v_base_ptr = (
            offset_batch_K(
                base_ptr=V + config.head_kv_idx * stride_vh,
                batch_idx=config.batch_idx,
                offset=config.offset_k,
                padded_offset=config.padded_offset_k,
                stride_batch=stride_vb,
                stride_seq=stride_vn,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_K,
                USE_PADDED=False,
            )
            if V is not None
            else None
        )
        out_base_ptr = (
            offset_batch_Q(
                base_ptr=(Out + config.head_idx * stride_oh if not config.PACK_GQA else Out),
                batch_idx=config.batch_idx,
                offset=config.offset_q,
                padded_offset=config.padded_offset_q,
                stride_batch=stride_ob,
                stride_seq=stride_om,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
                USE_PADDED=False,
            )
            if Out is not None
            else None
        )
        lse_base_ptr = (
            offset_batch_Q(
                base_ptr=(Lse + config.head_idx * stride_lh if not config.PACK_GQA else Lse),
                batch_idx=config.batch_idx,
                offset=config.offset_q,
                padded_offset=config.padded_offset_q,
                stride_batch=stride_lb,
                stride_seq=1,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
                USE_PADDED=False,
            )
            if Lse is not None
            else None
        )

        # For split KV, offset output and LSE base pointers by split_idx
        if config.IS_SPLIT_KV:
            if Out is not None:
                out_base_ptr += config.split_idx * stride_os
            if Lse is not None:
                lse_base_ptr += config.split_idx * stride_ls

        return AttnFwdPointerScheduler(
            q_base_ptr,
            k_base_ptr,
            v_base_ptr,
            out_base_ptr,
            lse_base_ptr,
            gl.to_tensor(stride_qh),
            gl.to_tensor(stride_qm),
            gl.to_tensor(stride_kb),
            gl.to_tensor(stride_kn),
            gl.to_tensor(stride_vb),
            gl.to_tensor(stride_vn),
            gl.to_tensor(stride_oh),
            gl.to_tensor(stride_om),
            gl.to_tensor(stride_lh),
        )

    @gluon.jit
    def make_q_ptrs(
        self,
        config: AttnFwdConfig,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct Q pointers for the current M block.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param SWAP_AB: whether the K dimension precedes the M dimension
        :type SWAP_AB: bool

        :return: Q pointers of shape [TILE_M, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_M]
        """
        if config.PACK_GQA:
            return make_pack_gqa_ptrs(
                base_ptr=self.q_base_ptr,
                m_block=config.m_block,
                head_idx=config.head_idx,
                stride_head=self.stride_qh,
                stride_seq=self.stride_qm,
                offs_m=config.copy_q_row_m_offs(),
                offs_k=config.copy_q_col_k_offs(),
                TILE_K=config.TILE_K,
                QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA,
                SWAP_AB=SWAP_AB,
            )
        return make_ptrs(
            base_ptr=self.q_base_ptr,
            mn_block=config.m_block,
            stride_seq=self.stride_qm,
            offs_mn=config.copy_q_row_m_offs(),
            offs_k=config.copy_q_col_k_offs(),
            TILE_K=config.TILE_K,
            SWAP_AB=SWAP_AB,
        )

    @gluon.jit
    def make_k_ptrs(
        self,
        config: AttnFwdConfig,
        n_block: gl.tensor,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct K pointers for an N block.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param n_block: block index along the N dimension
        :type n_block: tensor
        :param SWAP_AB: whether the K dimension precedes the N dimension
        :type SWAP_AB: bool

        :return: K pointers of shape [TILE_N, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_N]
        """
        return make_ptrs(
            base_ptr=self.k_base_ptr,
            mn_block=n_block,
            stride_seq=self.stride_kn,
            offs_mn=config.copy_k_row_n_offs(),
            offs_k=config.copy_k_col_k_offs(),
            TILE_K=config.TILE_K,
            SWAP_AB=SWAP_AB,
        )

    @gluon.jit
    def make_v_ptrs(
        self,
        config: AttnFwdConfig,
        n_block: gl.tensor,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct V pointers for an N block.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param n_block: block index along the N dimension
        :type n_block: tensor
        :param SWAP_AB: whether the K dimension precedes the N dimension
        :type SWAP_AB: bool

        :return: V pointers of shape [TILE_N, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_N]
        """
        return make_ptrs(
            base_ptr=self.v_base_ptr,
            mn_block=n_block,
            stride_seq=self.stride_vn,
            offs_mn=config.copy_v_row_n_offs(),
            offs_k=config.copy_v_col_k_offs(),
            TILE_K=config.TILE_K,
            SWAP_AB=SWAP_AB,
        )

    @gluon.jit
    def make_out_ptrs(
        self,
        config: AttnFwdConfig,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct O pointers for the current M block.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param SWAP_AB: whether the K dimension precedes the M dimension
        :type SWAP_AB: bool

        :return: O pointers of shape [TILE_M, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_M]
        """
        if config.PACK_GQA:
            return make_pack_gqa_ptrs(
                base_ptr=self.out_base_ptr,
                m_block=config.m_block,
                head_idx=config.head_idx,
                stride_head=self.stride_oh,
                stride_seq=self.stride_om,
                offs_m=config.copy_o_row_m_offs()
                if not config.IS_SPLIT_KV
                else config.mma_o_row_m_offs(),
                offs_k=config.copy_o_col_k_offs()
                if not config.IS_SPLIT_KV
                else config.mma_o_col_k_offs(),
                TILE_K=config.TILE_K,
                QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA,
                SWAP_AB=SWAP_AB,
            )
        return make_ptrs(
            base_ptr=self.out_base_ptr,
            mn_block=config.m_block,
            stride_seq=self.stride_om,
            offs_mn=config.copy_o_row_m_offs()
            if not config.IS_SPLIT_KV
            else config.mma_o_row_m_offs(),
            offs_k=config.copy_o_col_k_offs()
            if not config.IS_SPLIT_KV
            else config.mma_o_col_k_offs(),
            TILE_K=config.TILE_K,
            SWAP_AB=SWAP_AB,
        )

    @gluon.jit
    def make_lse_ptrs(
        self,
        config: AttnFwdConfig,
    ) -> gl.tensor:
        """
        Construct LSE pointers for the current M block.

        :param config: attention forward configuration
        :type config: AttnFwdConfig

        :return: LSE pointers of shape [TILE_M]
        """
        if config.PACK_GQA:
            return make_pack_gqa_ptrs(
                base_ptr=self.lse_base_ptr,
                m_block=config.m_block,
                head_idx=config.head_idx,
                stride_head=self.stride_lh,
                stride_seq=1,
                offs_m=config.mma_s_row_m_offs(),
                offs_k=config.mma_s_row_m_offs(),
                TILE_K=1,
                QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA,
                SWAP_AB=False,
            )
        return make_ptrs(
            base_ptr=self.lse_base_ptr,
            mn_block=config.m_block,
            stride_seq=1,
            offs_mn=config.mma_s_row_m_offs(),
            offs_k=None,
            TILE_K=1,
            SWAP_AB=False,
        )

    @gluon.jit
    def make_q_predicate(self, config: AttnFwdConfig) -> gl.tensor:
        """
        Construct the sequence length predicate for copying Q.

        :param config: attention forward configuration
        :type config: AttnFwdConfig

        :return: Q sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=config.m_block,
            actual_seqlen=config.actual_seqlen_q,
            offs_mn=config.copy_q_row_m_offs()[:, None],
            TILE_MN=config.TILE_M,
            QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA if config.PACK_GQA else 1,
        )

    @gluon.jit
    def make_k_predicate(
        self,
        config: AttnFwdConfig,
        n_block: gl.tensor,
    ) -> gl.tensor:
        """
        Construct the sequence length predicate for copying K.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param n_block: current N block index
        :type n_block: tensor

        :return: K sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=n_block,
            actual_seqlen=config.actual_seqlen_k,
            offs_mn=config.copy_k_row_n_offs()[:, None],
            TILE_MN=config.TILE_N,
        )

    @gluon.jit
    def make_v_predicate(
        self,
        config: AttnFwdConfig,
        n_block: gl.tensor,
    ) -> gl.tensor:
        """
        Construct the sequence length predicate for copying V.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param n_block: current N block index
        :type n_block: tensor

        :return: V sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=n_block,
            actual_seqlen=config.actual_seqlen_k,
            offs_mn=config.copy_v_row_n_offs()[:, None],
            TILE_MN=config.TILE_N,
        )

    @gluon.jit
    def make_out_predicate(self, config: AttnFwdConfig) -> gl.tensor:
        """
        Construct the sequence length predicate for storing O.

        :param config: attention forward configuration
        :type config: AttnFwdConfig

        :return: O sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=config.m_block,
            actual_seqlen=config.actual_seqlen_q,
            offs_mn=config.copy_o_row_m_offs()[:, None]
            if not config.IS_SPLIT_KV
            else config.mma_o_row_m_offs()[:, None],
            TILE_MN=config.TILE_M,
            QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA if config.PACK_GQA else 1,
        )

    @gluon.jit
    def make_lse_predicate(self, config: AttnFwdConfig) -> gl.tensor:
        """
        Construct the sequence length predicate for storing LSE.

        :param config: attention forward configuration
        :type config: AttnFwdConfig

        :return: LSE sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=config.m_block,
            actual_seqlen=config.actual_seqlen_q,
            offs_mn=config.mma_s_row_m_offs(),
            TILE_MN=config.TILE_M,
            QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA if config.PACK_GQA else 1,
        )


@aggregate
class AttnBwdPointerScheduler:
    q_base_ptr: gl.tensor | gl.constexpr
    k_base_ptr: gl.tensor | gl.constexpr
    v_base_ptr: gl.tensor | gl.constexpr
    lse_base_ptr: gl.tensor | gl.constexpr
    do_base_ptr: gl.tensor | gl.constexpr
    dpsum_base_ptr: gl.tensor | gl.constexpr
    dq_accum_base_ptr: gl.tensor | gl.constexpr
    dk_base_ptr: gl.tensor | gl.constexpr
    dv_base_ptr: gl.tensor | gl.constexpr
    stride_qm: gl.tensor
    stride_kn: gl.tensor
    stride_vn: gl.tensor
    stride_dom: gl.tensor
    stride_dqam: gl.tensor
    stride_dkn: gl.tensor
    stride_dvn: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        q_base_ptr,
        k_base_ptr,
        v_base_ptr,
        lse_base_ptr,
        do_base_ptr,
        dpsum_base_ptr,
        dq_accum_base_ptr,
        dk_base_ptr,
        dv_base_ptr,
        stride_qm,
        stride_kn,
        stride_vn,
        stride_dom,
        stride_dqam,
        stride_dkn,
        stride_dvn,
    ):
        self.q_base_ptr = q_base_ptr if q_base_ptr is not None else gl.constexpr(None)
        self.k_base_ptr = k_base_ptr if k_base_ptr is not None else gl.constexpr(None)
        self.v_base_ptr = v_base_ptr if v_base_ptr is not None else gl.constexpr(None)
        self.lse_base_ptr = lse_base_ptr if lse_base_ptr is not None else gl.constexpr(None)
        self.do_base_ptr = do_base_ptr if do_base_ptr is not None else gl.constexpr(None)
        self.dpsum_base_ptr = dpsum_base_ptr if dpsum_base_ptr is not None else gl.constexpr(None)
        self.dq_accum_base_ptr = (
            dq_accum_base_ptr if dq_accum_base_ptr is not None else gl.constexpr(None)
        )
        self.dk_base_ptr = dk_base_ptr if dk_base_ptr is not None else gl.constexpr(None)
        self.dv_base_ptr = dv_base_ptr if dv_base_ptr is not None else gl.constexpr(None)
        self.stride_qm = stride_qm
        self.stride_kn = stride_kn
        self.stride_vn = stride_vn
        self.stride_dom = stride_dom
        self.stride_dqam = stride_dqam
        self.stride_dkn = stride_dkn
        self.stride_dvn = stride_dvn

    @staticmethod
    @gluon.jit
    def create(
        config: AttnBwdConfig,
        Q: gl.tensor = None,
        K: gl.tensor = None,
        V: gl.tensor = None,
        LSELog2: gl.tensor = None,
        dO: gl.tensor = None,
        dPsum: gl.tensor = None,
        dQaccum: gl.tensor = None,
        dK: gl.tensor = None,
        dV: gl.tensor = None,
        stride_qb: gl.tensor = 0,
        stride_qh: gl.tensor = 0,
        stride_qm: gl.tensor = 0,
        stride_kb: gl.tensor = 0,
        stride_kh: gl.tensor = 0,
        stride_kn: gl.tensor = 0,
        stride_vb: gl.tensor = 0,
        stride_vh: gl.tensor = 0,
        stride_vn: gl.tensor = 0,
        stride_lb: gl.tensor = 0,
        stride_lh: gl.tensor = 0,
        stride_dob: gl.tensor = 0,
        stride_doh: gl.tensor = 0,
        stride_dom: gl.tensor = 0,
        stride_pb: gl.tensor = 0,
        stride_ph: gl.tensor = 0,
        stride_dqab: gl.tensor = 0,
        stride_dqah: gl.tensor = 0,
        stride_dqam: gl.tensor = 0,
        stride_dkb: gl.tensor = 0,
        stride_dkh: gl.tensor = 0,
        stride_dkn: gl.tensor = 0,
        stride_dks: gl.tensor = 0,
        stride_dvb: gl.tensor = 0,
        stride_dvh: gl.tensor = 0,
        stride_dvn: gl.tensor = 0,
        stride_dvs: gl.tensor = 0,
    ) -> "AttnBwdPointerScheduler":
        """
        Build backward base pointers.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param Q: Q tensor base pointer
        :type Q: tensor
        :param K: K tensor base pointer
        :type K: tensor
        :param V: V tensor base pointer
        :type V: tensor
        :param LSELog2: LSELog2 tensor base pointer
        :type LSELog2: tensor
        :param dO: dO tensor base pointer
        :type dO: tensor
        :param dPsum: dPsum tensor base pointer
        :type dPsum: tensor
        :param dQaccum: dQaccum tensor base pointer
        :type dQaccum: tensor
        :param dK: dK tensor base pointer
        :type dK: tensor
        :param dV: dV tensor base pointer
        :type dV: tensor
        :param stride_qb: Q batch stride
        :type stride_qb: tensor
        :param stride_qh: Q head stride
        :type stride_qh: tensor
        :param stride_qm: Q sequence stride
        :type stride_qm: tensor
        :param stride_kb: K batch stride
        :type stride_kb: tensor
        :param stride_kh: K head stride
        :type stride_kh: tensor
        :param stride_kn: K sequence stride
        :type stride_kn: tensor
        :param stride_vb: V batch stride
        :type stride_vb: tensor
        :param stride_vh: V head stride
        :type stride_vh: tensor
        :param stride_vn: V sequence stride
        :type stride_vn: tensor
        :param stride_lb: LSELog2 batch stride
        :type stride_lb: tensor
        :param stride_lh: LSELog2 head stride
        :type stride_lh: tensor
        :param stride_dob: dO batch stride
        :type stride_dob: tensor
        :param stride_doh: dO head stride
        :type stride_doh: tensor
        :param stride_dom: dO sequence stride
        :type stride_dom: tensor
        :param stride_pb: dPsum batch stride
        :type stride_pb: tensor
        :param stride_ph: dPsum head stride
        :type stride_ph: tensor
        :param stride_dqab: dQaccum batch stride
        :type stride_dqab: tensor
        :param stride_dqah: dQaccum head stride
        :type stride_dqah: tensor
        :param stride_dqam: dQaccum sequence stride
        :type stride_dqam: tensor
        :param stride_dkb: dK batch stride
        :type stride_dkb: tensor
        :param stride_dkh: dK head stride
        :type stride_dkh: tensor
        :param stride_dkn: dK sequence stride
        :type stride_dkn: tensor
        :param stride_dks: dK split stride
        :type stride_dks: tensor
        :param stride_dvb: dV batch stride
        :type stride_dvb: tensor
        :param stride_dvh: dV head stride
        :type stride_dvh: tensor
        :param stride_dvn: dV sequence stride
        :type stride_dvn: tensor
        :param stride_dvs: dV split stride
        :type stride_dvs: tensor

        :return: backward pointer scheduler for the selected batch, head, and split
        """
        # Initialize base pointers
        q_base_ptr = (
            offset_batch_Q(
                base_ptr=Q + config.head_idx * stride_qh,
                batch_idx=config.batch_idx,
                offset=config.offset_q,
                padded_offset=config.padded_offset_q,
                stride_batch=stride_qb,
                stride_seq=stride_qm,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
                USE_PADDED=False,
            )
            if Q is not None
            else None
        )
        k_base_ptr = (
            offset_batch_K(
                base_ptr=K + config.head_kv_idx * stride_kh,
                batch_idx=config.batch_idx,
                offset=config.offset_k,
                padded_offset=config.padded_offset_k,
                stride_batch=stride_kb,
                stride_seq=stride_kn,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_K,
                USE_PADDED=False,
            )
            if K is not None
            else None
        )
        v_base_ptr = (
            offset_batch_K(
                base_ptr=V + config.head_kv_idx * stride_vh,
                batch_idx=config.batch_idx,
                offset=config.offset_k,
                padded_offset=config.padded_offset_k,
                stride_batch=stride_vb,
                stride_seq=stride_vn,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_K,
                USE_PADDED=False,
            )
            if V is not None
            else None
        )
        lse_base_ptr = (
            offset_batch_Q(
                base_ptr=LSELog2 + config.head_idx * stride_lh,
                batch_idx=config.batch_idx,
                offset=config.offset_q,
                padded_offset=config.padded_offset_q,
                stride_batch=stride_lb,
                stride_seq=1,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
                USE_PADDED=True,
            )
            if LSELog2 is not None
            else None
        )
        do_base_ptr = (
            offset_batch_Q(
                base_ptr=dO + config.head_idx * stride_doh,
                batch_idx=config.batch_idx,
                offset=config.offset_q,
                padded_offset=config.padded_offset_q,
                stride_batch=stride_dob,
                stride_seq=stride_dom,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
                USE_PADDED=False,
            )
            if dO is not None
            else None
        )
        dpsum_base_ptr = (
            offset_batch_Q(
                base_ptr=dPsum + config.head_idx * stride_ph,
                batch_idx=config.batch_idx,
                offset=config.offset_q,
                padded_offset=config.padded_offset_q,
                stride_batch=stride_pb,
                stride_seq=1,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
                USE_PADDED=True,
            )
            if dPsum is not None
            else None
        )
        dq_accum_base_ptr = (
            offset_batch_Q(
                base_ptr=dQaccum + config.head_idx * stride_dqah,
                batch_idx=config.batch_idx,
                offset=config.offset_q,
                padded_offset=config.padded_offset_q,
                stride_batch=stride_dqab,
                stride_seq=stride_dqam,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
                USE_PADDED=True,
            )
            if dQaccum is not None
            else None
        )
        dk_base_ptr = (
            offset_batch_K(
                base_ptr=dK + config.head_kv_idx * stride_dkh,
                batch_idx=config.batch_idx,
                offset=config.offset_k,
                padded_offset=config.padded_offset_k,
                stride_batch=stride_dkb,
                stride_seq=stride_dkn,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_K,
                USE_PADDED=config.IS_SPLIT_QO,
            )
            if dK is not None
            else None
        )
        dv_base_ptr = (
            offset_batch_K(
                base_ptr=dV + config.head_kv_idx * stride_dvh,
                batch_idx=config.batch_idx,
                offset=config.offset_k,
                padded_offset=config.padded_offset_k,
                stride_batch=stride_dvb,
                stride_seq=stride_dvn,
                HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_K,
                USE_PADDED=config.IS_SPLIT_QO,
            )
            if dV is not None
            else None
        )

        # For split QO, offset key and value gradients base pointers by split_idx
        if config.IS_SPLIT_QO:
            if dK is not None:
                dk_base_ptr += config.split_idx * stride_dks
            if dV is not None:
                dv_base_ptr += config.split_idx * stride_dvs

        return AttnBwdPointerScheduler(
            q_base_ptr,
            k_base_ptr,
            v_base_ptr,
            lse_base_ptr,
            do_base_ptr,
            dpsum_base_ptr,
            dq_accum_base_ptr,
            dk_base_ptr,
            dv_base_ptr,
            gl.to_tensor(stride_qm),
            gl.to_tensor(stride_kn),
            gl.to_tensor(stride_vn),
            gl.to_tensor(stride_dom),
            gl.to_tensor(stride_dqam),
            gl.to_tensor(stride_dkn),
            gl.to_tensor(stride_dvn),
        )

    @gluon.jit
    def make_q_ptrs(
        self,
        config: AttnBwdConfig,
        m_block: gl.tensor,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct Q pointers for an M block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param m_block: block index along the M dimension
        :type m_block: tensor
        :param SWAP_AB: whether the K dimension precedes the M dimension
        :type SWAP_AB: bool

        :return: Q pointers of shape [TILE_M, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_M]
        """
        return make_ptrs(
            base_ptr=self.q_base_ptr,
            mn_block=m_block,
            stride_seq=self.stride_qm,
            offs_mn=config.copy_q_row_m_offs(),
            offs_k=config.copy_q_col_k_offs(),
            TILE_K=config.TILE_K,
            SWAP_AB=SWAP_AB,
        )

    @gluon.jit
    def make_k_ptrs(
        self,
        config: AttnBwdConfig,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct K pointers for the current N block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param SWAP_AB: whether the K dimension precedes the N dimension
        :type SWAP_AB: bool

        :return: K pointers of shape [TILE_N, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_N]
        """
        return make_ptrs(
            base_ptr=self.k_base_ptr,
            mn_block=config.n_block,
            stride_seq=self.stride_kn,
            offs_mn=config.copy_k_row_n_offs(),
            offs_k=config.copy_k_col_k_offs(),
            TILE_K=config.TILE_K,
            SWAP_AB=SWAP_AB,
        )

    @gluon.jit
    def make_v_ptrs(
        self,
        config: AttnBwdConfig,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct V pointers for the current N block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param SWAP_AB: whether the K dimension precedes the N dimension
        :type SWAP_AB: bool

        :return: V pointers of shape [TILE_N, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_N]
        """
        return make_ptrs(
            base_ptr=self.v_base_ptr,
            mn_block=config.n_block,
            stride_seq=self.stride_vn,
            offs_mn=config.copy_v_row_n_offs(),
            offs_k=config.copy_v_col_k_offs(),
            TILE_K=config.TILE_K,
            SWAP_AB=SWAP_AB,
        )

    @gluon.jit
    def make_lse_ptrs(
        self,
        config: AttnBwdConfig,
        m_block: gl.tensor,
    ) -> gl.tensor:
        """
        Construct LSE pointers for an M block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param m_block: block index along the M dimension
        :type m_block: tensor

        :return: LSE pointers of shape [TILE_M]
        """
        return make_ptrs(
            base_ptr=self.lse_base_ptr,
            mn_block=m_block,
            stride_seq=1,
            offs_mn=config.copy_q_row_m_offs(),
            offs_k=None,
            TILE_K=1,
            SWAP_AB=False,
        )

    @gluon.jit
    def make_do_ptrs(
        self,
        config: AttnBwdConfig,
        m_block: gl.tensor,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct dO pointers for an M block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param m_block: block index along the M dimension
        :type m_block: tensor
        :param SWAP_AB: whether the K dimension precedes the M dimension
        :type SWAP_AB: bool

        :return: dO pointers of shape [TILE_M, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_M]
        """
        return make_ptrs(
            base_ptr=self.do_base_ptr,
            mn_block=m_block,
            stride_seq=self.stride_dom,
            offs_mn=config.copy_do_row_m_offs(),
            offs_k=config.copy_do_col_k_offs(),
            TILE_K=config.TILE_K,
            SWAP_AB=SWAP_AB,
        )

    @gluon.jit
    def make_dpsum_ptrs(
        self,
        config: AttnBwdConfig,
        m_block: gl.tensor,
    ) -> gl.tensor:
        """
        Construct dPsum pointers for an M block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param m_block: block index along the M dimension
        :type m_block: tensor

        :return: dPsum pointers of shape [TILE_M]
        """
        return make_ptrs(
            base_ptr=self.dpsum_base_ptr,
            mn_block=m_block,
            stride_seq=1,
            offs_mn=config.copy_do_row_m_offs(),
            offs_k=None,
            TILE_K=1,
            SWAP_AB=False,
        )

    @gluon.jit
    def make_dq_accum_ptrs(
        self,
        config: AttnBwdConfig,
        m_block: gl.tensor,
        SWAP_AB: gl.constexpr = True,
    ) -> gl.tensor:
        """
        Construct dQaccum pointers for an M block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param m_block: block index along the M dimension
        :type m_block: tensor
        :param SWAP_AB: whether the K dimension precedes the M dimension
        :type SWAP_AB: bool

        :return: dQaccum pointers of shape [TILE_M, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_M]
        """
        return make_ptrs(
            base_ptr=self.dq_accum_base_ptr,
            mn_block=m_block,
            stride_seq=self.stride_dqam,
            offs_mn=config.mma_dq_col_m_offs(),
            offs_k=config.mma_dq_row_k_offs(),
            TILE_K=config.TILE_K,
            SWAP_AB=SWAP_AB,
        )

    @gluon.jit
    def make_dk_ptrs(
        self,
        config: AttnBwdConfig,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct dK pointers for the current N block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param SWAP_AB: whether the K dimension precedes the N dimension
        :type SWAP_AB: bool

        :return: dK pointers of shape [TILE_N, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_N]
        """
        return make_ptrs(
            base_ptr=self.dk_base_ptr,
            mn_block=config.n_block,
            stride_seq=self.stride_dkn,
            offs_mn=config.mma_dk_row_n_offs()
            if config.IS_SPLIT_QO or config.QHEAD_PER_KVHEAD > 1
            else config.copy_dk_row_n_offs(),
            offs_k=config.mma_dk_col_k_offs()
            if config.IS_SPLIT_QO or config.QHEAD_PER_KVHEAD > 1
            else config.copy_dk_col_k_offs(),
            TILE_K=config.TILE_K,
            SWAP_AB=SWAP_AB,
        )

    @gluon.jit
    def make_dv_ptrs(
        self,
        config: AttnBwdConfig,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct dV pointers for the current N block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param SWAP_AB: whether the K dimension precedes the N dimension
        :type SWAP_AB: bool

        :return: dV pointers of shape [TILE_N, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_N]
        """
        return make_ptrs(
            base_ptr=self.dv_base_ptr,
            mn_block=config.n_block,
            stride_seq=self.stride_dvn,
            offs_mn=config.mma_dv_row_n_offs()
            if config.IS_SPLIT_QO or config.QHEAD_PER_KVHEAD > 1
            else config.copy_dv_row_n_offs(),
            offs_k=config.mma_dv_col_k_offs()
            if config.IS_SPLIT_QO or config.QHEAD_PER_KVHEAD > 1
            else config.copy_dv_col_k_offs(),
            TILE_K=config.TILE_K,
            SWAP_AB=SWAP_AB,
        )

    @gluon.jit
    def make_q_predicate(
        self,
        config: AttnBwdConfig,
        m_block: gl.tensor,
    ) -> gl.tensor:
        """
        Construct the sequence length predicate for copying Q.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param m_block: current M block index
        :type m_block: tensor

        :return: Q sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=m_block,
            actual_seqlen=config.actual_seqlen_q,
            offs_mn=config.copy_q_row_m_offs()[:, None],
            TILE_MN=config.TILE_M,
        )

    @gluon.jit
    def make_k_predicate(self, config: AttnBwdConfig) -> gl.tensor:
        """
        Construct the sequence length predicate for copying K.

        :param config: attention backward configuration
        :type config: AttnBwdConfig

        :return: K sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=config.n_block,
            actual_seqlen=config.actual_seqlen_k,
            offs_mn=config.copy_k_row_n_offs()[:, None],
            TILE_MN=config.TILE_N,
        )

    @gluon.jit
    def make_v_predicate(self, config: AttnBwdConfig) -> gl.tensor:
        """
        Construct the sequence length predicate for copying V.

        :param config: attention backward configuration
        :type config: AttnBwdConfig

        :return: V sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=config.n_block,
            actual_seqlen=config.actual_seqlen_k,
            offs_mn=config.copy_v_row_n_offs()[:, None],
            TILE_MN=config.TILE_N,
        )

    @gluon.jit
    def make_lse_predicate(
        self,
        config: AttnBwdConfig,
        m_block: gl.tensor,
    ) -> gl.tensor:
        """
        Construct the sequence length predicate for copying LSE.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param m_block: current M block index
        :type m_block: tensor

        :return: LSE sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=m_block,
            actual_seqlen=config.actual_seqlen_q,
            offs_mn=config.copy_q_row_m_offs(),
            TILE_MN=config.TILE_M,
        )

    @gluon.jit
    def make_do_predicate(
        self,
        config: AttnBwdConfig,
        m_block: gl.tensor,
    ) -> gl.tensor:
        """
        Construct the sequence length predicate for copying dO.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param m_block: current M block index
        :type m_block: tensor

        :return: dO sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=m_block,
            actual_seqlen=config.actual_seqlen_q,
            offs_mn=config.copy_do_row_m_offs()[:, None],
            TILE_MN=config.TILE_M,
        )

    @gluon.jit
    def make_dpsum_predicate(
        self,
        config: AttnBwdConfig,
        m_block: gl.tensor,
    ) -> gl.tensor:
        """
        Construct the sequence length predicate for copying dPsum.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param m_block: current M block index
        :type m_block: tensor

        :return: dPsum sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=m_block,
            actual_seqlen=config.actual_seqlen_q,
            offs_mn=config.copy_do_row_m_offs(),
            TILE_MN=config.TILE_M,
        )

    @gluon.jit
    def make_dk_predicate(self, config: AttnBwdConfig) -> gl.tensor:
        """
        Construct the sequence length predicate for copying dK.

        :param config: attention backward configuration
        :type config: AttnBwdConfig

        :return: dK sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=config.n_block,
            actual_seqlen=config.actual_seqlen_k,
            offs_mn=config.mma_dk_row_n_offs()[:, None]
            if config.IS_SPLIT_QO or config.QHEAD_PER_KVHEAD > 1
            else config.copy_dk_row_n_offs()[:, None],
            TILE_MN=config.TILE_N,
        )

    @gluon.jit
    def make_dv_predicate(self, config: AttnBwdConfig) -> gl.tensor:
        """
        Construct the sequence length predicate for copying dV.

        :param config: attention backward configuration
        :type config: AttnBwdConfig

        :return: dV sequence length predicate
        """
        return make_seqlen_predicate(
            mn_block=config.n_block,
            actual_seqlen=config.actual_seqlen_k,
            offs_mn=config.mma_dv_row_n_offs()[:, None]
            if config.IS_SPLIT_QO or config.QHEAD_PER_KVHEAD > 1
            else config.copy_dv_row_n_offs()[:, None],
            TILE_MN=config.TILE_N,
        )


@aggregate
class AttnMaskScheduler:
    fixed_block: gl.tensor
    actual_seqlen_q: gl.tensor
    actual_seqlen_k: gl.tensor
    window_size_sink: gl.tensor
    window_size_left: gl.tensor
    window_size_right: gl.tensor
    window_size_near: gl.tensor
    TILE_M: gl.constexpr
    TILE_N: gl.constexpr
    QHEAD_PER_KVHEAD_PACKGQA: gl.constexpr
    SWAP_AB: gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self,
        fixed_block,
        actual_seqlen_q,
        actual_seqlen_k,
        window_size_sink,
        window_size_left,
        window_size_right,
        window_size_near,
        TILE_M,
        TILE_N,
        QHEAD_PER_KVHEAD_PACKGQA,
        SWAP_AB,
    ):
        self.fixed_block = fixed_block
        self.actual_seqlen_q = actual_seqlen_q
        self.actual_seqlen_k = actual_seqlen_k
        self.window_size_sink = window_size_sink
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.window_size_near = window_size_near
        self.TILE_M = gl.constexpr(TILE_M)
        self.TILE_N = gl.constexpr(TILE_N)
        self.QHEAD_PER_KVHEAD_PACKGQA = gl.constexpr(QHEAD_PER_KVHEAD_PACKGQA)
        self.SWAP_AB = gl.constexpr(SWAP_AB)

    @staticmethod
    @gluon.jit
    def create(
        config: "AttnFwdConfig | AttnBwdConfig",
        SWAP_AB: gl.constexpr = False,
    ) -> "AttnMaskScheduler":
        """
        Build a mask scheduler from an attention configuration.

        :param config: forward or backward configuration
        :type config: AttnFwdConfig or AttnBwdConfig
        :param SWAP_AB: boolean flag indicating if M and N are swapped for backward
        :type SWAP_AB: bool

        :return: mask scheduler bound to the fixed block and sequence metadata
        """
        if not SWAP_AB:
            return AttnMaskScheduler(
                config.m_block,
                config.actual_seqlen_q,
                config.actual_seqlen_k,
                config.window_size_sink,
                config.window_size_left,
                config.window_size_right,
                config.window_size_near,
                config.TILE_M,
                config.TILE_N,
                config.QHEAD_PER_KVHEAD_PACKGQA,
                False,
            )
        else:
            return AttnMaskScheduler(
                config.n_block,
                config.actual_seqlen_q,
                config.actual_seqlen_k,
                config.window_size_sink,
                config.window_size_left,
                config.window_size_right,
                config.window_size_near,
                config.TILE_M,
                config.TILE_N,
                1,
                True,
            )

    @gluon.jit
    def apply_mask(
        self,
        acc_S: gl.tensor,
        iter_block: gl.tensor,
        offs_m: gl.tensor,
        offs_n: gl.tensor,
        MASK_SEQLEN: gl.constexpr = True,
        MASK_CAUSAL: gl.constexpr = False,
        MASK_LOCAL: gl.constexpr = False,
        MASK_SINK: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Apply the selected seqlen, causal, local, and sink masks to the attention scores.

        :param acc_S: attention scores
        :type acc_S: tensor
        :param iter_block: block index of the iterated dimension
        :type iter_block: tensor
        :param offs_m: offsets within the M dimension
        :type offs_m: tensor
        :param offs_n: offsets within the N dimension
        :type offs_n: tensor
        :param MASK_SEQLEN: boolean flag indicating if seqlen masking is required
        :type MASK_SEQLEN: bool
        :param MASK_CAUSAL: boolean flag indicating if causal masking is required
        :type MASK_CAUSAL: bool
        :param MASK_LOCAL: boolean flag indicating if local masking is required
        :type MASK_LOCAL: bool
        :param MASK_SINK: boolean flag indicating if sink masking is required
        :type MASK_SINK: bool

        :return: masked attention scores
        """
        if not self.SWAP_AB:
            m_block = self.fixed_block
            n_block = iter_block
        else:
            m_block = iter_block
            n_block = self.fixed_block
        return apply_mask(
            acc_S=acc_S,
            m_block=m_block,
            n_block=n_block,
            offs_m=offs_m,
            offs_n=offs_n,
            seqlen_q=self.actual_seqlen_q,
            seqlen_k=self.actual_seqlen_k,
            window_size_sink=self.window_size_sink,
            window_size_left=self.window_size_left,
            window_size_right=self.window_size_right,
            window_size_near=self.window_size_near,
            MASK_SEQLEN=MASK_SEQLEN,
            MASK_CAUSAL=MASK_CAUSAL,
            MASK_LOCAL=MASK_LOCAL,
            MASK_SINK=MASK_SINK,
            TILE_M=self.TILE_M,
            TILE_N=self.TILE_N,
            QHEAD_PER_KVHEAD_PACKGQA=self.QHEAD_PER_KVHEAD_PACKGQA,
            SWAP_AB=self.SWAP_AB,
        )


@aggregate
class SoftmaxScheduler:
    softmax_scale_log2: gl.tensor
    value_scale: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        softmax_scale_log2,
        value_scale,
    ):
        self.softmax_scale_log2 = softmax_scale_log2
        self.value_scale = value_scale

    @staticmethod
    @gluon.jit
    def create(
        config: "AttnFwdConfig | AttnBwdConfig",
    ) -> "SoftmaxScheduler":
        """
        Build a softmax scheduler from an attention configuration.

        :param config: forward or backward configuration
        :type config: AttnFwdConfig or AttnBwdConfig

        :return: softmax scheduler carrying score and value scales
        """
        return SoftmaxScheduler(
            config.softmax_scale_log2,
            config.value_scale,
        )

    @gluon.jit
    def online_softmax(
        self,
        acc_S: gl.tensor,
        row_max: gl.tensor,
        row_sum: gl.tensor,
        row_max_curr: gl.tensor = None,
        CHECK_INF: gl.constexpr = False,
        PARTIAL_SUM: gl.constexpr = False,
    ) -> tuple[gl.tensor, gl.tensor, gl.tensor, gl.tensor]:
        """
        Apply online softmax and update its running row statistics.

        :param acc_S: attention scores
        :type acc_S: tensor
        :param row_max: running maximum values per row
        :type row_max: tensor
        :param row_sum: running sum values per row
        :type row_sum: tensor
        :param row_max_curr: precomputed current row maximum values
        :type row_max_curr: tensor
        :param CHECK_INF: boolean flag indicating if negative infinity is clamped
        :type CHECK_INF: bool
        :param PARTIAL_SUM: boolean flag indicating if partial sums are retained
        :type PARTIAL_SUM: bool

        :return rP: online softmax probabilities for the current score
        :return row_max_new: updated running maximum values per row
        :return row_sum_new: updated running sum values per row
        :return row_scale: scaling factors for the previous output accumulator
        """
        return online_softmax(
            acc_S=acc_S,
            row_max=row_max,
            row_sum=row_sum,
            scale_log2=self.softmax_scale_log2,
            row_max_curr=row_max_curr,
            CHECK_INF=CHECK_INF,
            PARTIAL_SUM=PARTIAL_SUM,
        )

    @gluon.jit
    def score_skip(
        self,
        acc_S: gl.tensor,
        row_max: gl.tensor,
        row_sum: gl.tensor,
        softmax_threshold_log2: gl.tensor,
        PRED_SCOPE: gl.constexpr = None,
    ) -> tuple[gl.tensor, gl.tensor]:
        """
        Determine whether the current score can be skipped.

        :param acc_S: attention scores tensor
        :type acc_S: tensor
        :param row_max: running maximum values per row
        :type row_max: tensor
        :param row_sum: running sum values per row
        :type row_sum: tensor
        :param softmax_threshold_log2: softmax threshold in log2-domain
        :type softmax_threshold_log2: tensor
        :param PRED_SCOPE: predicate reduction scope
        :type PRED_SCOPE: str

        :return is_skip: boolean indicating whether the block can be skipped
        :return row_max_curr: current row maximum values
        """
        return score_skip(
            acc_S=acc_S,
            row_max=row_max,
            row_sum=row_sum,
            scale_log2=self.softmax_scale_log2,
            softmax_threshold_log2=softmax_threshold_log2,
            PRED_SCOPE=PRED_SCOPE,
        )

    @gluon.jit
    def prob_skip(
        self,
        rPlog2: gl.tensor,
        softmax_threshold_log2: gl.tensor,
        PRED_SCOPE: gl.constexpr = None,
    ) -> gl.tensor:
        """
        Determine whether the current block can be skipped based on the softmax threshold.

        :param rPlog2: attention probabilities tensor in log2-domain
        :type rPlog2: tensor
        :param softmax_threshold_log2: softmax threshold in log2-domain
        :type softmax_threshold_log2: tensor
        :param PRED_SCOPE: predicate reduction scope
        :type PRED_SCOPE: str

        :return is_skip: boolean indicating whether the block can be skipped
        """
        return prob_skip(
            rPlog2=rPlog2,
            softmax_threshold_log2=softmax_threshold_log2,
            PRED_SCOPE=PRED_SCOPE,
        )

    @gluon.jit
    def rescale_o(
        self,
        acc_O: gl.tensor,
        row_scale: gl.tensor,
    ) -> gl.tensor:
        """
        Rescale an output accumulator after an online softmax update.

        :param acc_O: output accumulator tensor
        :type acc_O: tensor
        :param row_scale: scaling factors for each query row
        :type row_scale: tensor

        :return: rescaled output accumulator
        """
        return rescale_o(
            acc_O=acc_O,
            row_scale=row_scale,
        )

    @gluon.jit
    def finalize(
        self,
        row_max: gl.tensor,
        row_sum: gl.tensor,
        IS_LOG2: gl.constexpr = False,
        CHECK_NAN: gl.constexpr = True,
    ) -> tuple[gl.tensor, gl.tensor]:
        """
        Finalize the online softmax output scale and logsumexp.

        :param row_max: final maximum values per row
        :type row_max: tensor
        :param row_sum: final sum values per row
        :type row_sum: tensor
        :param IS_LOG2: boolean flag indicating if logsumexp remains in log2-space
        :type IS_LOG2: bool
        :param CHECK_NAN: boolean flag indicating if invalid row sums are sanitized
        :type CHECK_NAN: bool

        :return row_scale: final scaling factors for the output accumulator
        :return rLSE: final logsumexp values per row
        """
        return finalize(
            row_max=row_max,
            row_sum=row_sum,
            scale_log2=self.softmax_scale_log2,
            final_scale=self.value_scale,
            IS_LOG2=IS_LOG2,
            CHECK_NAN=CHECK_NAN,
        )

    @gluon.jit
    def reduce_pred(
        self,
        predicates: gl.tensor,
        SCOPE: gl.constexpr = None,
    ) -> gl.tensor:
        """
        Reduce predicates with logical AND over the current execution partition.

        :param predicates: boolean predicate tensor of any rank
        :type predicates: tensor
        :param SCOPE: reduction scope, "warp", "cta", "partition", or None to skip reduction
        :type SCOPE: str

        :return: boolean indicating whether all predicates in the execution partition are true
        """
        return reduce_pred(predicates, SCOPE=SCOPE)
