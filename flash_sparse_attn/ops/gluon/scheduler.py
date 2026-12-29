# Copyright (c) 2026, Jingze Shi.
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from flash_sparse_attn.ops.gluon.seqlen_info import (
    get_seqlen_info_qk,
    get_visible_len,
    offset_batch_Q,
    offset_batch_K,
    make_ptrs,
    make_pack_gqa_ptrs,
    make_seqlen_predicate,
)
from flash_sparse_attn.ops.gluon.block_info import (
    AttnBlockRanges,
    get_n_block_min_max,
    get_m_block_min_max,
)
from flash_sparse_attn.ops.gluon.mask import apply_mask
from flash_sparse_attn.ops.gluon.softmax import (
    update_row_scale,
    compute_plog2,
    finalize_scale,
    finalize_lse,
    get_softmax_threshold,
    score_skip,
    prob_skip,
)


@gluon.aggregate
class AttnFwdGridIndex:
    """
    Identify the forward tile assigned to a program after grid decoding.

    :param m_block: query tile index in units of TILE_M rows, including packed heads
    :type m_block: tensor
    :param batch_idx: batch index of the current sequence pair
    :type batch_idx: tensor
    :param head_idx: query head index, or key head index when PackGQA is enabled
    :type head_idx: tensor
    :param head_kv_idx: key head index used for K, V and local window metadata
    :type head_kv_idx: tensor
    :param split_idx: KV split index, or zero for an unsplit traversal
    :type split_idx: tensor
    """

    m_block: gl.tensor
    batch_idx: gl.tensor
    head_idx: gl.tensor
    head_kv_idx: gl.tensor
    split_idx: gl.tensor

    @staticmethod
    @gluon.jit
    def create(
        num_heads: gl.tensor,
        program_ids: gl.tuple = None,
        NUM_SPLITS: gl.constexpr = None,
        QHEAD_PER_KVHEAD: gl.constexpr = None,
        PACK_GQA: gl.constexpr = False,
        IS_SPLIT_KV: gl.constexpr = False,
        IS_LPT: gl.constexpr = False,
    ) -> "AttnFwdGridIndex":
        """
        Decode the forward program IDs into attention grid indices.

        :param num_heads: logical heads per batch after GQA packing
        :type num_heads: tensor
        :param program_ids: physical (x, y, z) coordinates, defaulting to the current program IDs
        :type program_ids: tuple
        :param NUM_SPLITS: number of KV splits
        :type NUM_SPLITS: int
        :param QHEAD_PER_KVHEAD: ratio of query heads to key heads
        :type QHEAD_PER_KVHEAD: int
        :param PACK_GQA: boolean flag indicating if packed GQA is enabled
        :type PACK_GQA: bool
        :param IS_SPLIT_KV: boolean flag indicating if the KV range is split
        :type IS_SPLIT_KV: bool
        :param IS_LPT: reverse M blocks within head groups
        :type IS_LPT: bool

        :return: forward grid indices for the current program
        """
        if program_ids is None:
            program_ids = (gl.program_id(0), gl.program_id(1), gl.program_id(2))
        x, y, z = program_ids
        if IS_SPLIT_KV:
            z, split_idx = z // NUM_SPLITS, z % NUM_SPLITS
        else:
            split_idx = gl.to_tensor(0)

        if IS_LPT:
            head_batch_idx = x + gl.num_programs(0) * z
            m_block = gl.num_programs(1) - 1 - y
            head_idx = head_batch_idx % num_heads
            batch_idx = head_batch_idx // num_heads
        else:
            m_block, head_idx, batch_idx = x, y, z

        head_kv_idx = head_idx if PACK_GQA else head_idx // QHEAD_PER_KVHEAD
        return AttnFwdGridIndex(m_block, batch_idx, head_idx, head_kv_idx, split_idx)

    @gluon.jit
    def load_window_sizes(
        self,
        window_sizes: gl.tensor,
        stride_wh: gl.tensor,
        IS_LOCAL: gl.constexpr,
    ) -> tuple[gl.tensor, gl.tensor, gl.tensor, gl.tensor]:
        """
        Load the local-attention window sizes for the current key head.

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


@gluon.aggregate
class AttnBwdGridIndex:
    """
    Identify the backward tile assigned to a program after grid decoding.

    :param n_block: key tile index in units of TILE_N rows across all K stages
    :type n_block: tensor
    :param batch_idx: batch index of the current sequence pair
    :type batch_idx: tensor
    :param head_idx: query head index before mapping to a shared key head
    :type head_idx: tensor
    :param head_kv_idx: key head index used for K, V and local window metadata
    :type head_kv_idx: tensor
    :param split_idx: QO split index, or zero for an unsplit traversal
    :type split_idx: tensor
    """

    n_block: gl.tensor
    batch_idx: gl.tensor
    head_idx: gl.tensor
    head_kv_idx: gl.tensor
    split_idx: gl.tensor

    @staticmethod
    @gluon.jit
    def create(
        num_heads: gl.tensor,
        program_ids: gl.tuple = None,
        NUM_SPLITS: gl.constexpr = None,
        QHEAD_PER_KVHEAD: gl.constexpr = None,
        IS_SPLIT_QO: gl.constexpr = False,
        IS_LPT: gl.constexpr = False,
    ) -> "AttnBwdGridIndex":
        """
        Decode the backward program IDs into attention grid indices.

        :param num_heads: query heads per batch
        :type num_heads: tensor
        :param program_ids: physical (x, y, z) coordinates, defaulting to the current program IDs
        :type program_ids: tuple
        :param NUM_SPLITS: number of QO splits
        :type NUM_SPLITS: int
        :param QHEAD_PER_KVHEAD: ratio of query heads to key heads
        :type QHEAD_PER_KVHEAD: int
        :param IS_SPLIT_QO: boolean flag indicating if the QO range is split
        :type IS_SPLIT_QO: bool
        :param IS_LPT: traverse N blocks in ascending order within head groups
        :type IS_LPT: bool

        :return: backward grid indices for the current program
        """
        if program_ids is None:
            program_ids = (gl.program_id(0), gl.program_id(1), gl.program_id(2))
        x, y, z = program_ids
        if IS_SPLIT_QO:
            z, split_idx = z // NUM_SPLITS, z % NUM_SPLITS
        else:
            split_idx = gl.to_tensor(0)

        if IS_LPT:
            head_batch_idx = x + gl.num_programs(0) * z
            n_block = y
            head_idx = head_batch_idx % num_heads
            batch_idx = head_batch_idx // num_heads
        else:
            n_block, head_idx, batch_idx = x, y, z

        head_kv_idx = head_idx // QHEAD_PER_KVHEAD
        return AttnBwdGridIndex(n_block, batch_idx, head_idx, head_kv_idx, split_idx)

    @gluon.jit
    def load_window_sizes(
        self,
        window_sizes: gl.tensor,
        stride_wh: gl.tensor,
        IS_LOCAL: gl.constexpr,
    ) -> tuple[gl.tensor, gl.tensor, gl.tensor, gl.tensor]:
        """
        Load the local-attention window sizes for the current key head.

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


@gluon.aggregate
class AttnFwdWork:
    """
    Bind a forward grid tile to the sequence lengths, offsets and windows for its key head.

    :param batch_idx: batch index of the current sequence pair
    :type batch_idx: tensor
    :param head_idx: query head index, or key head index when PackGQA is enabled
    :type head_idx: tensor
    :param head_kv_idx: key head index used for K, V and local window metadata
    :type head_kv_idx: tensor
    :param split_idx: KV split index, or zero for an unsplit traversal
    :type split_idx: tensor
    :param m_block: query tile index in units of TILE_M rows, including packed heads
    :type m_block: tensor
    :param actual_seqlen_q: valid query token count before any GQA packing
    :type actual_seqlen_q: tensor
    :param actual_seqlen_k: valid key token count for this sequence
    :type actual_seqlen_k: tensor
    :param offset_q: first query row in flattened, unpadded storage
    :type offset_q: tensor
    :param offset_k: first key row in flattened, unpadded storage
    :type offset_k: tensor
    :param padded_offset_q: aligned query row in padded varlen storage, zero for fixed lengths
    :type padded_offset_q: tensor
    :param padded_offset_k: aligned key row in padded varlen storage, zero for fixed lengths
    :type padded_offset_k: tensor
    :param window_size_sink: number of prefix keys in the sink
    :type window_size_sink: tensor
    :param window_size_left: width of the distant local band in tokens
    :type window_size_left: tensor
    :param window_size_right: gap in tokens between the near and distant bands
    :type window_size_right: tensor
    :param window_size_near: width of the near-diagonal band in tokens
    :type window_size_near: tensor
    """

    batch_idx: gl.tensor
    head_idx: gl.tensor
    head_kv_idx: gl.tensor
    split_idx: gl.tensor
    m_block: gl.tensor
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


@gluon.aggregate
class AttnFwdConfig:
    """
    Share launch parameters and register layouts across forward work items.

    :param cu_seqlens_q: optional pointer to cumulative query sequence lengths
    :type cu_seqlens_q: tensor or None
    :param cu_seqlens_k: optional pointer to cumulative key sequence lengths
    :type cu_seqlens_k: tensor or None
    :param seqused_q: optional pointer to actual query sequence lengths
    :type seqused_q: tensor or None
    :param seqused_k: optional pointer to actual key sequence lengths
    :type seqused_k: tensor or None
    :param window_sizes: optional pointer to local window sizes for each key head
    :type window_sizes: tensor or None
    :param stride_wh: stride between adjacent key head window records in elements
    :type stride_wh: tensor
    :param QHEAD_PER_KVHEAD: number of query heads sharing one key head
    :type QHEAD_PER_KVHEAD: int
    :param softmax_scale: scale applied to attention scores
    :type softmax_scale: tensor
    :param softmax_scale_log2: base-2 score multiplier including Q and K scales
    :type softmax_scale_log2: tensor
    :param softmax_threshold: dimensionless multiple of uniform attention
    :type softmax_threshold: tensor
    :param value_scale: loaded V dequantization scale, or one for unquantized inputs
    :type value_scale: tensor
    :param seqlen_q: fixed query length or maximum query length for varlen batches
    :type seqlen_q: tensor
    :param seqlen_k: fixed key length or maximum key length for varlen batches
    :type seqlen_k: tensor
    :param head_dim: attention head dimension
    :type head_dim: tensor
    :param num_heads: logical heads per batch after GQA packing
    :type num_heads: tensor
    :param copy_q_layout: Q copy layout, or None if unused
    :type copy_q_layout: layout or None
    :param copy_k_layout: K copy layout, or None if unused
    :type copy_k_layout: layout or None
    :param copy_v_layout: V copy layout, or None if unused
    :type copy_v_layout: layout or None
    :param copy_o_layout: O copy layout, or None if unused
    :type copy_o_layout: layout or None
    :param copy_q_row_layout: row slice of the Q copy layout, or None if unused
    :type copy_q_row_layout: layout or None
    :param copy_q_col_layout: column slice of the Q copy layout, or None if unused
    :type copy_q_col_layout: layout or None
    :param copy_k_row_layout: row slice of the K copy layout, or None if unused
    :type copy_k_row_layout: layout or None
    :param copy_k_col_layout: column slice of the K copy layout, or None if unused
    :type copy_k_col_layout: layout or None
    :param copy_v_row_layout: row slice of the V copy layout, or None if unused
    :type copy_v_row_layout: layout or None
    :param copy_v_col_layout: column slice of the V copy layout, or None if unused
    :type copy_v_col_layout: layout or None
    :param copy_o_row_layout: row slice of the O copy layout, or None if unused
    :type copy_o_row_layout: layout or None
    :param copy_o_col_layout: column slice of the O copy layout, or None if unused
    :type copy_o_col_layout: layout or None
    :param mma_s_layout: S MMA layout, or None if unused
    :type mma_s_layout: layout or None
    :param mma_o_layout: O MMA layout, or None if unused
    :type mma_o_layout: layout or None
    :param mma_s_row_layout: row slice of the S MMA layout, or None if unused
    :type mma_s_row_layout: layout or None
    :param mma_s_col_layout: column slice of the S MMA layout, or None if unused
    :type mma_s_col_layout: layout or None
    :param mma_o_row_layout: row slice of the O MMA layout, or None if unused
    :type mma_o_row_layout: layout or None
    :param mma_o_col_layout: column slice of the O MMA layout, or None if unused
    :type mma_o_col_layout: layout or None
    :param softmax_threshold_layout: 1D layout for per-query sparse thresholds
    :type softmax_threshold_layout: layout
    :param PACK_GQA: boolean flag indicating if packed GQA is enabled
    :type PACK_GQA: bool
    :param QHEAD_PER_KVHEAD_PACKGQA: query rows per token, or one without packing
    :type QHEAD_PER_KVHEAD_PACKGQA: int
    :param NUM_SPLITS: number of KV splits
    :type NUM_SPLITS: int
    :param Q_STAGES: number of independent query subtiles sharing one key traversal
    :type Q_STAGES: int
    :param TILE_M: total query rows per work item across all Q stages
    :type TILE_M: int
    :param TILE_N: tile size along the N dimension
    :type TILE_N: int
    :param TILE_K: tile width along the head dimension
    :type TILE_K: int
    :param EVEN_M: whether query length masking can be omitted
    :type EVEN_M: bool
    :param EVEN_N: whether key length masking can be omitted
    :type EVEN_N: bool
    :param IS_CAUSAL: boolean flag indicating if the attention is causal
    :type IS_CAUSAL: bool
    :param IS_LOCAL: boolean flag indicating if local attention is enabled
    :type IS_LOCAL: bool
    :param IS_SPARSE: boolean flag indicating if sparse attention is enabled
    :type IS_SPARSE: bool
    :param IS_SPLIT_KV: boolean flag indicating if the KV range is split
    :type IS_SPLIT_KV: bool
    :param HAS_CU_SEQLENS_Q: boolean flag indicating if cu_seqlens_q is provided
    :type HAS_CU_SEQLENS_Q: bool
    :param HAS_CU_SEQLENS_K: boolean flag indicating if cu_seqlens_k is provided
    :type HAS_CU_SEQLENS_K: bool
    :param HAS_SEQUSED_Q: boolean flag indicating if seqused_q is provided
    :type HAS_SEQUSED_Q: bool
    :param HAS_SEQUSED_K: boolean flag indicating if seqused_k is provided
    :type HAS_SEQUSED_K: bool
    """

    cu_seqlens_q: gl.tensor | gl.constexpr
    cu_seqlens_k: gl.tensor | gl.constexpr
    seqused_q: gl.tensor | gl.constexpr
    seqused_k: gl.tensor | gl.constexpr
    window_sizes: gl.tensor | gl.constexpr
    stride_wh: gl.tensor
    QHEAD_PER_KVHEAD: gl.constexpr
    softmax_scale: gl.tensor
    softmax_scale_log2: gl.tensor
    softmax_threshold: gl.tensor
    value_scale: gl.tensor
    seqlen_q: gl.tensor
    seqlen_k: gl.tensor
    head_dim: gl.tensor
    num_heads: gl.tensor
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
    softmax_threshold_layout: gl.constexpr
    PACK_GQA: gl.constexpr
    QHEAD_PER_KVHEAD_PACKGQA: gl.constexpr
    NUM_SPLITS: gl.constexpr
    Q_STAGES: gl.constexpr
    TILE_M: gl.constexpr
    TILE_N: gl.constexpr
    TILE_K: gl.constexpr
    EVEN_M: gl.constexpr
    EVEN_N: gl.constexpr
    IS_CAUSAL: gl.constexpr
    IS_LOCAL: gl.constexpr
    IS_SPARSE: gl.constexpr
    IS_SPLIT_KV: gl.constexpr
    HAS_CU_SEQLENS_Q: gl.constexpr
    HAS_CU_SEQLENS_K: gl.constexpr
    HAS_SEQUSED_Q: gl.constexpr
    HAS_SEQUSED_K: gl.constexpr

    @staticmethod
    @gluon.jit
    def create(
        softmax_scale: gl.tensor = 0.0,
        softmax_threshold: gl.tensor = 0.0,
        query_scale: gl.tensor = None,
        key_scale: gl.tensor = None,
        value_scale: gl.tensor = None,
        window_sizes: gl.tensor = None,
        stride_wh: gl.tensor = 0,
        head_dim: gl.tensor = 0,
        num_heads: gl.tensor = 0,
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
        QHEAD_PER_KVHEAD: gl.constexpr = 1,
        PACK_GQA: gl.constexpr = False,
        QHEAD_PER_KVHEAD_PACKGQA: gl.constexpr = 1,
        NUM_SPLITS: gl.constexpr = 1,
        Q_STAGES: gl.constexpr = 1,
        TILE_M: gl.constexpr = 64,
        TILE_N: gl.constexpr = 64,
        TILE_K: gl.constexpr = 64,
        EVEN_M: gl.constexpr = False,
        EVEN_N: gl.constexpr = False,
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
        Build the attention forward configuration for the launch.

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
        :param window_sizes: local window sizes for each key head
        :type window_sizes: tensor
        :param stride_wh: stride between adjacent window records
        :type stride_wh: tensor
        :param head_dim: attention head dimension
        :type head_dim: tensor
        :param num_heads: logical heads per batch after GQA packing
        :type num_heads: tensor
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
        :param QHEAD_PER_KVHEAD: number of query heads sharing one key head
        :type QHEAD_PER_KVHEAD: int
        :param PACK_GQA: boolean flag indicating if packed GQA is enabled
        :type PACK_GQA: bool
        :param QHEAD_PER_KVHEAD_PACKGQA: packed query heads per key head
        :type QHEAD_PER_KVHEAD_PACKGQA: int
        :param NUM_SPLITS: number of KV splits
        :type NUM_SPLITS: int
        :param Q_STAGES: number of independent query subtiles sharing one key traversal
        :type Q_STAGES: int
        :param TILE_M: total query rows per work item across all Q stages
        :type TILE_M: int
        :param TILE_N: tile size along the N dimension
        :type TILE_N: int
        :param TILE_K: tile size along the K dimension
        :type TILE_K: int
        :param EVEN_M: whether query length masking can be omitted
        :type EVEN_M: bool
        :param EVEN_N: whether key length masking can be omitted
        :type EVEN_N: bool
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

        :return: attention forward configuration for the launch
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
        softmax_threshold_layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])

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
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            window_sizes,
            gl.to_tensor(stride_wh),
            QHEAD_PER_KVHEAD,
            gl.to_tensor(softmax_scale),
            gl.to_tensor(softmax_scale_log2),
            gl.to_tensor(softmax_threshold),
            gl.to_tensor(v_scale),
            gl.to_tensor(seqlen_q),
            gl.to_tensor(seqlen_k),
            gl.to_tensor(head_dim),
            gl.to_tensor(num_heads),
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
            softmax_threshold_layout,
            PACK_GQA,
            QHEAD_PER_KVHEAD_PACKGQA,
            NUM_SPLITS,
            Q_STAGES,
            TILE_M,
            TILE_N,
            TILE_K,
            EVEN_M,
            EVEN_N,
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
    def get_work(self, program_ids: gl.tuple = None, IS_LPT: gl.constexpr = False) -> AttnFwdWork:
        """
        Decode the forward tile and resolve its sequence and window metadata.

        :param program_ids: physical (x, y, z) coordinates, defaulting to the current program IDs
        :type program_ids: tuple
        :param IS_LPT: reverse M blocks within head groups
        :type IS_LPT: bool

        :return: forward work item for this batch, head and query block
        """
        grid_idx = AttnFwdGridIndex.create(
            num_heads=self.num_heads,
            program_ids=program_ids,
            NUM_SPLITS=self.NUM_SPLITS,
            QHEAD_PER_KVHEAD=self.QHEAD_PER_KVHEAD,
            PACK_GQA=self.PACK_GQA,
            IS_SPLIT_KV=self.IS_SPLIT_KV,
            IS_LPT=IS_LPT,
        )

        window_size_sink, window_size_left, window_size_right, window_size_near = (
            grid_idx.load_window_sizes(self.window_sizes, self.stride_wh, self.IS_LOCAL)
        )
        (
            offset_q,
            offset_k,
            padded_offset_q,
            padded_offset_k,
            actual_seqlen_q,
            actual_seqlen_k,
        ) = get_seqlen_info_qk(
            batch_idx=grid_idx.batch_idx,
            seqlen_q_static=self.seqlen_q,
            seqlen_k_static=self.seqlen_k,
            cu_seqlens_q=self.cu_seqlens_q,
            cu_seqlens_k=self.cu_seqlens_k,
            seqused_q=self.seqused_q,
            seqused_k=self.seqused_k,
            TILE_M=self.TILE_M,
            TILE_N=self.TILE_N,
            HAS_CU_SEQLENS_Q=self.HAS_CU_SEQLENS_Q,
            HAS_CU_SEQLENS_K=self.HAS_CU_SEQLENS_K,
            HAS_SEQUSED_Q=self.HAS_SEQUSED_Q,
            HAS_SEQUSED_K=self.HAS_SEQUSED_K,
        )
        return AttnFwdWork(
            grid_idx.batch_idx,
            grid_idx.head_idx,
            grid_idx.head_kv_idx,
            grid_idx.split_idx,
            grid_idx.m_block,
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
        )

    @gluon.jit
    def get_q_block(self, work: AttnFwdWork, Q_STAGE: gl.constexpr = 0) -> gl.tensor:
        """
        Get the query block index for a stage within the current work item.

        :param work: current forward work item
        :type work: AttnFwdWork
        :param Q_STAGE: query stage within the work item
        :type Q_STAGE: int

        :return: query block index in units of TILE_M // Q_STAGES rows
        """
        return work.m_block * self.Q_STAGES + Q_STAGE

    @gluon.jit
    def is_m_empty(self, work: AttnFwdWork) -> gl.tensor:
        """
        Check whether the current query-block lies entirely outside the sequence.

        :param work: current forward work item
        :type work: AttnFwdWork

        :return: boolean tensor indicating whether there are no valid rows in the M tile
        """
        if self.HAS_CU_SEQLENS_Q or self.HAS_SEQUSED_Q:
            return (
                work.m_block * self.TILE_M >= work.actual_seqlen_q * self.QHEAD_PER_KVHEAD_PACKGQA
            )
        return gl.to_tensor(False)

    @gluon.jit
    def make_offs(self, SIZE: gl.constexpr, layout: gl.constexpr):
        """
        Build offsets for the current warp-specialized partition.

        :param SIZE: number of consecutive indices starting at zero
        :type SIZE: int
        :param layout: preferred one-dimensional layout for the requested axis
        :type layout: layout

        :return: offsets in the requested layout, or a blocked layout if the warp counts differ
        """
        num_warps: gl.constexpr = gl.num_warps()
        linear_layout: gl.constexpr = gl.to_linear_layout(layout, [SIZE])
        layout_warps: gl.constexpr = 1 << len(linear_layout.warp_bases)
        if num_warps == layout_warps:
            return gl.arange(0, SIZE, layout)
        else:
            return gl.arange(0, SIZE, gl.BlockedLayout([1], [32], [num_warps], [0]))

    @gluon.jit
    def copy_q_row_m_offs(self):
        """
        Build query-row offsets using the row slice of the Q copy layout.

        :return: tile-relative M indices in [0, TILE_M // Q_STAGES)
        """
        return self.make_offs(self.TILE_M // self.Q_STAGES, self.copy_q_row_layout)

    @gluon.jit
    def copy_q_col_m_offs(self):
        """
        Build query-row offsets using the column slice of the Q copy layout.

        :return: tile-relative M indices in [0, TILE_M // Q_STAGES)
        """
        return self.make_offs(self.TILE_M // self.Q_STAGES, self.copy_q_col_layout)

    @gluon.jit
    def copy_q_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the Q copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_q_row_layout)

    @gluon.jit
    def copy_q_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the Q copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_q_col_layout)

    @gluon.jit
    def copy_k_row_n_offs(self):
        """
        Build key-row offsets using the row slice of the K copy layout.

        :return: tile-relative N indices in [0, TILE_N)
        """
        return self.make_offs(self.TILE_N, self.copy_k_row_layout)

    @gluon.jit
    def copy_k_col_n_offs(self):
        """
        Build key-row offsets using the column slice of the K copy layout.

        :return: tile-relative N indices in [0, TILE_N)
        """
        return self.make_offs(self.TILE_N, self.copy_k_col_layout)

    @gluon.jit
    def copy_k_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the K copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_k_row_layout)

    @gluon.jit
    def copy_k_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the K copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_k_col_layout)

    @gluon.jit
    def copy_v_row_n_offs(self):
        """
        Build key-row offsets using the row slice of the V copy layout.

        :return: tile-relative N indices in [0, TILE_N)
        """
        return self.make_offs(self.TILE_N, self.copy_v_row_layout)

    @gluon.jit
    def copy_v_col_n_offs(self):
        """
        Build key-row offsets using the column slice of the V copy layout.

        :return: tile-relative N indices in [0, TILE_N)
        """
        return self.make_offs(self.TILE_N, self.copy_v_col_layout)

    @gluon.jit
    def copy_v_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the V copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_v_row_layout)

    @gluon.jit
    def copy_v_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the V copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_v_col_layout)

    @gluon.jit
    def copy_o_row_m_offs(self):
        """
        Build query-row offsets using the row slice of the O copy layout.

        :return: tile-relative M indices in [0, TILE_M // Q_STAGES)
        """
        return self.make_offs(self.TILE_M // self.Q_STAGES, self.copy_o_row_layout)

    @gluon.jit
    def copy_o_col_m_offs(self):
        """
        Build query-row offsets using the column slice of the O copy layout.

        :return: tile-relative M indices in [0, TILE_M // Q_STAGES)
        """
        return self.make_offs(self.TILE_M // self.Q_STAGES, self.copy_o_col_layout)

    @gluon.jit
    def copy_o_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the O copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_o_row_layout)

    @gluon.jit
    def copy_o_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the O copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_o_col_layout)

    @gluon.jit
    def mma_s_row_m_offs(self):
        """
        Build query-row offsets using the row slice of the S MMA layout.

        :return: tile-relative M indices in [0, TILE_M // Q_STAGES)
        """
        return self.make_offs(self.TILE_M // self.Q_STAGES, self.mma_s_row_layout)

    @gluon.jit
    def mma_s_col_m_offs(self):
        """
        Build query-row offsets using the column slice of the S MMA layout.

        :return: tile-relative M indices in [0, TILE_M // Q_STAGES)
        """
        return self.make_offs(self.TILE_M // self.Q_STAGES, self.mma_s_col_layout)

    @gluon.jit
    def mma_s_row_n_offs(self):
        """
        Build key-row offsets using the row slice of the S MMA layout.

        :return: tile-relative N indices in [0, TILE_N)
        """
        return self.make_offs(self.TILE_N, self.mma_s_row_layout)

    @gluon.jit
    def mma_s_col_n_offs(self):
        """
        Build key-row offsets using the column slice of the S MMA layout.

        :return: tile-relative N indices in [0, TILE_N)
        """
        return self.make_offs(self.TILE_N, self.mma_s_col_layout)

    @gluon.jit
    def mma_o_row_m_offs(self):
        """
        Build query-row offsets using the row slice of the O MMA layout.

        :return: tile-relative M indices in [0, TILE_M // Q_STAGES)
        """
        return self.make_offs(self.TILE_M // self.Q_STAGES, self.mma_o_row_layout)

    @gluon.jit
    def mma_o_col_m_offs(self):
        """
        Build query-row offsets using the column slice of the O MMA layout.

        :return: tile-relative M indices in [0, TILE_M // Q_STAGES)
        """
        return self.make_offs(self.TILE_M // self.Q_STAGES, self.mma_o_col_layout)

    @gluon.jit
    def mma_o_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the O MMA layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.mma_o_row_layout)

    @gluon.jit
    def mma_o_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the O MMA layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.mma_o_col_layout)


@gluon.aggregate
class AttnBwdWork:
    """
    Bind a backward grid tile to the sequence lengths, offsets and windows for its key head.

    :param batch_idx: batch index of the current sequence pair
    :type batch_idx: tensor
    :param head_idx: query head index before mapping to a shared key head
    :type head_idx: tensor
    :param head_kv_idx: key head index used for K, V and local window metadata
    :type head_kv_idx: tensor
    :param split_idx: QO split index, or zero for an unsplit traversal
    :type split_idx: tensor
    :param n_block: key tile index in units of TILE_N rows across all K stages
    :type n_block: tensor
    :param actual_seqlen_q: valid query token count before any GQA packing
    :type actual_seqlen_q: tensor
    :param actual_seqlen_k: valid key token count for this sequence
    :type actual_seqlen_k: tensor
    :param offset_q: first query row in flattened, unpadded storage
    :type offset_q: tensor
    :param offset_k: first key row in flattened, unpadded storage
    :type offset_k: tensor
    :param padded_offset_q: aligned query row in padded varlen storage, zero for fixed lengths
    :type padded_offset_q: tensor
    :param padded_offset_k: aligned key row in padded varlen storage, zero for fixed lengths
    :type padded_offset_k: tensor
    :param window_size_sink: number of prefix keys in the sink
    :type window_size_sink: tensor
    :param window_size_left: width of the distant local band in tokens
    :type window_size_left: tensor
    :param window_size_right: gap in tokens between the near and distant bands
    :type window_size_right: tensor
    :param window_size_near: width of the near-diagonal band in tokens
    :type window_size_near: tensor
    """

    batch_idx: gl.tensor
    head_idx: gl.tensor
    head_kv_idx: gl.tensor
    split_idx: gl.tensor
    n_block: gl.tensor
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


@gluon.aggregate
class AttnBwdConfig:
    """
    Share launch parameters and register layouts across backward work items.

    :param cu_seqlens_q: optional pointer to cumulative query sequence lengths
    :type cu_seqlens_q: tensor or None
    :param cu_seqlens_k: optional pointer to cumulative key sequence lengths
    :type cu_seqlens_k: tensor or None
    :param seqused_q: optional pointer to actual query sequence lengths
    :type seqused_q: tensor or None
    :param seqused_k: optional pointer to actual key sequence lengths
    :type seqused_k: tensor or None
    :param window_sizes: optional pointer to local window sizes for each key head
    :type window_sizes: tensor or None
    :param stride_wh: stride between adjacent key head window records in elements
    :type stride_wh: tensor
    :param softmax_scale: scale applied to attention scores
    :type softmax_scale: tensor
    :param softmax_scale_log2: softmax score scale multiplied by log2(e)
    :type softmax_scale_log2: tensor
    :param softmax_threshold: dimensionless multiple of uniform attention
    :type softmax_threshold: tensor
    :param query_scale: loaded Q dequantization scale, or one for unquantized inputs
    :type query_scale: tensor
    :param key_scale: loaded K dequantization scale, or one for unquantized inputs
    :type key_scale: tensor
    :param value_scale: loaded V dequantization scale, or one for unquantized inputs
    :type value_scale: tensor
    :param seqlen_q: fixed query length or maximum query length for varlen batches
    :type seqlen_q: tensor
    :param seqlen_k: fixed key length or maximum key length for varlen batches
    :type seqlen_k: tensor
    :param head_dim: attention head dimension
    :type head_dim: tensor
    :param num_heads: query heads per batch
    :type num_heads: tensor
    :param copy_q_layout: Q copy layout, or None if unused
    :type copy_q_layout: layout or None
    :param copy_k_layout: K copy layout, or None if unused
    :type copy_k_layout: layout or None
    :param copy_v_layout: V copy layout, or None if unused
    :type copy_v_layout: layout or None
    :param copy_do_layout: dO copy layout, or None if unused
    :type copy_do_layout: layout or None
    :param copy_dk_layout: dK copy layout, or None if unused
    :type copy_dk_layout: layout or None
    :param copy_dv_layout: dV copy layout, or None if unused
    :type copy_dv_layout: layout or None
    :param copy_q_row_layout: row slice of the Q copy layout, or None if unused
    :type copy_q_row_layout: layout or None
    :param copy_q_col_layout: column slice of the Q copy layout, or None if unused
    :type copy_q_col_layout: layout or None
    :param copy_k_row_layout: row slice of the K copy layout, or None if unused
    :type copy_k_row_layout: layout or None
    :param copy_k_col_layout: column slice of the K copy layout, or None if unused
    :type copy_k_col_layout: layout or None
    :param copy_v_row_layout: row slice of the V copy layout, or None if unused
    :type copy_v_row_layout: layout or None
    :param copy_v_col_layout: column slice of the V copy layout, or None if unused
    :type copy_v_col_layout: layout or None
    :param copy_do_row_layout: row slice of the dO copy layout, or None if unused
    :type copy_do_row_layout: layout or None
    :param copy_do_col_layout: column slice of the dO copy layout, or None if unused
    :type copy_do_col_layout: layout or None
    :param copy_dk_row_layout: row slice of the dK copy layout, or None if unused
    :type copy_dk_row_layout: layout or None
    :param copy_dk_col_layout: column slice of the dK copy layout, or None if unused
    :type copy_dk_col_layout: layout or None
    :param copy_dv_row_layout: row slice of the dV copy layout, or None if unused
    :type copy_dv_row_layout: layout or None
    :param copy_dv_col_layout: column slice of the dV copy layout, or None if unused
    :type copy_dv_col_layout: layout or None
    :param mma_s_layout: S MMA layout, or None if unused
    :type mma_s_layout: layout or None
    :param mma_dp_layout: dP MMA layout, or None if unused
    :type mma_dp_layout: layout or None
    :param mma_dq_layout: dQ MMA layout, or None if unused
    :type mma_dq_layout: layout or None
    :param mma_dk_layout: dK MMA layout, or None if unused
    :type mma_dk_layout: layout or None
    :param mma_dv_layout: dV MMA layout, or None if unused
    :type mma_dv_layout: layout or None
    :param mma_s_row_layout: row slice of the S MMA layout, or None if unused
    :type mma_s_row_layout: layout or None
    :param mma_s_col_layout: column slice of the S MMA layout, or None if unused
    :type mma_s_col_layout: layout or None
    :param mma_dp_row_layout: row slice of the dP MMA layout, or None if unused
    :type mma_dp_row_layout: layout or None
    :param mma_dp_col_layout: column slice of the dP MMA layout, or None if unused
    :type mma_dp_col_layout: layout or None
    :param mma_dq_row_layout: row slice of the dQ MMA layout, or None if unused
    :type mma_dq_row_layout: layout or None
    :param mma_dq_col_layout: column slice of the dQ MMA layout, or None if unused
    :type mma_dq_col_layout: layout or None
    :param mma_dk_row_layout: row slice of the dK MMA layout, or None if unused
    :type mma_dk_row_layout: layout or None
    :param mma_dk_col_layout: column slice of the dK MMA layout, or None if unused
    :type mma_dk_col_layout: layout or None
    :param mma_dv_row_layout: row slice of the dV MMA layout, or None if unused
    :type mma_dv_row_layout: layout or None
    :param mma_dv_col_layout: column slice of the dV MMA layout, or None if unused
    :type mma_dv_col_layout: layout or None
    :param softmax_threshold_layout: 1D layout for per-query sparse thresholds
    :type softmax_threshold_layout: layout
    :param QHEAD_PER_KVHEAD: ratio of query heads to key heads
    :type QHEAD_PER_KVHEAD: int
    :param NUM_SPLITS: number of QO splits
    :type NUM_SPLITS: int
    :param K_STAGES: number of independent key subtiles sharing one query traversal
    :type K_STAGES: int
    :param TILE_M: tile size along the M dimension
    :type TILE_M: int
    :param TILE_N: total key rows per work item across all K stages
    :type TILE_N: int
    :param TILE_K: tile width along the head dimension
    :type TILE_K: int
    :param EVEN_M: whether query length masking can be omitted
    :type EVEN_M: bool
    :param EVEN_N: whether key length masking can be omitted
    :type EVEN_N: bool
    :param IS_CAUSAL: boolean flag indicating if the attention is causal
    :type IS_CAUSAL: bool
    :param IS_LOCAL: boolean flag indicating if local attention is enabled
    :type IS_LOCAL: bool
    :param IS_SPARSE: boolean flag indicating if sparse attention is enabled
    :type IS_SPARSE: bool
    :param IS_SPLIT_QO: boolean flag indicating if the QO range is split
    :type IS_SPLIT_QO: bool
    :param HAS_CU_SEQLENS_Q: boolean flag indicating if cu_seqlens_q is provided
    :type HAS_CU_SEQLENS_Q: bool
    :param HAS_CU_SEQLENS_K: boolean flag indicating if cu_seqlens_k is provided
    :type HAS_CU_SEQLENS_K: bool
    :param HAS_SEQUSED_Q: boolean flag indicating if seqused_q is provided
    :type HAS_SEQUSED_Q: bool
    :param HAS_SEQUSED_K: boolean flag indicating if seqused_k is provided
    :type HAS_SEQUSED_K: bool
    """

    cu_seqlens_q: gl.tensor | gl.constexpr
    cu_seqlens_k: gl.tensor | gl.constexpr
    seqused_q: gl.tensor | gl.constexpr
    seqused_k: gl.tensor | gl.constexpr
    window_sizes: gl.tensor | gl.constexpr
    stride_wh: gl.tensor
    softmax_scale: gl.tensor
    softmax_scale_log2: gl.tensor
    softmax_threshold: gl.tensor
    query_scale: gl.tensor
    key_scale: gl.tensor
    value_scale: gl.tensor
    seqlen_q: gl.tensor
    seqlen_k: gl.tensor
    head_dim: gl.tensor
    num_heads: gl.tensor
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
    softmax_threshold_layout: gl.constexpr
    QHEAD_PER_KVHEAD: gl.constexpr
    NUM_SPLITS: gl.constexpr
    K_STAGES: gl.constexpr
    TILE_M: gl.constexpr
    TILE_N: gl.constexpr
    TILE_K: gl.constexpr
    EVEN_M: gl.constexpr
    EVEN_N: gl.constexpr
    IS_CAUSAL: gl.constexpr
    IS_LOCAL: gl.constexpr
    IS_SPARSE: gl.constexpr
    IS_SPLIT_QO: gl.constexpr
    HAS_CU_SEQLENS_Q: gl.constexpr
    HAS_CU_SEQLENS_K: gl.constexpr
    HAS_SEQUSED_Q: gl.constexpr
    HAS_SEQUSED_K: gl.constexpr

    @staticmethod
    @gluon.jit
    def create(
        softmax_scale: gl.tensor = 0.0,
        softmax_threshold: gl.tensor = 0.0,
        query_scale: gl.tensor = None,
        key_scale: gl.tensor = None,
        value_scale: gl.tensor = None,
        window_sizes: gl.tensor = None,
        stride_wh: gl.tensor = 0,
        head_dim: gl.tensor = 0,
        num_heads: gl.tensor = 0,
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
        K_STAGES: gl.constexpr = 1,
        TILE_M: gl.constexpr = 64,
        TILE_N: gl.constexpr = 64,
        TILE_K: gl.constexpr = 64,
        EVEN_M: gl.constexpr = False,
        EVEN_N: gl.constexpr = False,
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
        Build the attention backward configuration shared across work items.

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
        :param window_sizes: local window sizes for each key head
        :type window_sizes: tensor
        :param stride_wh: stride between adjacent window records
        :type stride_wh: tensor
        :param head_dim: attention head dimension
        :type head_dim: tensor
        :param num_heads: query heads per batch
        :type num_heads: tensor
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
        :param QHEAD_PER_KVHEAD: ratio of query heads to key heads
        :type QHEAD_PER_KVHEAD: int
        :param NUM_SPLITS: number of QO splits
        :type NUM_SPLITS: int
        :param K_STAGES: number of independent key subtiles sharing one query traversal
        :type K_STAGES: int
        :param TILE_M: tile size along the M dimension
        :type TILE_M: int
        :param TILE_N: total key rows per work item across all K stages
        :type TILE_N: int
        :param TILE_K: tile size along the K dimension
        :type TILE_K: int
        :param EVEN_M: whether query length masking can be omitted
        :type EVEN_M: bool
        :param EVEN_N: whether key length masking can be omitted
        :type EVEN_N: bool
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

        :return: attention backward configuration for the launch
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
        softmax_threshold_layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])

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
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            window_sizes,
            gl.to_tensor(stride_wh),
            gl.to_tensor(softmax_scale),
            gl.to_tensor(softmax_scale_log2),
            gl.to_tensor(softmax_threshold),
            gl.to_tensor(q_scale),
            gl.to_tensor(k_scale),
            gl.to_tensor(v_scale),
            gl.to_tensor(seqlen_q),
            gl.to_tensor(seqlen_k),
            gl.to_tensor(head_dim),
            gl.to_tensor(num_heads),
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
            softmax_threshold_layout,
            QHEAD_PER_KVHEAD,
            NUM_SPLITS,
            K_STAGES,
            TILE_M,
            TILE_N,
            TILE_K,
            EVEN_M,
            EVEN_N,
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
    def get_work(self, program_ids: gl.tuple = None, IS_LPT: gl.constexpr = False) -> AttnBwdWork:
        """
        Decode the backward tile and resolve its sequence and window metadata.

        :param program_ids: physical (x, y, z) coordinates, defaulting to the current program IDs
        :type program_ids: tuple
        :param IS_LPT: traverse N blocks within head groups
        :type IS_LPT: bool

        :return: backward work item for this batch, head and key block
        """
        grid_idx = AttnBwdGridIndex.create(
            num_heads=self.num_heads,
            program_ids=program_ids,
            NUM_SPLITS=self.NUM_SPLITS,
            QHEAD_PER_KVHEAD=self.QHEAD_PER_KVHEAD,
            IS_SPLIT_QO=self.IS_SPLIT_QO,
            IS_LPT=IS_LPT,
        )

        window_size_sink, window_size_left, window_size_right, window_size_near = (
            grid_idx.load_window_sizes(self.window_sizes, self.stride_wh, self.IS_LOCAL)
        )
        (
            offset_q,
            offset_k,
            padded_offset_q,
            padded_offset_k,
            actual_seqlen_q,
            actual_seqlen_k,
        ) = get_seqlen_info_qk(
            batch_idx=grid_idx.batch_idx,
            seqlen_q_static=self.seqlen_q,
            seqlen_k_static=self.seqlen_k,
            cu_seqlens_q=self.cu_seqlens_q,
            cu_seqlens_k=self.cu_seqlens_k,
            seqused_q=self.seqused_q,
            seqused_k=self.seqused_k,
            TILE_M=self.TILE_M,
            TILE_N=self.TILE_N,
            HAS_CU_SEQLENS_Q=self.HAS_CU_SEQLENS_Q,
            HAS_CU_SEQLENS_K=self.HAS_CU_SEQLENS_K,
            HAS_SEQUSED_Q=self.HAS_SEQUSED_Q,
            HAS_SEQUSED_K=self.HAS_SEQUSED_K,
        )
        return AttnBwdWork(
            grid_idx.batch_idx,
            grid_idx.head_idx,
            grid_idx.head_kv_idx,
            grid_idx.split_idx,
            grid_idx.n_block,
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
        )

    @gluon.jit
    def get_k_block(self, work: AttnBwdWork, K_STAGE: gl.constexpr = 0) -> gl.tensor:
        """
        Get the logical key subtile index for the current work item.

        The tensor layout distributes a subtile across cooperating CTAs.
        Neither the CTA rank nor the Q/dO buffer slot changes this index.

        :param work: current backward work item
        :type work: AttnBwdWork
        :param K_STAGE: index of the key subtile within the work item
        :type K_STAGE: int

        :return: key block index in units of TILE_N // K_STAGES rows
        """
        return work.n_block * self.K_STAGES + K_STAGE

    @gluon.jit
    def is_n_empty(self, work: AttnBwdWork) -> gl.tensor:
        """
        Check whether the current key-block lies entirely outside the sequence.

        :param work: current backward work item
        :type work: AttnBwdWork

        :return: boolean tensor indicating whether there are no valid rows in the N tile
        """
        if self.HAS_CU_SEQLENS_K or self.HAS_SEQUSED_K:
            return work.n_block * self.TILE_N >= work.actual_seqlen_k
        return gl.to_tensor(False)

    @gluon.jit
    def make_offs(self, SIZE: gl.constexpr, layout: gl.constexpr):
        """
        Build offsets for the current warp-specialized partition.

        :param SIZE: number of consecutive indices starting at zero
        :type SIZE: int
        :param layout: preferred one-dimensional layout for the requested axis
        :type layout: layout

        :return: offsets in the requested layout, or a blocked layout if the warp counts differ
        """
        num_warps: gl.constexpr = gl.num_warps()
        linear_layout: gl.constexpr = gl.to_linear_layout(layout, [SIZE])
        layout_warps: gl.constexpr = 1 << len(linear_layout.warp_bases)
        if num_warps == layout_warps:
            return gl.arange(0, SIZE, layout)
        else:
            return gl.arange(0, SIZE, gl.BlockedLayout([1], [32], [num_warps], [0]))

    @gluon.jit
    def copy_q_row_m_offs(self):
        """
        Build query-row offsets using the row slice of the Q copy layout.

        :return: tile-relative M indices in [0, TILE_M)
        """
        return self.make_offs(self.TILE_M, self.copy_q_row_layout)

    @gluon.jit
    def copy_q_col_m_offs(self):
        """
        Build query-row offsets using the column slice of the Q copy layout.

        :return: tile-relative M indices in [0, TILE_M)
        """
        return self.make_offs(self.TILE_M, self.copy_q_col_layout)

    @gluon.jit
    def copy_q_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the Q copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_q_row_layout)

    @gluon.jit
    def copy_q_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the Q copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_q_col_layout)

    @gluon.jit
    def copy_k_row_n_offs(self):
        """
        Build key-row offsets using the row slice of the K copy layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.copy_k_row_layout)

    @gluon.jit
    def copy_k_col_n_offs(self):
        """
        Build key-row offsets using the column slice of the K copy layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.copy_k_col_layout)

    @gluon.jit
    def copy_k_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the K copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_k_row_layout)

    @gluon.jit
    def copy_k_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the K copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_k_col_layout)

    @gluon.jit
    def copy_v_row_n_offs(self):
        """
        Build key-row offsets using the row slice of the V copy layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.copy_v_row_layout)

    @gluon.jit
    def copy_v_col_n_offs(self):
        """
        Build key-row offsets using the column slice of the V copy layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.copy_v_col_layout)

    @gluon.jit
    def copy_v_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the V copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_v_row_layout)

    @gluon.jit
    def copy_v_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the V copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_v_col_layout)

    @gluon.jit
    def copy_do_row_m_offs(self):
        """
        Build query-row offsets using the row slice of the dO copy layout.

        :return: tile-relative M indices in [0, TILE_M)
        """
        return self.make_offs(self.TILE_M, self.copy_do_row_layout)

    @gluon.jit
    def copy_do_col_m_offs(self):
        """
        Build query-row offsets using the column slice of the dO copy layout.

        :return: tile-relative M indices in [0, TILE_M)
        """
        return self.make_offs(self.TILE_M, self.copy_do_col_layout)

    @gluon.jit
    def copy_do_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the dO copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_do_row_layout)

    @gluon.jit
    def copy_do_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the dO copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_do_col_layout)

    @gluon.jit
    def copy_dk_row_n_offs(self):
        """
        Build key-row offsets using the row slice of the dK copy layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.copy_dk_row_layout)

    @gluon.jit
    def copy_dk_col_n_offs(self):
        """
        Build key-row offsets using the column slice of the dK copy layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.copy_dk_col_layout)

    @gluon.jit
    def copy_dk_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the dK copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_dk_row_layout)

    @gluon.jit
    def copy_dk_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the dK copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_dk_col_layout)

    @gluon.jit
    def copy_dv_row_n_offs(self):
        """
        Build key-row offsets using the row slice of the dV copy layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.copy_dv_row_layout)

    @gluon.jit
    def copy_dv_col_n_offs(self):
        """
        Build key-row offsets using the column slice of the dV copy layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.copy_dv_col_layout)

    @gluon.jit
    def copy_dv_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the dV copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_dv_row_layout)

    @gluon.jit
    def copy_dv_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the dV copy layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.copy_dv_col_layout)

    @gluon.jit
    def mma_s_row_m_offs(self):
        """
        Build query-row offsets using the row slice of the S MMA layout.

        :return: tile-relative M indices in [0, TILE_M)
        """
        return self.make_offs(self.TILE_M, self.mma_s_row_layout)

    @gluon.jit
    def mma_s_col_m_offs(self):
        """
        Build query-row offsets using the column slice of the S MMA layout.

        :return: tile-relative M indices in [0, TILE_M)
        """
        return self.make_offs(self.TILE_M, self.mma_s_col_layout)

    @gluon.jit
    def mma_s_row_n_offs(self):
        """
        Build key-row offsets using the row slice of the S MMA layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.mma_s_row_layout)

    @gluon.jit
    def mma_s_col_n_offs(self):
        """
        Build key-row offsets using the column slice of the S MMA layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.mma_s_col_layout)

    @gluon.jit
    def mma_dq_row_m_offs(self):
        """
        Build query-row offsets using the row slice of the dQ MMA layout.

        :return: tile-relative M indices in [0, TILE_M)
        """
        return self.make_offs(self.TILE_M, self.mma_dq_row_layout)

    @gluon.jit
    def mma_dq_col_m_offs(self):
        """
        Build query-row offsets using the column slice of the dQ MMA layout.

        :return: tile-relative M indices in [0, TILE_M)
        """
        return self.make_offs(self.TILE_M, self.mma_dq_col_layout)

    @gluon.jit
    def mma_dq_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the dQ MMA layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.mma_dq_row_layout)

    @gluon.jit
    def mma_dq_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the dQ MMA layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.mma_dq_col_layout)

    @gluon.jit
    def mma_dk_row_n_offs(self):
        """
        Build key-row offsets using the row slice of the dK MMA layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.mma_dk_row_layout)

    @gluon.jit
    def mma_dk_col_n_offs(self):
        """
        Build key-row offsets using the column slice of the dK MMA layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.mma_dk_col_layout)

    @gluon.jit
    def mma_dk_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the dK MMA layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.mma_dk_row_layout)

    @gluon.jit
    def mma_dk_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the dK MMA layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.mma_dk_col_layout)

    @gluon.jit
    def mma_dv_row_n_offs(self):
        """
        Build key-row offsets using the row slice of the dV MMA layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.mma_dv_row_layout)

    @gluon.jit
    def mma_dv_col_n_offs(self):
        """
        Build key-row offsets using the column slice of the dV MMA layout.

        :return: tile-relative N indices in [0, TILE_N // K_STAGES)
        """
        return self.make_offs(self.TILE_N // self.K_STAGES, self.mma_dv_col_layout)

    @gluon.jit
    def mma_dv_row_k_offs(self):
        """
        Build head-dimension offsets using the row slice of the dV MMA layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.mma_dv_row_layout)

    @gluon.jit
    def mma_dv_col_k_offs(self):
        """
        Build head-dimension offsets using the column slice of the dV MMA layout.

        :return: tile-relative K indices in [0, TILE_K)
        """
        return self.make_offs(self.TILE_K, self.mma_dv_col_layout)


@gluon.aggregate
class AttnFwdBlockScheduler:
    """
    Traverse key blocks in descending order and track visibility per Q stage.

    :param traversal: disjoint key block ranges assigned to this KV split
    :type traversal: AttnBlockRanges
    :param fully_visible: ranges that require no score mask, one set per Q stage
    :type fully_visible: tuple
    :param num_n_blocks: total key blocks in the diagonal, window and sink ranges
    :type num_n_blocks: tensor
    :param IS_LOCAL: whether traversal includes separate window and sink ranges
    :type IS_LOCAL: bool
    """

    traversal: AttnBlockRanges
    fully_visible: gl.tuple
    num_n_blocks: gl.tensor
    IS_LOCAL: gl.constexpr

    @staticmethod
    @gluon.jit
    def create(
        config: AttnFwdConfig,
        work: AttnFwdWork,
    ) -> "AttnFwdBlockScheduler":
        """
        Build the key traversal shared by all Q stages of the current query tile.

        Split-KV partitions the disjoint traversal ranges once per work item. Each Q stage
        has its own fully visible ranges for deciding whether to apply the mask.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param work: current forward work item
        :type work: AttnFwdWork

        :return: forward block scheduler with shared traversal and per-stage visibility
        """
        traversal, fully_visible = get_n_block_min_max(
            seqlen_q=work.actual_seqlen_q,
            seqlen_k=work.actual_seqlen_k,
            m_block=work.m_block,
            split_idx=work.split_idx,
            window_size_sink=work.window_size_sink,
            window_size_left=work.window_size_left,
            window_size_right=work.window_size_right,
            window_size_near=work.window_size_near,
            NUM_SPLITS=config.NUM_SPLITS,
            Q_STAGES=config.Q_STAGES,
            TILE_N=config.TILE_N,
            TILE_M=config.TILE_M,
            IS_CAUSAL=config.IS_CAUSAL,
            IS_LOCAL=config.IS_LOCAL,
            IS_SPLIT_KV=config.IS_SPLIT_KV,
            QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA,
        )
        num_n_blocks = traversal.diagonal.size() + traversal.window.size() + traversal.sink.size()
        return AttnFwdBlockScheduler(traversal, fully_visible, num_n_blocks, config.IS_LOCAL)

    @gluon.jit
    def is_n_empty(self) -> gl.tensor:
        """
        Check whether the current work item has no key blocks to process.

        :return: whether the key traversal is empty
        """
        return self.num_n_blocks == 0

    @gluon.jit
    def get_n_block(self, iter: gl.tensor) -> gl.tensor:
        """
        Map a pipeline iteration to a physical key block in descending order.

        Local attention visits the diagonal, window, and sink ranges in that order.

        :param iter: zero-based pipeline iteration within the current work item
        :type iter: tensor

        :return: physical key block index
        """
        n_block = self.traversal.diagonal.block_max - 1 - iter
        if self.IS_LOCAL:
            window_iter = iter - self.traversal.diagonal.size()
            sink_iter = window_iter - self.traversal.window.size()
            n_block = gl.where(
                window_iter >= 0, self.traversal.window.block_max - 1 - window_iter, n_block
            )
            n_block = gl.where(
                sink_iter >= 0, self.traversal.sink.block_max - 1 - sink_iter, n_block
            )
        return n_block


@gluon.aggregate
class AttnBwdBlockScheduler:
    """
    Traverse query blocks in ascending order and track visibility per K stage.

    :param traversal: disjoint query block ranges assigned to this QO split
    :type traversal: AttnBlockRanges
    :param fully_visible: ranges that require no score mask, one set per K stage
    :type fully_visible: tuple
    :param num_m_blocks: total query blocks in the diagonal, window and sink ranges
    :type num_m_blocks: tensor
    :param IS_LOCAL: whether traversal includes separate window and sink ranges
    :type IS_LOCAL: bool
    """

    traversal: AttnBlockRanges
    fully_visible: gl.tuple
    num_m_blocks: gl.tensor
    IS_LOCAL: gl.constexpr

    @staticmethod
    @gluon.jit
    def create(
        config: AttnBwdConfig,
        work: AttnBwdWork,
    ) -> "AttnBwdBlockScheduler":
        """
        Build the query traversal shared by all K stages of the current key tile.

        Split-QO partitions the disjoint traversal ranges once per work item. Each K stage
        has its own fully visible ranges for deciding whether to apply the mask.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork

        :return: backward block scheduler with shared traversal and per-stage visibility
        """
        traversal, fully_visible = get_m_block_min_max(
            seqlen_q=work.actual_seqlen_q,
            seqlen_k=work.actual_seqlen_k,
            n_block=work.n_block,
            split_idx=work.split_idx,
            window_size_sink=work.window_size_sink,
            window_size_left=work.window_size_left,
            window_size_right=work.window_size_right,
            window_size_near=work.window_size_near,
            NUM_SPLITS=config.NUM_SPLITS,
            K_STAGES=config.K_STAGES,
            TILE_N=config.TILE_N,
            TILE_M=config.TILE_M,
            IS_CAUSAL=config.IS_CAUSAL,
            IS_LOCAL=config.IS_LOCAL,
            IS_SPLIT_QO=config.IS_SPLIT_QO,
        )
        num_m_blocks = traversal.diagonal.size() + traversal.window.size() + traversal.sink.size()
        return AttnBwdBlockScheduler(traversal, fully_visible, num_m_blocks, config.IS_LOCAL)

    @gluon.jit
    def is_m_empty(self) -> gl.tensor:
        """
        Check whether the current work item has no query blocks to process.

        :return: whether the query traversal is empty
        """
        return self.num_m_blocks == 0

    @gluon.jit
    def get_m_block(self, iter: gl.tensor) -> gl.tensor:
        """
        Map a pipeline iteration to a physical query block in ascending order.

        Local attention visits the diagonal, window, and sink ranges in that order.

        :param iter: zero-based pipeline iteration within the current work item
        :type iter: tensor

        :return: physical query block index
        """
        m_block = self.traversal.diagonal.block_min + iter
        if self.IS_LOCAL:
            window_iter = iter - self.traversal.diagonal.size()
            sink_iter = window_iter - self.traversal.window.size()
            m_block = gl.where(
                window_iter >= 0, self.traversal.window.block_min + window_iter, m_block
            )
            m_block = gl.where(sink_iter >= 0, self.traversal.sink.block_min + sink_iter, m_block)
        return m_block


@gluon.aggregate
class AttnFwdPointerScheduler:
    """
    Resolve forward tile addresses from shared base pointers and element strides.

    :param q_ptr: base pointer to Q, or None when unused
    :type q_ptr: tensor or None
    :param k_ptr: base pointer to K, or None when unused
    :type k_ptr: tensor or None
    :param v_ptr: base pointer to V, or None when unused
    :type v_ptr: tensor or None
    :param out_ptr: base pointer to O or partial O, or None when unused
    :type out_ptr: tensor or None
    :param lse_ptr: base pointer to LSE or partial LSE, or None when unused
    :type lse_ptr: tensor or None
    :param stride_qb: Q batch stride in elements
    :type stride_qb: tensor
    :param stride_qh: Q head stride in elements
    :type stride_qh: tensor
    :param stride_qm: Q sequence stride in elements
    :type stride_qm: tensor
    :param stride_kb: K batch stride in elements
    :type stride_kb: tensor
    :param stride_kh: K head stride in elements
    :type stride_kh: tensor
    :param stride_kn: K sequence stride in elements
    :type stride_kn: tensor
    :param stride_vb: V batch stride in elements
    :type stride_vb: tensor
    :param stride_vh: V head stride in elements
    :type stride_vh: tensor
    :param stride_vn: V sequence stride in elements
    :type stride_vn: tensor
    :param stride_ob: O batch stride in elements
    :type stride_ob: tensor
    :param stride_oh: O head stride in elements
    :type stride_oh: tensor
    :param stride_om: O sequence stride in elements
    :type stride_om: tensor
    :param stride_os: O split stride in elements
    :type stride_os: tensor
    :param stride_lb: LSE batch stride in elements
    :type stride_lb: tensor
    :param stride_lh: LSE head stride in elements
    :type stride_lh: tensor
    :param stride_ls: LSE split stride in elements
    :type stride_ls: tensor
    """

    q_ptr: gl.tensor | gl.constexpr
    k_ptr: gl.tensor | gl.constexpr
    v_ptr: gl.tensor | gl.constexpr
    out_ptr: gl.tensor | gl.constexpr
    lse_ptr: gl.tensor | gl.constexpr
    stride_qb: gl.tensor
    stride_qh: gl.tensor
    stride_qm: gl.tensor
    stride_kb: gl.tensor
    stride_kh: gl.tensor
    stride_kn: gl.tensor
    stride_vb: gl.tensor
    stride_vh: gl.tensor
    stride_vn: gl.tensor
    stride_ob: gl.tensor
    stride_oh: gl.tensor
    stride_om: gl.tensor
    stride_os: gl.tensor
    stride_lb: gl.tensor
    stride_lh: gl.tensor
    stride_ls: gl.tensor

    @staticmethod
    @gluon.jit
    def create(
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
        Store raw forward pointers and strides independently of the current work item.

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

        :return: forward pointer scheduler shared across work items
        """
        return AttnFwdPointerScheduler(
            Q,
            K,
            V,
            Out,
            Lse,
            gl.to_tensor(stride_qb),
            gl.to_tensor(stride_qh),
            gl.to_tensor(stride_qm),
            gl.to_tensor(stride_kb),
            gl.to_tensor(stride_kh),
            gl.to_tensor(stride_kn),
            gl.to_tensor(stride_vb),
            gl.to_tensor(stride_vh),
            gl.to_tensor(stride_vn),
            gl.to_tensor(stride_ob),
            gl.to_tensor(stride_oh),
            gl.to_tensor(stride_om),
            gl.to_tensor(stride_os),
            gl.to_tensor(stride_lb),
            gl.to_tensor(stride_lh),
            gl.to_tensor(stride_ls),
        )

    @gluon.jit
    def make_q_ptrs(
        self,
        config: AttnFwdConfig,
        work: AttnFwdWork,
        SWAP_AB: gl.constexpr = False,
        Q_STAGE: gl.constexpr = 0,
    ) -> gl.tensor:
        """
        Construct Q pointers for the current M block.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param work: current forward work item
        :type work: AttnFwdWork
        :param SWAP_AB: whether the K dimension precedes the M dimension
        :type SWAP_AB: bool
        :param Q_STAGE: query stage within the work item
        :type Q_STAGE: int

        :return: Q pointers of shape [TILE_M // Q_STAGES, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_M // Q_STAGES]
        """
        q_base_ptr = offset_batch_Q(
            base_ptr=self.q_ptr + work.head_idx * self.stride_qh
            if not config.PACK_GQA
            else self.q_ptr,
            batch_idx=work.batch_idx,
            offset=work.offset_q,
            padded_offset=work.padded_offset_q,
            stride_batch=self.stride_qb,
            stride_seq=self.stride_qm,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
            USE_PADDED=False,
        )
        q_block = config.get_q_block(work, Q_STAGE)
        if config.PACK_GQA:
            return make_pack_gqa_ptrs(
                base_ptr=q_base_ptr,
                m_block=q_block,
                head_idx=work.head_idx,
                stride_head=self.stride_qh,
                stride_seq=self.stride_qm,
                offs_m=config.copy_q_row_m_offs(),
                offs_k=config.copy_q_col_k_offs(),
                TILE_K=config.TILE_K,
                QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA,
                SWAP_AB=SWAP_AB,
            )
        return make_ptrs(
            base_ptr=q_base_ptr,
            mn_block=q_block,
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
        work: AttnFwdWork,
        n_block: gl.tensor,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct K pointers for an N block.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param work: current forward work item
        :type work: AttnFwdWork
        :param n_block: block index along the N dimension
        :type n_block: tensor
        :param SWAP_AB: whether the K dimension precedes the N dimension
        :type SWAP_AB: bool

        :return: K pointers of shape [TILE_N, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_N]
        """
        k_base_ptr = offset_batch_K(
            base_ptr=self.k_ptr + work.head_kv_idx * self.stride_kh,
            batch_idx=work.batch_idx,
            offset=work.offset_k,
            padded_offset=work.padded_offset_k,
            stride_batch=self.stride_kb,
            stride_seq=self.stride_kn,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_K,
            USE_PADDED=False,
        )
        return make_ptrs(
            base_ptr=k_base_ptr,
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
        work: AttnFwdWork,
        n_block: gl.tensor,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct V pointers for an N block.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param work: current forward work item
        :type work: AttnFwdWork
        :param n_block: block index along the N dimension
        :type n_block: tensor
        :param SWAP_AB: whether the K dimension precedes the N dimension
        :type SWAP_AB: bool

        :return: V pointers of shape [TILE_N, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_N]
        """
        v_base_ptr = offset_batch_K(
            base_ptr=self.v_ptr + work.head_kv_idx * self.stride_vh,
            batch_idx=work.batch_idx,
            offset=work.offset_k,
            padded_offset=work.padded_offset_k,
            stride_batch=self.stride_vb,
            stride_seq=self.stride_vn,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_K,
            USE_PADDED=False,
        )
        return make_ptrs(
            base_ptr=v_base_ptr,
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
        work: AttnFwdWork,
        SWAP_AB: gl.constexpr = False,
        Q_STAGE: gl.constexpr = 0,
    ) -> gl.tensor:
        """
        Construct O pointers for the current M block.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param work: current forward work item
        :type work: AttnFwdWork
        :param SWAP_AB: whether the K dimension precedes the M dimension
        :type SWAP_AB: bool
        :param Q_STAGE: query stage within the work item
        :type Q_STAGE: int

        :return: O pointers of shape [TILE_M // Q_STAGES, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_M // Q_STAGES]
        """
        out_base_ptr = offset_batch_Q(
            base_ptr=(
                self.out_ptr + work.head_idx * self.stride_oh
                if not config.PACK_GQA
                else self.out_ptr
            ),
            batch_idx=work.batch_idx,
            offset=work.offset_q,
            padded_offset=work.padded_offset_q,
            stride_batch=self.stride_ob,
            stride_seq=self.stride_om,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
            USE_PADDED=False,
        )
        if config.IS_SPLIT_KV:
            out_base_ptr += work.split_idx * self.stride_os
        q_block = config.get_q_block(work, Q_STAGE)
        if config.PACK_GQA:
            return make_pack_gqa_ptrs(
                base_ptr=out_base_ptr,
                m_block=q_block,
                head_idx=work.head_idx,
                stride_head=self.stride_oh,
                stride_seq=self.stride_om,
                offs_m=config.copy_o_row_m_offs(),
                offs_k=config.copy_o_col_k_offs(),
                TILE_K=config.TILE_K,
                QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA,
                SWAP_AB=SWAP_AB,
            )
        return make_ptrs(
            base_ptr=out_base_ptr,
            mn_block=q_block,
            stride_seq=self.stride_om,
            offs_mn=config.copy_o_row_m_offs(),
            offs_k=config.copy_o_col_k_offs(),
            TILE_K=config.TILE_K,
            SWAP_AB=SWAP_AB,
        )

    @gluon.jit
    def make_lse_ptrs(
        self, config: AttnFwdConfig, work: AttnFwdWork, Q_STAGE: gl.constexpr = 0
    ) -> gl.tensor:
        """
        Construct LSE pointers for the current M block.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param work: current forward work item
        :type work: AttnFwdWork
        :param Q_STAGE: query stage within the work item
        :type Q_STAGE: int

        :return: LSE pointers of shape [TILE_M // Q_STAGES]
        """
        lse_base_ptr = offset_batch_Q(
            base_ptr=(
                self.lse_ptr + work.head_idx * self.stride_lh
                if not config.PACK_GQA
                else self.lse_ptr
            ),
            batch_idx=work.batch_idx,
            offset=work.offset_q,
            padded_offset=work.padded_offset_q,
            stride_batch=self.stride_lb,
            stride_seq=1,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
            USE_PADDED=False,
        )
        if config.IS_SPLIT_KV:
            lse_base_ptr += work.split_idx * self.stride_ls
        offs_m = config.mma_o_row_m_offs()
        q_block = config.get_q_block(work, Q_STAGE)
        if config.PACK_GQA:
            return make_pack_gqa_ptrs(
                base_ptr=lse_base_ptr,
                m_block=q_block,
                head_idx=work.head_idx,
                stride_head=self.stride_lh,
                stride_seq=1,
                offs_m=offs_m,
                offs_k=offs_m,
                TILE_K=1,
                QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA,
                SWAP_AB=False,
            )
        return make_ptrs(
            base_ptr=lse_base_ptr,
            mn_block=q_block,
            stride_seq=1,
            offs_mn=offs_m,
            offs_k=None,
            TILE_K=1,
            SWAP_AB=False,
        )

    @gluon.jit
    def make_q_predicate(
        self, config: AttnFwdConfig, work: AttnFwdWork, Q_STAGE: gl.constexpr = 0
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for copying Q.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param work: current forward work item
        :type work: AttnFwdWork
        :param Q_STAGE: query stage within the work item
        :type Q_STAGE: int

        :return: Q sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_M:
            return None
        else:
            return make_seqlen_predicate(
                mn_block=config.get_q_block(work, Q_STAGE),
                actual_seqlen=work.actual_seqlen_q,
                offs_mn=config.copy_q_row_m_offs()[:, None],
                TILE_MN=config.TILE_M // config.Q_STAGES,
                QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA if config.PACK_GQA else 1,
            )

    @gluon.jit
    def make_k_predicate(
        self,
        config: AttnFwdConfig,
        work: AttnFwdWork,
        n_block: gl.tensor,
        is_first: gl.tensor = None,
        mask: gl.tensor = None,
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for copying K.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param work: current forward work item
        :type work: AttnFwdWork
        :param n_block: current N block index
        :type n_block: tensor
        :param is_first: whether the loaded block is first in the traversal
        :type is_first: tensor or None
        :param mask: optional predicate enabling the entire copy
        :type mask: tensor or None

        :return: K sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_N:
            return mask
        else:
            return make_seqlen_predicate(
                mn_block=n_block,
                actual_seqlen=work.actual_seqlen_k,
                offs_mn=config.copy_k_row_n_offs()[:, None],
                TILE_MN=config.TILE_N,
                is_boundary=is_first,
                mask=mask,
            )

    @gluon.jit
    def make_v_predicate(
        self,
        config: AttnFwdConfig,
        work: AttnFwdWork,
        n_block: gl.tensor,
        is_first: gl.tensor = None,
        mask: gl.tensor = None,
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for copying V.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param work: current forward work item
        :type work: AttnFwdWork
        :param n_block: current N block index
        :type n_block: tensor
        :param is_first: whether the loaded block is first in the traversal
        :type is_first: tensor or None
        :param mask: optional predicate enabling the entire copy
        :type mask: tensor or None

        :return: V sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_N:
            return mask
        else:
            return make_seqlen_predicate(
                mn_block=n_block,
                actual_seqlen=work.actual_seqlen_k,
                offs_mn=config.copy_v_row_n_offs()[:, None],
                TILE_MN=config.TILE_N,
                is_boundary=is_first,
                mask=mask,
            )

    @gluon.jit
    def make_out_predicate(
        self, config: AttnFwdConfig, work: AttnFwdWork, Q_STAGE: gl.constexpr = 0
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for storing O.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param work: current forward work item
        :type work: AttnFwdWork
        :param Q_STAGE: query stage within the work item
        :type Q_STAGE: int

        :return: O sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_M and config.Q_STAGES == 1:
            return None
        else:
            return make_seqlen_predicate(
                mn_block=config.get_q_block(work, Q_STAGE),
                actual_seqlen=work.actual_seqlen_q,
                offs_mn=config.copy_o_row_m_offs()[:, None],
                TILE_MN=config.TILE_M // config.Q_STAGES,
                QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA if config.PACK_GQA else 1,
            )

    @gluon.jit
    def make_lse_predicate(
        self, config: AttnFwdConfig, work: AttnFwdWork, Q_STAGE: gl.constexpr = 0
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for storing LSE.

        :param config: attention forward configuration
        :type config: AttnFwdConfig
        :param work: current forward work item
        :type work: AttnFwdWork
        :param Q_STAGE: query stage within the work item
        :type Q_STAGE: int

        :return: LSE sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_M and config.Q_STAGES == 1:
            return None
        else:
            return make_seqlen_predicate(
                mn_block=config.get_q_block(work, Q_STAGE),
                actual_seqlen=work.actual_seqlen_q,
                offs_mn=config.mma_o_row_m_offs(),
                TILE_MN=config.TILE_M // config.Q_STAGES,
                QHEAD_PER_KVHEAD_PACKGQA=config.QHEAD_PER_KVHEAD_PACKGQA if config.PACK_GQA else 1,
            )


@gluon.aggregate
class AttnBwdPointerScheduler:
    """
    Resolve backward tile addresses from shared base pointers and element strides.

    :param q_ptr: base pointer to Q, or None when unused
    :type q_ptr: tensor or None
    :param k_ptr: base pointer to K, or None when unused
    :type k_ptr: tensor or None
    :param v_ptr: base pointer to V, or None when unused
    :type v_ptr: tensor or None
    :param lse_ptr: base pointer to base-2 LSE, or None when unused
    :type lse_ptr: tensor or None
    :param do_ptr: base pointer to dO, or None when unused
    :type do_ptr: tensor or None
    :param dpsum_ptr: base pointer to row-wise dPsum, or None when unused
    :type dpsum_ptr: tensor or None
    :param dq_accum_ptr: base pointer to FP32 dQ accumulator, or None when unused
    :type dq_accum_ptr: tensor or None
    :param dk_ptr: base pointer to dK or partial dK, or None when unused
    :type dk_ptr: tensor or None
    :param dv_ptr: base pointer to dV or partial dV, or None when unused
    :type dv_ptr: tensor or None
    :param stride_qb: Q batch stride in elements
    :type stride_qb: tensor
    :param stride_qh: Q head stride in elements
    :type stride_qh: tensor
    :param stride_qm: Q sequence stride in elements
    :type stride_qm: tensor
    :param stride_kb: K batch stride in elements
    :type stride_kb: tensor
    :param stride_kh: K head stride in elements
    :type stride_kh: tensor
    :param stride_kn: K sequence stride in elements
    :type stride_kn: tensor
    :param stride_vb: V batch stride in elements
    :type stride_vb: tensor
    :param stride_vh: V head stride in elements
    :type stride_vh: tensor
    :param stride_vn: V sequence stride in elements
    :type stride_vn: tensor
    :param stride_lb: LSELog2 batch stride in elements
    :type stride_lb: tensor
    :param stride_lh: LSELog2 head stride in elements
    :type stride_lh: tensor
    :param stride_dob: dO batch stride in elements
    :type stride_dob: tensor
    :param stride_doh: dO head stride in elements
    :type stride_doh: tensor
    :param stride_dom: dO sequence stride in elements
    :type stride_dom: tensor
    :param stride_pb: dPsum batch stride in elements
    :type stride_pb: tensor
    :param stride_ph: dPsum head stride in elements
    :type stride_ph: tensor
    :param stride_dqab: dQaccum batch stride in elements
    :type stride_dqab: tensor
    :param stride_dqah: dQaccum head stride in elements
    :type stride_dqah: tensor
    :param stride_dqam: dQaccum sequence stride in elements
    :type stride_dqam: tensor
    :param stride_dkb: dK batch stride in elements
    :type stride_dkb: tensor
    :param stride_dkh: dK head stride in elements
    :type stride_dkh: tensor
    :param stride_dkn: dK sequence stride in elements
    :type stride_dkn: tensor
    :param stride_dks: dK split stride in elements
    :type stride_dks: tensor
    :param stride_dvb: dV batch stride in elements
    :type stride_dvb: tensor
    :param stride_dvh: dV head stride in elements
    :type stride_dvh: tensor
    :param stride_dvn: dV sequence stride in elements
    :type stride_dvn: tensor
    :param stride_dvs: dV split stride in elements
    :type stride_dvs: tensor
    """

    q_ptr: gl.tensor | gl.constexpr
    k_ptr: gl.tensor | gl.constexpr
    v_ptr: gl.tensor | gl.constexpr
    lse_ptr: gl.tensor | gl.constexpr
    do_ptr: gl.tensor | gl.constexpr
    dpsum_ptr: gl.tensor | gl.constexpr
    dq_accum_ptr: gl.tensor | gl.constexpr
    dk_ptr: gl.tensor | gl.constexpr
    dv_ptr: gl.tensor | gl.constexpr
    stride_qb: gl.tensor
    stride_qh: gl.tensor
    stride_qm: gl.tensor
    stride_kb: gl.tensor
    stride_kh: gl.tensor
    stride_kn: gl.tensor
    stride_vb: gl.tensor
    stride_vh: gl.tensor
    stride_vn: gl.tensor
    stride_lb: gl.tensor
    stride_lh: gl.tensor
    stride_dob: gl.tensor
    stride_doh: gl.tensor
    stride_dom: gl.tensor
    stride_pb: gl.tensor
    stride_ph: gl.tensor
    stride_dqab: gl.tensor
    stride_dqah: gl.tensor
    stride_dqam: gl.tensor
    stride_dkb: gl.tensor
    stride_dkh: gl.tensor
    stride_dkn: gl.tensor
    stride_dks: gl.tensor
    stride_dvb: gl.tensor
    stride_dvh: gl.tensor
    stride_dvn: gl.tensor
    stride_dvs: gl.tensor

    @staticmethod
    @gluon.jit
    def create(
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
        Store raw backward pointers and strides independently of the current work item.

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

        :return: backward pointer scheduler shared across work items
        """
        return AttnBwdPointerScheduler(
            Q,
            K,
            V,
            LSELog2,
            dO,
            dPsum,
            dQaccum,
            dK,
            dV,
            gl.to_tensor(stride_qb),
            gl.to_tensor(stride_qh),
            gl.to_tensor(stride_qm),
            gl.to_tensor(stride_kb),
            gl.to_tensor(stride_kh),
            gl.to_tensor(stride_kn),
            gl.to_tensor(stride_vb),
            gl.to_tensor(stride_vh),
            gl.to_tensor(stride_vn),
            gl.to_tensor(stride_lb),
            gl.to_tensor(stride_lh),
            gl.to_tensor(stride_dob),
            gl.to_tensor(stride_doh),
            gl.to_tensor(stride_dom),
            gl.to_tensor(stride_pb),
            gl.to_tensor(stride_ph),
            gl.to_tensor(stride_dqab),
            gl.to_tensor(stride_dqah),
            gl.to_tensor(stride_dqam),
            gl.to_tensor(stride_dkb),
            gl.to_tensor(stride_dkh),
            gl.to_tensor(stride_dkn),
            gl.to_tensor(stride_dks),
            gl.to_tensor(stride_dvb),
            gl.to_tensor(stride_dvh),
            gl.to_tensor(stride_dvn),
            gl.to_tensor(stride_dvs),
        )

    @gluon.jit
    def make_q_ptrs(
        self,
        config: AttnBwdConfig,
        work: AttnBwdWork,
        m_block: gl.tensor,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct Q pointers for an M block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param m_block: block index along the M dimension
        :type m_block: tensor
        :param SWAP_AB: whether the K dimension precedes the M dimension
        :type SWAP_AB: bool

        :return: Q pointers of shape [TILE_M, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_M]
        """
        q_base_ptr = offset_batch_Q(
            base_ptr=self.q_ptr + work.head_idx * self.stride_qh,
            batch_idx=work.batch_idx,
            offset=work.offset_q,
            padded_offset=work.padded_offset_q,
            stride_batch=self.stride_qb,
            stride_seq=self.stride_qm,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
            USE_PADDED=False,
        )
        return make_ptrs(
            base_ptr=q_base_ptr,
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
        work: AttnBwdWork,
        SWAP_AB: gl.constexpr = False,
        K_STAGE: gl.constexpr = 0,
    ) -> gl.tensor:
        """
        Construct K pointers for the current N block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param SWAP_AB: whether the K dimension precedes the N dimension
        :type SWAP_AB: bool
        :param K_STAGE: index of the key subtile within the work item
        :type K_STAGE: int

        :return: K pointers of shape [TILE_N // K_STAGES, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_N // K_STAGES]
        """
        k_base_ptr = offset_batch_K(
            base_ptr=self.k_ptr + work.head_kv_idx * self.stride_kh,
            batch_idx=work.batch_idx,
            offset=work.offset_k,
            padded_offset=work.padded_offset_k,
            stride_batch=self.stride_kb,
            stride_seq=self.stride_kn,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_K,
            USE_PADDED=False,
        )
        return make_ptrs(
            base_ptr=k_base_ptr,
            mn_block=config.get_k_block(work, K_STAGE),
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
        work: AttnBwdWork,
        SWAP_AB: gl.constexpr = False,
        K_STAGE: gl.constexpr = 0,
    ) -> gl.tensor:
        """
        Construct V pointers for the current N block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param SWAP_AB: whether the K dimension precedes the N dimension
        :type SWAP_AB: bool
        :param K_STAGE: index of the key subtile within the work item
        :type K_STAGE: int

        :return: V pointers of shape [TILE_N // K_STAGES, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_N // K_STAGES]
        """
        v_base_ptr = offset_batch_K(
            base_ptr=self.v_ptr + work.head_kv_idx * self.stride_vh,
            batch_idx=work.batch_idx,
            offset=work.offset_k,
            padded_offset=work.padded_offset_k,
            stride_batch=self.stride_vb,
            stride_seq=self.stride_vn,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_K,
            USE_PADDED=False,
        )
        return make_ptrs(
            base_ptr=v_base_ptr,
            mn_block=config.get_k_block(work, K_STAGE),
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
        work: AttnBwdWork,
        m_block: gl.tensor,
    ) -> gl.tensor:
        """
        Construct LSE pointers for an M block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param m_block: block index along the M dimension
        :type m_block: tensor

        :return: LSE pointers of shape [TILE_M]
        """
        lse_base_ptr = offset_batch_Q(
            base_ptr=self.lse_ptr + work.head_idx * self.stride_lh,
            batch_idx=work.batch_idx,
            offset=work.offset_q,
            padded_offset=work.padded_offset_q,
            stride_batch=self.stride_lb,
            stride_seq=1,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
            USE_PADDED=True,
        )
        return make_ptrs(
            base_ptr=lse_base_ptr,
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
        work: AttnBwdWork,
        m_block: gl.tensor,
        SWAP_AB: gl.constexpr = False,
    ) -> gl.tensor:
        """
        Construct dO pointers for an M block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param m_block: block index along the M dimension
        :type m_block: tensor
        :param SWAP_AB: whether the K dimension precedes the M dimension
        :type SWAP_AB: bool

        :return: dO pointers of shape [TILE_M, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_M]
        """
        do_base_ptr = offset_batch_Q(
            base_ptr=self.do_ptr + work.head_idx * self.stride_doh,
            batch_idx=work.batch_idx,
            offset=work.offset_q,
            padded_offset=work.padded_offset_q,
            stride_batch=self.stride_dob,
            stride_seq=self.stride_dom,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
            USE_PADDED=False,
        )
        return make_ptrs(
            base_ptr=do_base_ptr,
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
        work: AttnBwdWork,
        m_block: gl.tensor,
    ) -> gl.tensor:
        """
        Construct dPsum pointers for an M block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param m_block: block index along the M dimension
        :type m_block: tensor

        :return: dPsum pointers of shape [TILE_M]
        """
        dpsum_base_ptr = offset_batch_Q(
            base_ptr=self.dpsum_ptr + work.head_idx * self.stride_ph,
            batch_idx=work.batch_idx,
            offset=work.offset_q,
            padded_offset=work.padded_offset_q,
            stride_batch=self.stride_pb,
            stride_seq=1,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
            USE_PADDED=True,
        )
        return make_ptrs(
            base_ptr=dpsum_base_ptr,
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
        work: AttnBwdWork,
        m_block: gl.tensor,
        SWAP_AB: gl.constexpr = True,
    ) -> gl.tensor:
        """
        Construct dQaccum pointers for an M block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param m_block: block index along the M dimension
        :type m_block: tensor
        :param SWAP_AB: whether the K dimension precedes the M dimension
        :type SWAP_AB: bool

        :return: dQaccum pointers of shape [TILE_M, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_M]
        """
        dq_accum_base_ptr = offset_batch_Q(
            base_ptr=self.dq_accum_ptr + work.head_idx * self.stride_dqah,
            batch_idx=work.batch_idx,
            offset=work.offset_q,
            padded_offset=work.padded_offset_q,
            stride_batch=self.stride_dqab,
            stride_seq=self.stride_dqam,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_Q,
            USE_PADDED=True,
        )
        return make_ptrs(
            base_ptr=dq_accum_base_ptr,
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
        work: AttnBwdWork,
        SWAP_AB: gl.constexpr = False,
        K_STAGE: gl.constexpr = 0,
    ) -> gl.tensor:
        """
        Construct dK pointers for the current N block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param SWAP_AB: whether the K dimension precedes the N dimension
        :type SWAP_AB: bool
        :param K_STAGE: index of the key subtile within the work item
        :type K_STAGE: int

        :return: dK pointers of shape [TILE_N // K_STAGES, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_N // K_STAGES]
        """
        dk_base_ptr = offset_batch_K(
            base_ptr=self.dk_ptr + work.head_kv_idx * self.stride_dkh,
            batch_idx=work.batch_idx,
            offset=work.offset_k,
            padded_offset=work.padded_offset_k,
            stride_batch=self.stride_dkb,
            stride_seq=self.stride_dkn,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_K,
            USE_PADDED=config.IS_SPLIT_QO,
        )
        if config.IS_SPLIT_QO:
            dk_base_ptr += work.split_idx * self.stride_dks
        return make_ptrs(
            base_ptr=dk_base_ptr,
            mn_block=config.get_k_block(work, K_STAGE),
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
        work: AttnBwdWork,
        SWAP_AB: gl.constexpr = False,
        K_STAGE: gl.constexpr = 0,
    ) -> gl.tensor:
        """
        Construct dV pointers for the current N block.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param SWAP_AB: whether the K dimension precedes the N dimension
        :type SWAP_AB: bool
        :param K_STAGE: index of the key subtile within the work item
        :type K_STAGE: int

        :return: dV pointers of shape [TILE_N // K_STAGES, TILE_K] if SWAP_AB is False, else [TILE_K, TILE_N // K_STAGES]
        """
        dv_base_ptr = offset_batch_K(
            base_ptr=self.dv_ptr + work.head_kv_idx * self.stride_dvh,
            batch_idx=work.batch_idx,
            offset=work.offset_k,
            padded_offset=work.padded_offset_k,
            stride_batch=self.stride_dvb,
            stride_seq=self.stride_dvn,
            HAS_CU_SEQLENS=config.HAS_CU_SEQLENS_K,
            USE_PADDED=config.IS_SPLIT_QO,
        )
        if config.IS_SPLIT_QO:
            dv_base_ptr += work.split_idx * self.stride_dvs
        return make_ptrs(
            base_ptr=dv_base_ptr,
            mn_block=config.get_k_block(work, K_STAGE),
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
        work: AttnBwdWork,
        m_block: gl.tensor,
        is_last: gl.tensor = None,
        mask: gl.tensor = None,
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for copying Q.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param m_block: current M block index
        :type m_block: tensor
        :param is_last: whether the loaded block is last in the traversal
        :type is_last: tensor or None
        :param mask: optional predicate enabling the entire copy
        :type mask: tensor or None

        :return: Q sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_M:
            return mask
        else:
            return make_seqlen_predicate(
                mn_block=m_block,
                actual_seqlen=work.actual_seqlen_q,
                offs_mn=config.copy_q_row_m_offs()[:, None],
                TILE_MN=config.TILE_M,
                is_boundary=is_last,
                mask=mask,
            )

    @gluon.jit
    def make_k_predicate(
        self, config: AttnBwdConfig, work: AttnBwdWork, K_STAGE: gl.constexpr = 0
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for copying K.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param K_STAGE: index of the key subtile within the work item
        :type K_STAGE: int

        :return: K sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_N:
            return None
        else:
            return make_seqlen_predicate(
                mn_block=config.get_k_block(work, K_STAGE),
                actual_seqlen=work.actual_seqlen_k,
                offs_mn=config.copy_k_row_n_offs()[:, None],
                TILE_MN=config.TILE_N // config.K_STAGES,
            )

    @gluon.jit
    def make_v_predicate(
        self, config: AttnBwdConfig, work: AttnBwdWork, K_STAGE: gl.constexpr = 0
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for copying V.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param K_STAGE: index of the key subtile within the work item
        :type K_STAGE: int

        :return: V sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_N:
            return None
        else:
            return make_seqlen_predicate(
                mn_block=config.get_k_block(work, K_STAGE),
                actual_seqlen=work.actual_seqlen_k,
                offs_mn=config.copy_v_row_n_offs()[:, None],
                TILE_MN=config.TILE_N // config.K_STAGES,
            )

    @gluon.jit
    def make_lse_predicate(
        self,
        config: AttnBwdConfig,
        work: AttnBwdWork,
        m_block: gl.tensor,
        is_last: gl.tensor = None,
        mask: gl.tensor = None,
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for copying LSE.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param m_block: current M block index
        :type m_block: tensor
        :param is_last: whether the loaded block is last in the traversal
        :type is_last: tensor or None
        :param mask: optional predicate enabling the entire copy
        :type mask: tensor or None

        :return: LSE sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_M:
            return mask
        else:
            return make_seqlen_predicate(
                mn_block=m_block,
                actual_seqlen=work.actual_seqlen_q,
                offs_mn=config.copy_q_row_m_offs(),
                TILE_MN=config.TILE_M,
                is_boundary=is_last,
                mask=mask,
            )

    @gluon.jit
    def make_do_predicate(
        self,
        config: AttnBwdConfig,
        work: AttnBwdWork,
        m_block: gl.tensor,
        is_last: gl.tensor = None,
        mask: gl.tensor = None,
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for copying dO.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param m_block: current M block index
        :type m_block: tensor
        :param is_last: whether the loaded block is last in the traversal
        :type is_last: tensor or None
        :param mask: optional predicate enabling the entire copy
        :type mask: tensor or None

        :return: dO sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_M:
            return mask
        else:
            return make_seqlen_predicate(
                mn_block=m_block,
                actual_seqlen=work.actual_seqlen_q,
                offs_mn=config.copy_do_row_m_offs()[:, None],
                TILE_MN=config.TILE_M,
                is_boundary=is_last,
                mask=mask,
            )

    @gluon.jit
    def make_dpsum_predicate(
        self,
        config: AttnBwdConfig,
        work: AttnBwdWork,
        m_block: gl.tensor,
        is_last: gl.tensor = None,
        mask: gl.tensor = None,
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for copying dPsum.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param m_block: current M block index
        :type m_block: tensor
        :param is_last: whether the loaded block is last in the traversal
        :type is_last: tensor or None
        :param mask: optional predicate enabling the entire copy
        :type mask: tensor or None

        :return: dPsum sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_M:
            return mask
        else:
            return make_seqlen_predicate(
                mn_block=m_block,
                actual_seqlen=work.actual_seqlen_q,
                offs_mn=config.copy_do_row_m_offs(),
                TILE_MN=config.TILE_M,
                is_boundary=is_last,
                mask=mask,
            )

    @gluon.jit
    def make_dk_predicate(
        self, config: AttnBwdConfig, work: AttnBwdWork, K_STAGE: gl.constexpr = 0
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for copying dK.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param K_STAGE: index of the key subtile within the work item
        :type K_STAGE: int

        :return: dK sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_N or config.IS_SPLIT_QO:
            return None
        else:
            return make_seqlen_predicate(
                mn_block=config.get_k_block(work, K_STAGE),
                actual_seqlen=work.actual_seqlen_k,
                offs_mn=config.mma_dk_row_n_offs()[:, None]
                if config.QHEAD_PER_KVHEAD > 1
                else config.copy_dk_row_n_offs()[:, None],
                TILE_MN=config.TILE_N // config.K_STAGES,
            )

    @gluon.jit
    def make_dv_predicate(
        self, config: AttnBwdConfig, work: AttnBwdWork, K_STAGE: gl.constexpr = 0
    ) -> gl.tensor | None:
        """
        Construct the sequence length predicate for copying dV.

        :param config: attention backward configuration
        :type config: AttnBwdConfig
        :param work: current backward work item
        :type work: AttnBwdWork
        :param K_STAGE: index of the key subtile within the work item
        :type K_STAGE: int

        :return: dV sequence length predicate, or None if no mask is needed
        """
        if config.EVEN_N or config.IS_SPLIT_QO:
            return None
        else:
            return make_seqlen_predicate(
                mn_block=config.get_k_block(work, K_STAGE),
                actual_seqlen=work.actual_seqlen_k,
                offs_mn=config.mma_dv_row_n_offs()[:, None]
                if config.QHEAD_PER_KVHEAD > 1
                else config.copy_dv_row_n_offs()[:, None],
                TILE_MN=config.TILE_N // config.K_STAGES,
            )


@gluon.aggregate
class AttnMaskScheduler:
    """
    Bind score masking to the fixed subtile while the opposite block index advances.

    :param fixed_block: query subtile index for forward or key subtile index for backward
    :type fixed_block: tensor
    :param fully_visible: block ranges that need no score mask for the fixed subtile
    :type fully_visible: AttnBlockRanges
    :param SWAP_AB: whether scores are stored as [N, M] instead of [M, N]
    :type SWAP_AB: bool
    """

    fixed_block: gl.tensor
    fully_visible: AttnBlockRanges
    SWAP_AB: gl.constexpr

    @staticmethod
    @gluon.jit
    def create(
        config: "AttnFwdConfig | AttnBwdConfig",
        work: "AttnFwdWork | AttnBwdWork",
        block_sched: "AttnFwdBlockScheduler | AttnBwdBlockScheduler",
        SWAP_AB: gl.constexpr = False,
        STAGE: gl.constexpr = 0,
    ) -> "AttnMaskScheduler":
        """
        Build a mask scheduler from an attention configuration.

        :param config: forward or backward configuration
        :type config: AttnFwdConfig or AttnBwdConfig
        :param work: current forward or backward work item
        :type work: AttnFwdWork or AttnBwdWork
        :param block_sched: block scheduler providing the fully visible ranges for each stage
        :type block_sched: AttnFwdBlockScheduler or AttnBwdBlockScheduler
        :param SWAP_AB: boolean flag indicating if M and N are swapped for backward
        :type SWAP_AB: bool
        :param STAGE: query stage for forward or key stage for backward
        :type STAGE: int

        :return: mask scheduler bound to the fixed query or key block
        """
        if not SWAP_AB:
            fixed_block = config.get_q_block(work, STAGE)
        else:
            fixed_block = config.get_k_block(work, STAGE)

        return AttnMaskScheduler(fixed_block, block_sched.fully_visible[STAGE], SWAP_AB)

    @gluon.jit
    def is_fully_visible(self, iter_block: gl.tensor) -> gl.tensor:
        """
        Check whether the score tile needs no mask for the current stage.

        :param iter_block: key block index for forward or query block index for backward
        :type iter_block: tensor

        :return: whether the score tile is fully visible
        """
        return self.fully_visible.contains(iter_block)

    @gluon.jit
    def apply_mask(
        self,
        config: "AttnFwdConfig | AttnBwdConfig",
        work: "AttnFwdWork | AttnBwdWork",
        acc_S: gl.tensor,
        iter_block: gl.tensor,
    ) -> gl.tensor:
        """
        Apply the configured seqlen, causal, local, and sink masks to the attention scores.

        :param config: forward or backward configuration
        :type config: AttnFwdConfig or AttnBwdConfig
        :param work: current forward or backward work item
        :type work: AttnFwdWork or AttnBwdWork
        :param acc_S: attention scores
        :type acc_S: tensor
        :param iter_block: block index of the iterated dimension
        :type iter_block: tensor

        :return: masked attention scores
        """
        if not self.is_fully_visible(iter_block):
            if not self.SWAP_AB:
                m_block = self.fixed_block
                n_block = iter_block
                offs_m = config.mma_s_row_m_offs()
                offs_n = config.mma_s_col_n_offs()
                QHEAD_PER_KVHEAD_PACKGQA: gl.constexpr = config.QHEAD_PER_KVHEAD_PACKGQA
            else:
                m_block = iter_block
                n_block = self.fixed_block
                offs_m = config.mma_s_col_m_offs()
                offs_n = config.mma_s_row_n_offs()
                QHEAD_PER_KVHEAD_PACKGQA: gl.constexpr = 1

            acc_S = apply_mask(
                acc_S=acc_S,
                m_block=m_block,
                n_block=n_block,
                offs_m=offs_m,
                offs_n=offs_n,
                seqlen_q=work.actual_seqlen_q,
                seqlen_k=work.actual_seqlen_k,
                window_size_sink=work.window_size_sink,
                window_size_left=work.window_size_left,
                window_size_right=work.window_size_right,
                window_size_near=work.window_size_near,
                MASK_SEQLEN_Q=not config.EVEN_M,
                MASK_SEQLEN_K=not config.EVEN_N,
                MASK_CAUSAL=config.IS_CAUSAL,
                MASK_LOCAL=config.IS_LOCAL,
                QHEAD_PER_KVHEAD_PACKGQA=QHEAD_PER_KVHEAD_PACKGQA,
                SWAP_AB=self.SWAP_AB,
            )
        return acc_S


@gluon.aggregate
class AttnSoftmaxScheduler:
    """
    Share score scaling, sparse thresholds and normalization across softmax operations.

    :param softmax_scale_log2: score multiplier for base-2 exponentiation
    :type softmax_scale_log2: tensor
    :param softmax_threshold_log2: per-query log2 threshold, or None for dense attention
    :type softmax_threshold_log2: tensor or None
    :param CHECK_INF: replace -inf only in the arithmetic reference
    :type CHECK_INF: bool
    """

    softmax_scale_log2: gl.tensor
    softmax_threshold_log2: gl.tensor | gl.constexpr = None
    CHECK_INF: gl.constexpr = False

    @staticmethod
    @gluon.jit
    def create(
        config: "AttnFwdConfig | AttnBwdConfig",
        work: "AttnFwdWork | AttnBwdWork",
        num_n_blocks: gl.tensor = None,
        m_block: gl.tensor = None,
        SWAP_AB: gl.constexpr = False,
        Q_STAGE: gl.constexpr = 0,
    ) -> "AttnSoftmaxScheduler":
        """
        Build a softmax scheduler for the current query block.

        :param config: forward or backward configuration
        :type config: AttnFwdConfig or AttnBwdConfig
        :param work: current forward or backward work item
        :type work: AttnFwdWork or AttnBwdWork
        :param num_n_blocks: number of key blocks assigned to the forward tile
        :type num_n_blocks: tensor or None
        :param m_block: current query block for backward, omitted for forward
        :type m_block: tensor or None
        :param SWAP_AB: whether scores are stored as [N, M] instead of [M, N]
        :type SWAP_AB: bool
        :param Q_STAGE: query stage within the forward tile
        :type Q_STAGE: int

        :return: softmax scheduler with the score scale and optional sparse threshold
        """
        softmax_threshold_log2 = None
        if config.IS_SPARSE:
            softmax_threshold_log2 = AttnSoftmaxScheduler.get_threshold_log2(
                config,
                work,
                num_n_blocks=num_n_blocks,
                m_block=m_block,
                SWAP_AB=SWAP_AB,
                Q_STAGE=Q_STAGE,
            )

        if not SWAP_AB:
            CHECK_INF: gl.constexpr = (
                (config.Q_STAGES > 1 and not config.EVEN_M)
                or not config.EVEN_N
                or config.IS_CAUSAL
                or config.IS_LOCAL
            )
        else:
            CHECK_INF: gl.constexpr = False

        return AttnSoftmaxScheduler(
            config.softmax_scale_log2,
            softmax_threshold_log2,
            CHECK_INF,
        )

    @staticmethod
    @gluon.jit
    def get_threshold_log2(
        config: "AttnFwdConfig | AttnBwdConfig",
        work: "AttnFwdWork | AttnBwdWork",
        num_n_blocks: gl.tensor = None,
        m_block: gl.tensor = None,
        SWAP_AB: gl.constexpr = False,
        Q_STAGE: gl.constexpr = 0,
    ) -> gl.tensor:
        """
        Compute per-query sparse thresholds in the score layout.

        :param config: forward or backward configuration
        :type config: AttnFwdConfig or AttnBwdConfig
        :param work: current forward or backward work item
        :type work: AttnFwdWork or AttnBwdWork
        :param num_n_blocks: number of key blocks assigned to the forward tile
        :type num_n_blocks: tensor or None
        :param m_block: current query block for backward, omitted for forward
        :type m_block: tensor or None
        :param SWAP_AB: whether scores are stored as [N, M] instead of [M, N]
        :type SWAP_AB: bool
        :param Q_STAGE: query stage within the forward tile
        :type Q_STAGE: int

        :return: log2 thresholds along the query dimension of the score tile
        """
        max_visible_len = None
        if not SWAP_AB:
            q_block = config.get_q_block(work, Q_STAGE)
            TILE_M: gl.constexpr = config.TILE_M // config.Q_STAGES
            row_layout: gl.constexpr = config.mma_s_row_layout
            QHEAD_PER_KVHEAD_PACKGQA: gl.constexpr = config.QHEAD_PER_KVHEAD_PACKGQA
            if config.IS_LOCAL or config.IS_SPLIT_KV:
                max_visible_len = gl.maximum(num_n_blocks, 1) * config.TILE_N
        else:
            q_block = m_block
            TILE_M: gl.constexpr = config.TILE_M
            row_layout: gl.constexpr = config.mma_s_col_layout
            QHEAD_PER_KVHEAD_PACKGQA: gl.constexpr = 1

        # Compute thresholds before broadcasting them to the MMA layout.
        row_offsets = gl.arange(0, TILE_M, config.softmax_threshold_layout)
        visible_len = get_visible_len(
            m_block=q_block,
            seqlen_q=work.actual_seqlen_q,
            seqlen_k=work.actual_seqlen_k,
            row_offsets=row_offsets,
            max_visible_len=max_visible_len,
            IS_CAUSAL=config.IS_CAUSAL,
            QHEAD_PER_KVHEAD_PACKGQA=QHEAD_PER_KVHEAD_PACKGQA,
        )
        softmax_threshold_log2 = get_softmax_threshold(
            softmax_threshold=config.softmax_threshold,
            visible_len=visible_len,
            IS_LOG2=True,
        )
        if not SWAP_AB:
            softmax_threshold_log2 = gl.where(
                make_seqlen_predicate(
                    mn_block=q_block,
                    actual_seqlen=work.actual_seqlen_q,
                    offs_mn=row_offsets,
                    TILE_MN=TILE_M,
                    QHEAD_PER_KVHEAD_PACKGQA=QHEAD_PER_KVHEAD_PACKGQA,
                ),
                softmax_threshold_log2,
                float("inf"),
            )
        return gl.convert_layout(softmax_threshold_log2, row_layout)

    @gluon.jit
    def update_row_scale(
        self,
        row_max: gl.tensor,
        row_max_curr: gl.tensor,
        row_skip: gl.tensor = None,
        RESCALE_THRESHOLD: gl.constexpr = None,
    ) -> tuple[gl.tensor, gl.tensor, gl.tensor]:
        """
        Update the running maximum and the scale for the previous row sum and output.

        :param row_max: previous running maximum
        :type row_max: tensor
        :param row_max_curr: maximum score per row of the current tile
        :type row_max_curr: tensor
        :param row_skip: rows that must not contribute to the online softmax
        :type row_skip: tensor or None
        :param RESCALE_THRESHOLD: log2 increase allowed before rescaling, or None to always rescale
        :type RESCALE_THRESHOLD: float or None

        :return row_max_new: updated running maximum
        :return safe_max: reference for computing the current probabilities
        :return row_scale: scale for the previous row sum and output
        """
        return update_row_scale(
            row_max,
            row_max_curr,
            self.softmax_scale_log2,
            row_skip=row_skip,
            CHECK_INF=self.CHECK_INF,
            RESCALE_THRESHOLD=RESCALE_THRESHOLD,
        )

    @gluon.jit
    def compute_plog2(
        self,
        acc_S: gl.tensor,
        row_max: gl.tensor = None,
        rLSE: gl.tensor = None,
    ) -> gl.tensor:
        """
        Compute the base-2 exponents for the current forward or backward tile.

        :param acc_S: forward scores [M, N] or backward scores [N, M]
        :type acc_S: tensor
        :param row_max: safe per-query maximum for forward score arithmetic
        :type row_max: tensor or None
        :param rLSE: per-query log2 LSE for backward, or None if folded into the score MMA
        :type rLSE: tensor or None

        :return: base-2 exponents in the score layout
        """
        return compute_plog2(acc_S, self.softmax_scale_log2, row_max=row_max, rLSE=rLSE)

    @staticmethod
    @gluon.jit
    def finalize_scale(
        config: AttnFwdConfig,
        row_sum: gl.tensor,
    ) -> gl.tensor:
        """
        Compute the normalization scale for the output accumulator.

        :param config: forward configuration containing the value scale
        :type config: AttnFwdConfig
        :param row_sum: final unnormalized probability sum
        :type row_sum: tensor

        :return: per-row output scale
        """
        return finalize_scale(row_sum, config.value_scale)

    @staticmethod
    @gluon.jit
    def finalize_lse(
        config: AttnFwdConfig,
        row_max: gl.tensor,
        row_sum: gl.tensor,
        FAST_MATH: gl.constexpr = True,
    ) -> gl.tensor:
        """
        Compute base-2 LSE for Split-KV and natural-log LSE otherwise.

        :param config: forward configuration containing the score scales and split mode
        :type config: AttnFwdConfig
        :param row_max: final running maximum per row
        :type row_max: tensor
        :param row_sum: final unnormalized probability sum
        :type row_sum: tensor
        :param FAST_MATH: compute LSE with approximate FTZ log2 before converting the base
        :type FAST_MATH: bool

        :return: per-row LSE in the output base
        """
        IS_LOG2: gl.constexpr = config.IS_SPLIT_KV or FAST_MATH
        rLSE = finalize_lse(
            row_max,
            row_sum,
            config.softmax_scale_log2 if IS_LOG2 else config.softmax_scale,
            IS_LOG2=IS_LOG2,
            FAST_MATH=FAST_MATH,
        )
        if FAST_MATH and not config.IS_SPLIT_KV:
            ln2: gl.constexpr = 0.6931471805599453
            rLSE *= ln2
        return rLSE

    @gluon.jit
    def score_skip(
        self,
        config: AttnFwdConfig,
        row_max_curr: gl.tensor,
        row_max: gl.tensor,
        row_sum: gl.tensor,
        FAST_MATH: gl.constexpr = True,
    ) -> tuple[gl.tensor, gl.tensor]:
        """
        Determine which rows can skip the current tile.

        :param config: forward configuration
        :type config: AttnFwdConfig
        :param row_max_curr: maximum score per row of the current tile
        :type row_max_curr: tensor
        :param row_max: running maximum values per row
        :type row_max: tensor
        :param row_sum: running sum values per row
        :type row_sum: tensor
        :param FAST_MATH: use approximate FTZ log2
        :type FAST_MATH: bool

        :return row_skip: rows preceding the first required query
        :return is_skip: whether the entire compute partition can skip
        """
        offs_m = None
        if config.IS_CAUSAL or config.IS_LOCAL:
            offs_m = config.mma_s_row_m_offs() // config.QHEAD_PER_KVHEAD_PACKGQA

        return score_skip(
            row_max_curr=row_max_curr,
            row_max=row_max,
            row_sum=row_sum,
            scale_log2=self.softmax_scale_log2,
            softmax_threshold_log2=self.softmax_threshold_log2,
            offs_m=offs_m,
            FAST_MATH=FAST_MATH,
        )

    @gluon.jit
    def prob_skip(
        self,
        rPlog2: gl.tensor,
    ) -> gl.tensor:
        """
        Determine whether the current block can be skipped based on the softmax threshold.

        :param rPlog2: attention probabilities tensor in log2-domain
        :type rPlog2: tensor

        :return is_skip: boolean indicating whether the block can be skipped
        """
        return prob_skip(
            rPlog2=rPlog2,
            softmax_threshold_log2=self.softmax_threshold_log2,
        )
