# Copyright (c) 2026, Jingze Shi.
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.aggregate
class AttnBlockRange:
    """
    Represent a half-open range of physical query or key blocks.

    :param block_min: inclusive lower bound of the block range
    :type block_min: tensor
    :param block_max: exclusive upper bound of the block range
    :type block_max: tensor
    """

    block_min: gl.tensor
    block_max: gl.tensor

    @gluon.jit
    def size(self) -> gl.tensor:
        """
        Count blocks in a normalized traversal range.

        :return: number of blocks in the range
        """
        return self.block_max - self.block_min

    @gluon.jit
    def is_empty(self) -> gl.tensor:
        """
        Check whether the range is empty.

        :return: whether the range contains no blocks
        """
        return self.block_max <= self.block_min

    @gluon.jit
    def contains(self, block: gl.tensor) -> gl.tensor:
        """
        Check membership in the half-open block range.

        :param block: physical block index
        :type block: tensor

        :return: whether the block is in the range
        """
        return (block >= self.block_min) & (block < self.block_max)


@gluon.aggregate
class AttnBlockRanges:
    """
    Group the block ranges used for traversal or per-stage visibility.

    Traversal ranges are disjoint so each block is visited once. Fully visible
    ranges may overlap because membership is checked across all three bands.

    :param diagonal: near-diagonal band, or the entire range for non-local attention
    :type diagonal: AttnBlockRange
    :param window: distant local band separated from the diagonal by a gap
    :type window: AttnBlockRange
    :param sink: block range covered by the prefix sink
    :type sink: AttnBlockRange
    """

    diagonal: AttnBlockRange
    window: AttnBlockRange
    sink: AttnBlockRange

    @gluon.jit
    def contains(self, block: gl.tensor) -> gl.tensor:
        """
        Check membership in the union of the three block ranges.

        :param block: physical key block index for forward or query block index for backward
        :type block: tensor

        :return: whether the block belongs to at least one range
        """
        return (
            self.diagonal.contains(block) | self.window.contains(block) | self.sink.contains(block)
        )


@gluon.jit
def get_n_block_min_max(
    seqlen_q: gl.tensor,
    seqlen_k: gl.tensor,
    m_block: gl.tensor,
    split_idx: gl.tensor,
    window_size_sink: gl.tensor,
    window_size_left: gl.tensor,
    window_size_right: gl.tensor,
    window_size_near: gl.tensor,
    NUM_SPLITS: gl.constexpr,
    Q_STAGES: gl.constexpr,
    TILE_N: gl.constexpr,
    TILE_M: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    IS_LOCAL: gl.constexpr,
    IS_SPLIT_KV: gl.constexpr,
    QHEAD_PER_KVHEAD_PACKGQA: gl.constexpr,
) -> tuple[AttnBlockRanges, gl.tuple]:
    """
    Compute the key block ranges shared by all Q stages of a forward work item.

    :param seqlen_q: sequence length of the query
    :type seqlen_q: tensor
    :param seqlen_k: sequence length of the key
    :type seqlen_k: tensor
    :param m_block: current block index along the M dimension
    :type m_block: tensor
    :param split_idx: index of the current KV split
    :type split_idx: tensor
    :param window_size_sink: prefix-sink token count
    :type window_size_sink: tensor
    :param window_size_left: distant local band token count
    :type window_size_left: tensor
    :param window_size_right: gap token count after the near-diagonal window
    :type window_size_right: tensor
    :param window_size_near: near-diagonal local token count
    :type window_size_near: tensor
    :param NUM_SPLITS: number of KV splits
    :type NUM_SPLITS: int
    :param Q_STAGES: number of independent query subtiles sharing one key traversal
    :type Q_STAGES: int
    :param TILE_N: tile size along the N dimension
    :type TILE_N: int
    :param TILE_M: total query rows per work item across all Q stages
    :type TILE_M: int
    :param IS_CAUSAL: boolean flag indicating if the attention is causal
    :type IS_CAUSAL: bool
    :param IS_LOCAL: boolean flag indicating if local attention is enabled
    :type IS_LOCAL: bool
    :param IS_SPLIT_KV: boolean flag indicating if the KV range is split
    :type IS_SPLIT_KV: bool
    :param QHEAD_PER_KVHEAD_PACKGQA: query rows per token, or one without packing
    :type QHEAD_PER_KVHEAD_PACKGQA: int

    :return: disjoint key traversal ranges and fully visible ranges for each Q stage
    """
    zero = gl.to_tensor(0)
    empty = AttnBlockRange(zero, zero)
    stage_m: gl.constexpr = TILE_M // Q_STAGES
    offset = seqlen_k - seqlen_q
    if IS_LOCAL:
        near = window_size_near + gl.where(window_size_right == 0, window_size_left, 0)
        far = window_size_near + window_size_right
        has_far = (window_size_right > 0) & (window_size_left > 0)

    # Only complete key blocks visible to every valid query in a stage can skip masking.
    fully_visible = ()
    for q_stage in gl.static_range(Q_STAGES):
        q0 = m_block * TILE_M + q_stage * stage_m
        q1 = q0 + stage_m
        if QHEAD_PER_KVHEAD_PACKGQA > 1:
            q0 = q0 // QHEAD_PER_KVHEAD_PACKGQA
            q1 = gl.cdiv(q1, QHEAD_PER_KVHEAD_PACKGQA)
        q1 = gl.minimum(q1, seqlen_q)
        if IS_CAUSAL and not IS_LOCAL:
            first = seqlen_k - gl.minimum(seqlen_k, seqlen_q - q0 - 1)
            last = seqlen_k - gl.minimum(seqlen_k, seqlen_q - q1)
        else:
            first = q0 + offset + 1
            last = q1 + offset
        if gl.constexpr(q_stage == 0):
            cta_first = first
            has_rows = q0 < seqlen_q
        if gl.constexpr(q_stage == Q_STAGES - 1):
            cta_last = last

        complete = first if IS_CAUSAL or IS_LOCAL else seqlen_k
        lower = gl.maximum(gl.where(q0 < seqlen_q, complete, 0), 0)
        if IS_LOCAL:
            sink_end = gl.minimum(window_size_sink, lower)
            start = last - near
            diag_lo = gl.cdiv(gl.where(start <= sink_end, 0, start), TILE_N)
            diag_hi = gl.where(near > 0, lower, 0) // TILE_N
            start = last - far - window_size_left
            window_lo = gl.cdiv(gl.where(start <= sink_end, 0, start), TILE_N)
            window_hi = gl.maximum(gl.where(has_far, lower - far, 0), 0) // TILE_N
            stage_ranges = AttnBlockRanges(
                AttnBlockRange(gl.minimum(diag_lo, diag_hi), diag_hi),
                AttnBlockRange(gl.minimum(window_lo, window_hi), window_hi),
                AttnBlockRange(zero, sink_end // TILE_N),
            )
        else:
            stage_ranges = AttnBlockRanges(AttnBlockRange(zero, lower // TILE_N), empty, empty)
        fully_visible += (stage_ranges,)

    # Round outward for traversal and exclude blocks already covered by an earlier band.
    n_block_sink_max = zero
    n_block_window_min = zero
    n_block_window_max = zero
    n_block_min = zero
    if IS_LOCAL:
        upper = gl.maximum(gl.where(has_rows, cta_last, 0), 0)
        n_block_sink_max = gl.cdiv(gl.minimum(window_size_sink, upper), TILE_N)
        window_end = gl.cdiv(gl.maximum(gl.where(has_far, upper - far, 0), 0), TILE_N)
        window_start = gl.maximum(cta_first - far - window_size_left, 0) // TILE_N
        n_block_window_min = gl.maximum(n_block_sink_max, gl.minimum(window_start, window_end))
        n_block_window_max = gl.maximum(n_block_window_min, window_end)
        diag_end = gl.cdiv(gl.where(near > 0, upper, 0), TILE_N)
        diag_start = gl.maximum(cta_first - near, 0) // TILE_N
        n_block_min = gl.maximum(n_block_window_max, gl.minimum(diag_start, diag_end))
        n_block_max = gl.maximum(n_block_min, diag_end)
    else:
        upper = cta_last if IS_CAUSAL else seqlen_k
        n_block_max = (upper // TILE_N) + ((upper % TILE_N) != 0).to(gl.int32)

    if IS_SPLIT_KV:
        # Partition the concatenated sink, window and diagonal ranges without counting gaps.
        num_window_blocks = n_block_window_max - n_block_window_min
        num_diag_blocks = n_block_max - n_block_min
        total_n_blocks = n_block_sink_max + num_window_blocks + num_diag_blocks
        base = total_n_blocks // NUM_SPLITS
        extra = total_n_blocks % NUM_SPLITS
        split_start = split_idx * base + gl.minimum(split_idx, extra)
        split_end = split_start + base + (split_idx < extra).to(gl.int32)
        sink = AttnBlockRange(
            gl.minimum(split_start, n_block_sink_max), gl.minimum(split_end, n_block_sink_max)
        )
        window_start = split_start - n_block_sink_max
        window_end = split_end - n_block_sink_max
        window = AttnBlockRange(
            n_block_window_min + gl.clamp(window_start, 0, num_window_blocks),
            n_block_window_min + gl.clamp(window_end, 0, num_window_blocks),
        )
        diagonal = AttnBlockRange(
            n_block_min + gl.maximum(window_start - num_window_blocks, 0),
            n_block_min + gl.maximum(window_end - num_window_blocks, 0),
        )
    else:
        sink = AttnBlockRange(zero, n_block_sink_max)
        window = AttnBlockRange(n_block_window_min, n_block_window_max)
        diagonal = AttnBlockRange(n_block_min, n_block_max)

    return AttnBlockRanges(diagonal, window, sink), fully_visible


@gluon.jit
def get_m_block_min_max(
    seqlen_q: gl.tensor,
    seqlen_k: gl.tensor,
    n_block: gl.tensor,
    split_idx: gl.tensor,
    window_size_sink: gl.tensor,
    window_size_left: gl.tensor,
    window_size_right: gl.tensor,
    window_size_near: gl.tensor,
    NUM_SPLITS: gl.constexpr,
    K_STAGES: gl.constexpr,
    TILE_N: gl.constexpr,
    TILE_M: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    IS_LOCAL: gl.constexpr,
    IS_SPLIT_QO: gl.constexpr,
) -> tuple[AttnBlockRanges, gl.tuple]:
    """
    Compute the query block ranges shared by all K stages of a backward work item.

    :param seqlen_q: sequence length of the query
    :type seqlen_q: tensor
    :param seqlen_k: sequence length of the key
    :type seqlen_k: tensor
    :param n_block: index of the full key tile in units of TILE_N rows
    :type n_block: tensor
    :param split_idx: index of the current QO split
    :type split_idx: tensor
    :param window_size_sink: prefix-sink token count
    :type window_size_sink: tensor
    :param window_size_left: distant local band token count
    :type window_size_left: tensor
    :param window_size_right: gap token count after the near-diagonal window
    :type window_size_right: tensor
    :param window_size_near: near-diagonal local token count
    :type window_size_near: tensor
    :param NUM_SPLITS: number of QO splits
    :type NUM_SPLITS: int
    :param K_STAGES: number of independent key subtiles sharing one query traversal
    :type K_STAGES: int
    :param TILE_N: total key rows per work item across all K stages
    :type TILE_N: int
    :param TILE_M: tile size along the M dimension
    :type TILE_M: int
    :param IS_CAUSAL: boolean flag indicating if the attention is causal
    :type IS_CAUSAL: bool
    :param IS_LOCAL: boolean flag indicating if local attention is enabled
    :type IS_LOCAL: bool
    :param IS_SPLIT_QO: boolean flag indicating if the QO range is split
    :type IS_SPLIT_QO: bool

    :return: disjoint query traversal ranges and fully visible ranges for each K stage
    """
    gl.static_assert(K_STAGES > 0 and TILE_N % K_STAGES == 0)
    zero = gl.to_tensor(0)
    empty = AttnBlockRange(zero, zero)
    stage_n: gl.constexpr = TILE_N // K_STAGES
    offset = seqlen_q - seqlen_k
    if IS_LOCAL:
        near = window_size_near + gl.where(window_size_right == 0, window_size_left, 0)
        far = window_size_near + window_size_right
        has_far = (window_size_right > 0) & (window_size_left > 0)

    fully_visible = ()
    for k_stage in gl.static_range(K_STAGES):
        k0 = n_block * TILE_N + k_stage * stage_n
        k1 = gl.minimum(k0 + stage_n, seqlen_k)
        if IS_CAUSAL and not IS_LOCAL:
            first = seqlen_q - gl.minimum(seqlen_q, seqlen_k - k0)
            last = seqlen_q - gl.minimum(seqlen_q, seqlen_k - k1 + 1)
        else:
            first = k0 + offset
            last = k1 - 1 + offset
        if gl.constexpr(k_stage == 0):
            cta_first = first
            has_keys = k0 < seqlen_k
        if gl.constexpr(k_stage == K_STAGES - 1):
            cta_last = last

        # A partial key stage always needs masking, even for complete query blocks.
        upper = gl.where(k0 + stage_n <= seqlen_k, seqlen_q, 0)
        if IS_LOCAL:
            all_sink = k1 <= window_size_sink
            start = gl.maximum(k0, window_size_sink) + offset
            diag_lo = gl.cdiv(gl.maximum(last, 0), TILE_M)
            diag_hi = gl.clamp(start + near, 0, upper) // TILE_M
            diag_hi = gl.where((near > 0) & ~all_sink, diag_hi, 0)
            window_lo = gl.cdiv(gl.maximum(last + far, 0), TILE_M)
            window_hi = gl.clamp(start + far + window_size_left, 0, upper) // TILE_M
            window_hi = gl.where(has_far & ~all_sink, window_hi, 0)
            sink_hi = gl.where(all_sink, upper // TILE_M, 0)
            stage_ranges = AttnBlockRanges(
                AttnBlockRange(gl.minimum(diag_lo, diag_hi), diag_hi),
                AttnBlockRange(gl.minimum(window_lo, window_hi), window_hi),
                AttnBlockRange(gl.minimum(diag_lo, sink_hi), sink_hi),
            )
        else:
            lo = gl.cdiv(gl.maximum(last, 0), TILE_M) if IS_CAUSAL else zero
            hi = upper // TILE_M
            stage_ranges = AttnBlockRanges(AttnBlockRange(gl.minimum(lo, hi), hi), empty, empty)
        fully_visible += (stage_ranges,)

    upper = gl.where(has_keys, seqlen_q, 0)
    m_block_min = gl.clamp(cta_first, 0, upper) // TILE_M if IS_CAUSAL or IS_LOCAL else zero
    m_block_max = (upper // TILE_M) + ((upper % TILE_M) != 0).to(gl.int32)
    m_block_window_min = zero
    m_block_window_max = zero
    m_block_sink_min = zero
    m_block_sink_max = zero
    if IS_LOCAL:
        # A key tile touching the sink already covers the entire causal query suffix.
        has_sink = n_block * TILE_N < window_size_sink
        m_block_sink_min = gl.where(has_sink, m_block_min, 0)
        m_block_sink_max = gl.where(has_sink, m_block_max, 0)
        diag_end = gl.cdiv(gl.clamp(cta_last + near, 0, upper), TILE_M)
        m_block_max = gl.where((near > 0) & ~has_sink, diag_end, 0)
        m_block_min = gl.minimum(m_block_min, m_block_max)
        window_start = gl.maximum(cta_first + far, 0) // TILE_M
        window_end = gl.cdiv(gl.clamp(cta_last + far + window_size_left, 0, upper), TILE_M)
        m_block_window_max = gl.where(
            has_far & ~has_sink & (cta_first + far < upper), window_end, 0
        )
        m_block_window_min = gl.minimum(gl.maximum(m_block_max, window_start), m_block_window_max)

    if IS_SPLIT_QO:
        # Partition the concatenated diagonal, window and sink ranges without counting gaps.
        num_diag_blocks = m_block_max - m_block_min
        num_window_blocks = m_block_window_max - m_block_window_min
        total_m_blocks = num_diag_blocks + num_window_blocks + m_block_sink_max - m_block_sink_min
        base = total_m_blocks // NUM_SPLITS
        extra = total_m_blocks % NUM_SPLITS
        split_start = split_idx * base + gl.minimum(split_idx, extra)
        split_end = split_start + base + (split_idx < extra).to(gl.int32)
        diagonal = AttnBlockRange(
            m_block_min + gl.minimum(split_start, num_diag_blocks),
            m_block_min + gl.minimum(split_end, num_diag_blocks),
        )
        window_start = split_start - num_diag_blocks
        window_end = split_end - num_diag_blocks
        window = AttnBlockRange(
            m_block_window_min + gl.clamp(window_start, 0, num_window_blocks),
            m_block_window_min + gl.clamp(window_end, 0, num_window_blocks),
        )
        sink = AttnBlockRange(
            m_block_sink_min + gl.maximum(window_start - num_window_blocks, 0),
            m_block_sink_min + gl.maximum(window_end - num_window_blocks, 0),
        )
    else:
        diagonal = AttnBlockRange(m_block_min, m_block_max)
        window = AttnBlockRange(m_block_window_min, m_block_window_max)
        sink = AttnBlockRange(m_block_sink_min, m_block_sink_max)

    return AttnBlockRanges(diagonal, window, sink), fully_visible
