# Copyright (c) 2026, Jingze Shi.
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.extra import libdevice

from flash_sparse_attn.ops.gluon.blackwell_helpers import exp2_mixed


@gluon.jit
def rcp(
    x: gl.tensor,
    FAST_MATH: gl.constexpr = False,
) -> gl.tensor:
    """
    Compute reciprocal of the input tensor.

    :param x: input tensor
    :type x: tensor
    :param FAST_MATH: boolean flag indicating if fast math approximation should be used
    :type FAST_MATH: bool

    :return: tensor containing reciprocal values of the input
    """
    if FAST_MATH:
        return gl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;",
            constraints="=f,f",
            args=[x],
            dtype=gl.float32,
            is_pure=True,
            pack=1,
        )
    else:
        return 1.0 / x


@gluon.jit
def log2(
    x: gl.tensor,
    FAST_MATH: gl.constexpr = False,
) -> gl.tensor:
    """
    Compute logarithm base 2 of the input tensor.

    :param x: input tensor
    :type x: tensor
    :param FAST_MATH: boolean flag indicating if fast math approximation should be used
    :type FAST_MATH: bool

    :return: tensor containing log2 values of the input
    """
    if FAST_MATH:
        return libdevice.fast_log2f(x)
    else:
        return gl.log2(x)


@gluon.jit
def exp2(
    x: gl.tensor,
    FAST_MATH: gl.constexpr = False,
) -> gl.tensor:
    """
    Compute exponent base 2 of the input tensor.

    :param x: input tensor
    :type x: tensor
    :param FAST_MATH: boolean flag indicating if fast math approximation should be used
    :type FAST_MATH: bool

    :return: tensor containing 2^x values
    """
    if FAST_MATH:
        return gl.inline_asm_elementwise(
            "ex2.approx.ftz.f32 $0, $1;",
            constraints="=f,f",
            args=[x],
            dtype=gl.float32,
            is_pure=True,
            pack=1,
        )
    else:
        return gl.exp2(x)


@gluon.jit
def exp(
    x: gl.tensor,
    FAST_MATH: gl.constexpr = False,
) -> gl.tensor:
    """
    Compute exponential of the input tensor.

    :param x: input tensor
    :type x: tensor
    :param FAST_MATH: boolean flag indicating if fast math approximation should be used
    :type FAST_MATH: bool

    :return: tensor containing e^x values
    """
    log2_e: gl.constexpr = 1.4426950408889634
    return exp2(x * log2_e, FAST_MATH=FAST_MATH)


@gluon.jit
def check_neginf(
    x: gl.tensor,
) -> gl.tensor:
    """
    Replace negative infinity with zero for softmax arithmetic.

    :param x: input tensor
    :type x: tensor

    :return: input tensor with only negative infinity replaced
    """
    return gl.where(x == float("-inf"), 0.0, x)


@gluon.jit
def update_row_scale(
    row_max: gl.tensor,
    row_max_curr: gl.tensor,
    scale_log2: gl.tensor,
    row_skip: gl.tensor = None,
    CHECK_INF: gl.constexpr = False,
    RESCALE_THRESHOLD: gl.constexpr = None,
) -> tuple[gl.tensor, gl.tensor, gl.tensor]:
    """
    Update the running maximum and the scale for the previous row sum and output.

    :param row_max: previous running maximum
    :type row_max: tensor
    :param row_max_curr: maximum score per row of the current tile
    :type row_max_curr: tensor
    :param scale_log2: score scale in log2 units
    :type scale_log2: tensor
    :param row_skip: rows that must not contribute to the online softmax
    :type row_skip: tensor or None
    :param CHECK_INF: replace -inf only in the arithmetic reference
    :type CHECK_INF: bool
    :param RESCALE_THRESHOLD: log2 increase allowed before rescaling, or None to always rescale
    :type RESCALE_THRESHOLD: float or None

    :return row_max_new: updated running maximum
    :return safe_max: reference for computing the current probabilities
    :return row_scale: scale for the previous row sum and output
    """
    if row_skip is not None:
        row_max_curr = gl.where(row_skip, float("-inf"), row_max_curr)

    row_max_new = gl.maximum(row_max, row_max_curr)
    # Keep -inf across fully masked tiles until the first finite score arrives.
    safe_max = check_neginf(row_max_new) if CHECK_INF else row_max_new
    delta = (row_max - safe_max) * scale_log2
    row_scale = exp2(delta)
    if RESCALE_THRESHOLD is not None:
        keep_max = delta >= -RESCALE_THRESHOLD
        row_max_new = gl.where(keep_max, row_max, row_max_new)
        safe_max = gl.where(keep_max, row_max, safe_max)
        row_scale = gl.where(keep_max, 1.0, row_scale)

    if row_skip is not None:
        # Zero P through the softmax bias without changing the running maximum
        safe_max = gl.where(row_skip, float("inf"), safe_max)
    return row_max_new, safe_max, row_scale


@gluon.jit
def accumulate_row_sum(
    row_sum: gl.tensor,
    rP: gl.tensor,
    row_scale: gl.tensor = None,
) -> gl.tensor:
    """
    Accumulate a probability tile or fragment into the running row sum.

    :param row_sum: running sum of shape [M] or four partial sums of shape [M, 4]
    :type row_sum: tensor
    :param rP: FP32 probabilities before conversion to the MMA operand dtype
    :type rP: tensor
    :param row_scale: scale for the previous sum, or None if already applied
    :type row_scale: tensor or None

    :return: updated row sum
    """
    if gl.constexpr(len(row_sum.shape) == 2):
        TILE_M: gl.constexpr = rP.shape[0]
        TILE_N: gl.constexpr = rP.shape[1]
        parts = gl.sum(rP.reshape([TILE_M, TILE_N // 8, 4, 2]).sum(3), 1)
        if row_scale is not None:
            scale_parts = gl.convert_layout(row_scale, gl.SliceLayout(1, parts.type.layout))
            row_sum = row_sum * scale_parts[:, None]
        return row_sum + parts
    else:
        if row_scale is not None:
            row_sum = row_sum * row_scale
        return row_sum + gl.sum(rP, axis=1)


@gluon.jit
def rescale_o(
    acc_O: gl.tensor,
    row_scale: gl.tensor,
) -> gl.tensor:
    """
    Rescale output accumulator by row_scale.

    :param acc_O: output accumulator tensor of shape [TILE_M, TILE_K]
    :type acc_O: tensor
    :param row_scale: scaling factors per row of shape [TILE_M]
    :type row_scale: tensor

    :return acc_O: rescaled output accumulator tensor of shape [TILE_M, TILE_K]
    """
    o_row_layout: gl.constexpr = gl.SliceLayout(1, acc_O.type.layout)
    if row_scale.type.layout != o_row_layout:
        row_scale = gl.convert_layout(row_scale, o_row_layout)
    acc_O *= row_scale[:, None]
    return acc_O


@gluon.jit
def finalize_scale(
    row_sum: gl.tensor,
    value_scale: gl.tensor,
) -> gl.tensor:
    """
    Compute the output normalization scale, using one for empty or invalid rows.

    :param row_sum: final unnormalized probability sum
    :type row_sum: tensor
    :param value_scale: value dequantization scale, or one for unquantized inputs
    :type value_scale: tensor

    :return: per-row scale for the output accumulator
    """
    valid = row_sum > 0.0
    return gl.where(valid, value_scale, 1.0) / gl.where(valid, row_sum, 1.0)


@gluon.jit
def finalize_lse(
    row_max: gl.tensor,
    row_sum: gl.tensor,
    softmax_scale: gl.tensor,
    IS_LOG2: gl.constexpr = False,
    FAST_MATH: gl.constexpr = False,
) -> gl.tensor:
    """
    Compute LSE from the final row statistics.

    :param row_max: running maximum after the last score tile
    :type row_max: tensor
    :param row_sum: final unnormalized probability sum
    :type row_sum: tensor
    :param softmax_scale: score multiplier in the requested logarithm base
    :type softmax_scale: tensor
    :param IS_LOG2: compute base-2 LSE instead of natural-log LSE
    :type IS_LOG2: bool
    :param FAST_MATH: use approximate FTZ log2 for base-2 LSE
    :type FAST_MATH: bool

    :return: per-row LSE, or -inf for empty or invalid rows
    """
    valid = row_sum > 0.0
    safe_sum = gl.where(valid, row_sum, 1.0)
    log_sum = log2(safe_sum, FAST_MATH=FAST_MATH) if IS_LOG2 else gl.log(safe_sum)
    return gl.where(valid, row_max * softmax_scale + log_sum, float("-inf"))


@gluon.jit
def compute_plog2(
    acc_S: gl.tensor,
    scale_log2: gl.tensor,
    row_max: gl.tensor = None,
    rLSE: gl.tensor = None,
) -> gl.tensor:
    """
    Shift forward scores by the running maximum or reconstruct backward log2 probabilities.

    :param acc_S: forward scores [M, N] or backward scores [N, M]
    :type acc_S: tensor
    :param scale_log2: base-2 score multiplier
    :type scale_log2: tensor
    :param row_max: safe per-query maximum for forward score arithmetic
    :type row_max: tensor or None
    :param rLSE: per-query log2 LSE for backward, or None if already folded into the score MMA
    :type rLSE: tensor or None

    :return: base-2 exponents in the score layout
    """
    rPlog2 = acc_S * scale_log2
    if row_max is not None:
        rPlog2 -= row_max[:, None] * scale_log2
    elif rLSE is not None:
        rPlog2 -= rLSE[None, :]
    return rPlog2


@gluon.jit
def compute_p(
    rPlog2: gl.tensor,
    EXP2_GROUP_SIZE: gl.constexpr = 0,
) -> gl.tensor:
    """
    Compute FP32 probabilities for a tile or fragment.

    :param rPlog2: shifted forward scores or backward log2 probabilities
    :type rPlog2: tensor
    :param EXP2_GROUP_SIZE: group size for mixed exp2, or zero to use hardware exp2 throughout
    :type EXP2_GROUP_SIZE: int

    :return: FP32 probabilities in the input layout
    """
    if EXP2_GROUP_SIZE:
        return exp2_mixed(rPlog2, EXP2_GROUP_SIZE)
    return exp2(rPlog2)


@gluon.jit
def compute_ds(
    rP: gl.tensor,
    acc_dP: gl.tensor,
    rdPsum: gl.tensor = None,
) -> gl.tensor:
    """
    Compute the softmax gradient before applying the score scale.

    :param rP: FP32 probabilities in the dP layout
    :type rP: tensor
    :param acc_dP: probability gradient accumulator of shape [TILE_N, TILE_M]
    :type acc_dP: tensor
    :param rdPsum: per-query sum of P * dP, or None if -dPsum is folded into acc_dP
    :type rdPsum: tensor or None

    :return: FP32 score gradient in the dP layout
    """
    if rdPsum is not None:
        acc_dP -= rdPsum[None, :]
    return rP * acc_dP


@gluon.jit
def get_softmax_threshold(
    softmax_threshold: gl.tensor,
    visible_len: gl.tensor,
    IS_LOG2: gl.constexpr = True,
    FAST_MATH: gl.constexpr = True,
) -> gl.tensor:
    """
    Compute the softmax threshold for each query row.

    :param softmax_threshold: dimensionless multiple of uniform attention
    :type softmax_threshold: tensor
    :param visible_len: visible key length per query row
    :type visible_len: tensor
    :param IS_LOG2: return the threshold in the log2 domain
    :type IS_LOG2: bool
    :param FAST_MATH: use approximate FTZ log2
    :type FAST_MATH: bool

    :return: softmax threshold of shape [TILE_M]
    """
    threshold = gl.maximum(gl.minimum(softmax_threshold / visible_len, 1.0), 0.0)
    if not IS_LOG2:
        return threshold
    return log2(threshold, FAST_MATH=FAST_MATH)


@gluon.jit
def score_skip(
    row_max_curr: gl.tensor,
    row_max: gl.tensor,
    row_sum: gl.tensor,
    scale_log2: gl.tensor,
    softmax_threshold_log2: gl.tensor,
    offs_m: gl.tensor = None,
    FAST_MATH: gl.constexpr = True,
) -> tuple[gl.tensor, gl.tensor]:
    """
    Determine which rows can skip the current score tile.

    :param row_max_curr: maximum score per row of the current tile
    :type row_max_curr: tensor
    :param row_max: running maximum values per row of shape [TILE_M]
    :type row_max: tensor
    :param row_sum: running sum values per row of shape [TILE_M]
    :type row_sum: tensor
    :param scale_log2: log2 of the scaling factor to be applied to acc_S
    :type scale_log2: tensor
    :param softmax_threshold_log2: threshold in log2-domain for block-level skip
    :type softmax_threshold_log2: tensor
    :param offs_m: tile-relative logical query indices for prefix reduction
    :type offs_m: tensor or None
    :param FAST_MATH: use approximate FTZ log2
    :type FAST_MATH: bool

    :return row_skip: rows preceding the first required query
    :return is_skip: whether the entire compute partition can skip
    """
    # Compute scaled differences to new row max
    row_max_diff_log2 = (row_max_curr - row_max) * scale_log2

    # Compute approximate final probability with current row max diff and row sum
    row_max_diff_log2 -= log2(row_sum, FAST_MATH=FAST_MATH)

    # A real row must keep its first finite tile
    row_predicates = (
        (softmax_threshold_log2 == float("inf"))
        | (row_max_curr == float("-inf"))
        | ((row_sum > 0.0) & (row_max_diff_log2 < softmax_threshold_log2))
    )

    if offs_m is not None:
        TILE_M: gl.constexpr = offs_m.shape[0]
        indices = gl.where(row_predicates, TILE_M, offs_m)
        row_update_start = gl.min(indices, axis=0)
        row_skip = offs_m < row_update_start
        is_skip = row_update_start == TILE_M
    else:
        row_skip: gl.constexpr = None
        is_skip = gl.all(row_predicates)
    return row_skip, is_skip


@gluon.jit
def prob_skip(
    rPlog2: gl.tensor,
    softmax_threshold_log2: gl.tensor,
) -> gl.tensor:
    """
    Determine whether the current probability can be skipped.

    :param rPlog2: attention probabilities in log2-domain of shape [TILE_M, TILE_N]
    :type rPlog2: tensor
    :param softmax_threshold_log2: threshold in log2-domain for block-level skip
    :type softmax_threshold_log2: tensor

    :return: boolean indicating whether this block can be skipped
    """
    # TODO: In causal backward, later queries can change the block vote and thus
    # earlier queries' gradient contributions. Mask skipped prefixes to -inf in
    # rPlog2 before EXP2 and use the block vote only to skip physical work.
    # Recheck gradient accuracy and P spills when tuning the mask granularity.
    return gl.all(rPlog2 < softmax_threshold_log2[None, :])
