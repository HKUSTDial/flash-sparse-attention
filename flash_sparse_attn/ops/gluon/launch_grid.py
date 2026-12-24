import functools

import triton


def get_lpt_group_size(batch_heads: int, bytes_per_head: int) -> int:
    """
    Get the largest divisor of batch_heads within the power-of-two L2 budget.

    :param batch_heads: total number of heads across the batch
    :type batch_heads: int
    :param bytes_per_head: estimated working set per head in bytes
    :type bytes_per_head: int

    :return: number of heads per LPT group
    """
    capacity = max((50 * 1024 * 1024) // max(bytes_per_head, 1), 1)
    group_size = min(1 << (capacity.bit_length() - 1), max(batch_heads, 1))
    while batch_heads % group_size:
        group_size -= 1
    return group_size


@functools.lru_cache(maxsize=8)
def get_fwd_grid(
    batch_size: int,
    seqlen_q: int,
    num_heads_q: int,
    num_heads_kv: int,
    pack_gqa: bool,
    num_splits: int,
    seqlen_k: int = 0,
    head_dim: int = 0,
    is_lpt: bool = False,
):
    """
    Get the grid function for the forward kernel.

    :param batch_size: batch size
    :type batch_size: int
    :param seqlen_q: sequence length of queries
    :type seqlen_q: int
    :param num_heads_q: number of query heads
    :type num_heads_q: int
    :param num_heads_kv: number of key/value heads
    :type num_heads_kv: int
    :param pack_gqa: whether GQA packing is used
    :type pack_gqa: bool
    :param num_splits: number of KV splits
    :type num_splits: int
    :param seqlen_k: maximum key length for LPT grouping
    :type seqlen_k: int
    :param head_dim: attention head dimension
    :type head_dim: int
    :param is_lpt: group batch heads and traverse M blocks in reverse
    :type is_lpt: bool

    :return grid: grid function
    """

    num_heads = num_heads_kv if pack_gqa else num_heads_q
    num_rows = seqlen_q * (num_heads_q // num_heads_kv) if pack_gqa else seqlen_q
    if is_lpt:
        batch_heads = batch_size * num_heads
        group_size = get_lpt_group_size(batch_heads, seqlen_k * head_dim * 4)

    def grid(META):
        m_blocks = triton.cdiv(num_rows, META["TILE_M"])
        if is_lpt:
            return group_size, m_blocks, batch_heads // group_size * num_splits
        return m_blocks, num_heads, batch_size * num_splits

    return grid


@functools.lru_cache(maxsize=8)
def get_bwd_grid(
    batch_size: int,
    seqlen_k: int,
    num_heads_q: int,
    num_splits: int = 1,
    seqlen_q: int = 0,
    head_dim: int = 0,
    is_lpt: bool = False,
):
    """
    Get the grid function for the backward kernel.

    :param batch_size: batch size
    :type batch_size: int
    :param seqlen_k: sequence length of keys
    :type seqlen_k: int
    :param num_heads_q: number of query heads
    :type num_heads_q: int
    :param num_splits: number of QO splits
    :type num_splits: int
    :param seqlen_q: maximum query length for LPT grouping
    :type seqlen_q: int
    :param head_dim: attention head dimension
    :type head_dim: int
    :param is_lpt: group batch heads and traverse N blocks in ascending order
    :type is_lpt: bool

    :return grid: grid function
    """

    if is_lpt:
        batch_heads = batch_size * num_heads_q
        group_size = get_lpt_group_size(batch_heads, seqlen_q * head_dim * 8)

    def grid(META):
        n_blocks = triton.cdiv(seqlen_k, META["TILE_N"])
        if is_lpt:
            return group_size, n_blocks, batch_heads // group_size * num_splits
        return n_blocks, num_heads_q, batch_size * num_splits

    return grid


@functools.lru_cache(maxsize=8)
def get_fwd_combine_grid(
    batch_size: int,
    seqlen_q: int,
    num_heads_q: int,
):
    """
    Get the grid function for the forward combine kernel.

    :param batch_size: batch size
    :type batch_size: int
    :param seqlen_q: sequence length of queries
    :type seqlen_q: int
    :param num_heads_q: number of query heads
    :type num_heads_q: int

    :return grid: grid function
    """

    def grid(META):
        return (
            triton.cdiv(seqlen_q, META["TILE_M"]),
            batch_size * num_heads_q,
        )

    return grid


@functools.lru_cache(maxsize=8)
def get_bwd_combine_grid(
    batch_size: int,
    seqlen_k: int,
    num_heads_kv: int,
):
    """
    Get the grid function for the backward combine kernel.

    :param batch_size: batch size
    :type batch_size: int
    :param seqlen_k: sequence length of keys
    :type seqlen_k: int
    :param num_heads_kv: number of key/value heads
    :type num_heads_kv: int

    :return grid: grid function
    """

    def grid(META):
        return (
            triton.cdiv(seqlen_k, META["TILE_N"]),
            batch_size * num_heads_kv,
        )

    return grid


@functools.lru_cache(maxsize=8)
def get_bwd_preprocess_grid(
    batch_size: int,
    seqlen_q: int,
    num_heads_q: int,
):
    """
    Get the grid function for the backward preprocess kernel.

    :param batch_size: batch size
    :type batch_size: int
    :param seqlen_q: sequence length of queries
    :type seqlen_q: int
    :param num_heads_q: number of query heads
    :type num_heads_q: int

    :return grid: grid function
    """

    def grid(META):
        return (
            triton.cdiv(seqlen_q, META["TILE_M"]),
            batch_size * num_heads_q,
        )

    return grid


@functools.lru_cache(maxsize=8)
def get_bwd_postprocess_grid(
    batch_size: int,
    seqlen_q: int,
    num_heads_q: int,
):
    """
    Get the grid function for the backward postprocess kernel.

    :param batch_size: batch size
    :type batch_size: int
    :param seqlen_q: sequence length of queries
    :type seqlen_q: int
    :param num_heads_q: number of query heads
    :type num_heads_q: int

    :return grid: grid function
    """

    def grid(META):
        return (
            triton.cdiv(seqlen_q, META["TILE_M"]),
            batch_size * num_heads_q,
        )

    return grid
