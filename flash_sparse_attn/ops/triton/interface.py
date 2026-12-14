from typing import Optional, Tuple, Union

import torch

from flash_sparse_attn.ops.triton.flash_fwd import (
    _flash_attn_forward,
    _flash_attn_varlen_forward,
)
from flash_sparse_attn.ops.triton.flash_bwd import (
    _flash_attn_backward,
    _flash_attn_varlen_backward,
)
from flash_sparse_attn.ops.triton.utils import ensure_contiguous, is_gfx936, is_gfx936_triton37


class FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        is_causal: bool = False,
        is_local: bool = False,
        is_sparse: bool = False,
        is_split_kv: bool = False,
        is_split_qo: bool = False,
        is_quant: bool = False,
        pack_gqa: bool = False,
        softmax_scale: Optional[float] = None,
        window_sizes: Optional[torch.Tensor] = None,
        softmax_threshold: Optional[float] = None,
        num_kv_splits: Optional[int] = None,
        num_qo_splits: Optional[int] = None,
        query_scale: Optional[torch.Tensor] = None,
        key_scale: Optional[torch.Tensor] = None,
        value_scale: Optional[torch.Tensor] = None,
        seqused_k: Optional[torch.Tensor] = None,
        is_autotune: bool = True,
        skip_checks: bool = False,
        return_lse: bool = False,
    ):
        # Set decoding mode if sequence length is 1
        is_causal = False if query.shape[1] == 1 else is_causal
        pack_gqa = True if query.shape[1] == 1 else pack_gqa

        out, lse = _flash_attn_forward(
            query,
            key,
            value,
            is_causal=is_causal,
            is_local=is_local,
            is_sparse=is_sparse,
            is_split_kv=is_split_kv,
            is_quant=is_quant,
            pack_gqa=pack_gqa,
            softmax_scale=softmax_scale,
            window_sizes=window_sizes,
            softmax_threshold=softmax_threshold,
            num_splits=num_kv_splits,
            q_scale=query_scale,
            k_scale=key_scale,
            v_scale=value_scale,
            seqused_k=seqused_k,
            is_autotune=is_autotune,
            skip_checks=skip_checks,
        )

        ctx.save_for_backward(query, key, value, out, lse, seqused_k)
        ctx.is_causal = is_causal
        ctx.is_local = is_local
        ctx.is_sparse = is_sparse
        ctx.is_split_qo = is_split_qo
        ctx.is_quant = is_quant
        ctx.softmax_scale = softmax_scale
        ctx.window_sizes = window_sizes
        ctx.softmax_threshold = softmax_threshold
        ctx.num_qo_splits = num_qo_splits
        ctx.query_scale = query_scale
        ctx.key_scale = key_scale
        ctx.value_scale = value_scale
        ctx.is_autotune = is_autotune
        ctx.skip_checks = skip_checks

        if return_lse:
            # LSE gradient is not supported yet
            ctx.mark_non_differentiable(lse)
            return out, lse
        return out

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dout: torch.Tensor, *args):
        query, key, value, out, lse, seqused_k = ctx.saved_tensors

        dq, dk, dv = _flash_attn_backward(
            query,
            key,
            value,
            out,
            lse,
            dout,
            is_causal=ctx.is_causal,
            is_local=ctx.is_local,
            is_sparse=ctx.is_sparse,
            is_split_qo=ctx.is_split_qo,
            is_quant=ctx.is_quant,
            softmax_scale=ctx.softmax_scale,
            window_sizes=ctx.window_sizes,
            softmax_threshold=ctx.softmax_threshold,
            num_splits=ctx.num_qo_splits,
            q_scale=ctx.query_scale,
            k_scale=ctx.key_scale,
            v_scale=ctx.value_scale,
            seqused_k=seqused_k,
            is_autotune=ctx.is_autotune,
            skip_checks=ctx.skip_checks,
        )

        return dq, dk, dv, *((None,) * 30)


class FlashAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        is_causal: bool = False,
        is_local: bool = False,
        is_sparse: bool = False,
        is_split_kv: bool = False,
        is_split_qo: bool = False,
        is_quant: bool = False,
        pack_gqa: bool = False,
        softmax_scale: Optional[float] = None,
        window_sizes: Optional[torch.Tensor] = None,
        softmax_threshold: Optional[float] = None,
        num_kv_splits: Optional[int] = None,
        num_qo_splits: Optional[int] = None,
        query_scale: Optional[torch.Tensor] = None,
        key_scale: Optional[torch.Tensor] = None,
        value_scale: Optional[torch.Tensor] = None,
        seqused_q: Optional[torch.Tensor] = None,
        seqused_k: Optional[torch.Tensor] = None,
        is_autotune: bool = True,
        skip_checks: bool = False,
        return_lse: bool = False,
    ):
        # Set decoding mode if sequence length is 1
        is_causal = False if max_seqlen_q == 1 else is_causal
        pack_gqa = True if max_seqlen_q == 1 else pack_gqa

        out, lse, softmax_scale = _flash_attn_varlen_forward(
            query,
            key,
            value,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            is_causal=is_causal,
            is_local=is_local,
            is_sparse=is_sparse,
            is_split_kv=is_split_kv,
            is_quant=is_quant,
            pack_gqa=pack_gqa,
            softmax_scale=softmax_scale,
            window_sizes=window_sizes,
            softmax_threshold=softmax_threshold,
            num_splits=num_kv_splits,
            q_scale=query_scale,
            k_scale=key_scale,
            v_scale=value_scale,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            is_autotune=is_autotune,
            skip_checks=skip_checks,
        )

        ctx.save_for_backward(
            query,
            key,
            value,
            out,
            lse,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
        )
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.is_causal = is_causal
        ctx.is_local = is_local
        ctx.is_sparse = is_sparse
        ctx.is_split_qo = is_split_qo
        ctx.is_quant = is_quant
        ctx.softmax_scale = softmax_scale
        ctx.window_sizes = window_sizes
        ctx.softmax_threshold = softmax_threshold
        ctx.num_qo_splits = num_qo_splits
        ctx.query_scale = query_scale
        ctx.key_scale = key_scale
        ctx.value_scale = value_scale
        ctx.is_autotune = is_autotune
        ctx.skip_checks = skip_checks

        if return_lse:
            # LSE gradient is not supported yet
            ctx.mark_non_differentiable(lse)
            return out, lse
        return out

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dout: torch.Tensor, *args):
        (
            query,
            key,
            value,
            out,
            lse,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
        ) = ctx.saved_tensors

        dq, dk, dv = _flash_attn_varlen_backward(
            query,
            key,
            value,
            out,
            lse,
            dout,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=ctx.max_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
            is_causal=ctx.is_causal,
            is_local=ctx.is_local,
            is_sparse=ctx.is_sparse,
            is_split_qo=ctx.is_split_qo,
            is_quant=ctx.is_quant,
            softmax_scale=ctx.softmax_scale,
            window_sizes=ctx.window_sizes,
            softmax_threshold=ctx.softmax_threshold,
            num_splits=ctx.num_qo_splits,
            q_scale=ctx.query_scale,
            k_scale=ctx.key_scale,
            v_scale=ctx.value_scale,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            is_autotune=ctx.is_autotune,
            skip_checks=ctx.skip_checks,
        )

        return dq, dk, dv, *((None,) * 30)


def flash_attn_func(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    is_causal: bool = False,
    is_local: bool = False,
    is_sparse: bool = False,
    is_split_kv: bool = False,
    is_split_qo: bool = False,
    is_quant: bool = False,
    pack_gqa: bool = False,
    softmax_scale: Optional[float] = None,
    window_sizes: Optional[torch.Tensor] = None,
    softmax_threshold: Optional[float] = None,
    num_kv_splits: Optional[int] = None,
    num_qo_splits: Optional[int] = None,
    query_scale: Optional[torch.Tensor] = None,
    key_scale: Optional[torch.Tensor] = None,
    value_scale: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    is_autotune: bool = True,
    skip_checks: bool = False,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Flash attention function that computes the attention output and optionally the logsumexp.

    :param query: Query tensor of shape [batch_size, seqlen_q, num_heads, head_dim].
    :param key: Key tensor of shape [batch_size, seqlen_k, num_kv_heads, head_dim].
    :param value: Value tensor of shape [batch_size, seqlen_k, num_kv_heads, head_dim].
    :param is_causal: Whether to apply a causal mask.
    :param is_local: Whether to enable local attention using window_sizes.
    :param is_sparse: Whether to enable sparse attention using softmax_threshold.
    :param is_split_kv: Whether to enable split-KV for forward occupancy.
    :param is_split_qo: Whether to enable split-QO for backward occupancy.
    :param is_quant: Whether the inputs are quantized. If True, query_scale, key_scale, and value_scale must be provided or will be computed from the input tensors.
    :param pack_gqa: Whether to pack grouped-query attention.
    :param softmax_scale: Optional scaling factor for the softmax. If None, defaults to 1/sqrt(head_dim).
    :param window_sizes: Optional tensor of shape [num_kv_heads, 4] with columns [window_sink, window_left, window_right, window_near] for local attention. If None, a heuristic is used.
    :param softmax_threshold: Optional threshold for sparse attention. If None, a heuristic is used.
    :param num_kv_splits: Optional split count used when split-KV is enabled. If None, a heuristic is used.
    :param num_qo_splits: Optional split count used when split-QO is enabled. If None, a heuristic is used.
    :param query_scale: Optional per-tensor scale for query dequantization.
    :param key_scale: Optional per-tensor scale for key dequantization.
    :param value_scale: Optional per-tensor scale for value dequantization.
    :param seqused_k: Optional tensor of shape [batch_size] indicating the actual sequence lengths for keys/values.
    :param is_autotune: If True, use the cached launch config when present, on cache miss, run autotune and store the selected config. If False, use default launch config.
    :param skip_checks: Whether to skip input validation checks for faster performance.
    :param return_lse: Whether to return the logsumexp tensor for numerical stability analysis. If True, returns a tuple (out, lse). If False, returns only out.

    :returns: If return_lse is False, returns out with shape [batch_size, seqlen_q, num_heads, head_dim]. If return_lse is True, returns a tuple (out, lse), where lse has shape [batch_size, num_heads, seqlen_q].
    """
    if (
        query.ndim == 4
        and query.shape[0] == 1
        and query.shape[2:] == (32, 128)
        and is_gfx936(query.device)
        and key.ndim == 4
        and key.shape[0] == 1
        and key.shape[2:] == (8, 128)
        and value.shape == key.shape
        and all(t.dtype == torch.bfloat16 and t.is_contiguous() and t.device == query.device
                for t in (query, key, value))
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)))
        and not (is_local or is_quant or is_split_qo)
        and all(x is None for x in (num_kv_splits, num_qo_splits, seqused_k, window_sizes,
                                    query_scale, key_scale, value_scale))
        and softmax_scale in (None, 128**-0.5)
    ):
        sq, sk = query.shape[1], key.shape[1]
        if sq == 1 and 1024 <= sk <= 131072 and not is_sparse and softmax_threshold is None:
            from flash_sparse_attn.ops.triton.hygon_decode import decode

            with torch.cuda.device(query.device):
                return decode(query, key, value, return_lse=return_lse)
        if (
            is_causal and not (is_sparse or pack_gqa or is_split_kv)
            and sq == sk and sk in (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
            and softmax_threshold is None
        ):
            if sk in (2048, 4096, 8192, 16384, 32768) and is_gfx936_triton37(query.device):
                from .hygon_prefill_4k import packed_causal_prefill

                with torch.cuda.device(query.device):
                    out, lse = packed_causal_prefill(query, key, value, block_n=64 if sk == 2048 else 32)
                return (out, lse) if return_lse else out
            if sk == 4096:
                from .hygon_prefill_4k import dense_prefill_4k as prefill
            else:
                from .hygon_prefill import dense_causal_prefill as prefill

            with torch.cuda.device(query.device):
                out, lse = prefill(query, key, value)
            return (out, lse) if return_lse else out
        if (
            is_sparse and is_causal and not (pack_gqa or is_split_kv)
            and sq == sk
            and (sk in (4096, 8192, 16384, 32768) or (sk in (1024, 2048) and is_gfx936_triton37(query.device)))
            and (softmax_threshold is None or softmax_threshold in (0.1, 1.0))
        ):
            threshold = 1.0 if softmax_threshold is None else softmax_threshold
            if sk == 4096 and threshold == 1.0 and not is_gfx936_triton37(query.device):
                from .hygon_sparse_prefill_4k import sparse_causal_prefill_4k as sparse_prefill
            else:
                from .hygon_sparse_prefill import sparse_prefill

            with torch.cuda.device(query.device):
                out, lse = sparse_prefill(query, key, value, threshold=threshold)
            return (out, lse) if return_lse else out

    return FlashAttnFunc.apply(
        query,
        key,
        value,
        is_causal,
        is_local,
        is_sparse,
        is_split_kv,
        is_split_qo,
        is_quant,
        pack_gqa,
        softmax_scale,
        window_sizes,
        softmax_threshold,
        num_kv_splits,
        num_qo_splits,
        query_scale,
        key_scale,
        value_scale,
        seqused_k,
        is_autotune,
        skip_checks,
        return_lse,
    )


def flash_attn_varlen_func(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    is_causal: bool = False,
    is_local: bool = False,
    is_sparse: bool = False,
    is_split_kv: bool = False,
    is_split_qo: bool = False,
    is_quant: bool = False,
    pack_gqa: bool = False,
    softmax_scale: Optional[float] = None,
    window_sizes: Optional[torch.Tensor] = None,
    softmax_threshold: Optional[float] = None,
    num_kv_splits: Optional[int] = None,
    num_qo_splits: Optional[int] = None,
    query_scale: Optional[torch.Tensor] = None,
    key_scale: Optional[torch.Tensor] = None,
    value_scale: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    is_autotune: bool = True,
    skip_checks: bool = False,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Flash attention function for variable-length sequences that computes the attention output and optionally the logsumexp.

    :param query: Query tensor of shape [total_seqlen_q, num_heads_q, head_dim].
    :param key: Key tensor of shape [total_seqlen_k, num_heads_kv, head_dim].
    :param value: Value tensor of shape [total_seqlen_k, num_heads_kv, head_dim].
    :param cu_seqlens_q: Cumulative sequence lengths for queries, shape [batch_size + 1].
    :param cu_seqlens_k: Cumulative sequence lengths for keys/values, shape [batch_size + 1].
    :param max_seqlen_q: Maximum sequence length for queries.
    :param max_seqlen_k: Maximum sequence length for keys/values.
    :param is_causal: Whether to apply a causal mask.
    :param is_local: Whether to enable local attention using window_sizes.
    :param is_sparse: Whether to enable sparse attention using softmax_threshold.
    :param is_split_kv: Whether to enable split-KV for forward occupancy.
    :param is_split_qo: Whether to enable split-QO for backward occupancy.
    :param is_quant: Whether the inputs are quantized. If True, query_scale, key_scale, and value_scale must be provided or will be computed from the input tensors.
    :param pack_gqa: Whether to pack grouped-query attention.
    :param window_sizes: Optional tensor of shape [num_kv_heads, 4] with columns [window_sink, window_left, window_right, window_near] for local attention. If None, a heuristic is used.
    :param softmax_threshold: Optional threshold for sparse attention. If None, a heuristic is used.
    :param num_kv_splits: Optional split count used when split-KV is enabled. If None, a heuristic is used.
    :param num_qo_splits: Optional split count used when split-QO is enabled. If None, a heuristic is used.
    :param query_scale: Optional per-tensor scale for query dequantization.
    :param key_scale: Optional per-tensor scale for key dequantization.
    :param value_scale: Optional per-tensor scale for value dequantization.
    :param seqused_q: Optional tensor of shape [total_seqlen_q] indicating the actual sequence lengths for queries. If provided, overrides cu_seqlens_q for masking.
    :param seqused_k: Optional tensor of shape [total_seqlen_k] indicating the actual sequence lengths for keys/values. If provided, overrides cu_seqlens_k for masking.
    :param is_autotune: If True, use the cached launch config when present, on cache miss, run autotune and store the selected config. If False, use default launch config.
    :param skip_checks: Whether to skip input validation checks for faster performance.
    :param return_lse: Whether to return the logsumexp tensor for numerical stability analysis. If True, returns a tuple (out, lse). If False, returns only out.

    :returns: If return_lse is False, returns out with shape [total_seqlen_q, num_heads_q, head_dim]. If return_lse is True, returns a tuple (out, lse), where lse has shape [total_seqlen_q, num_heads_q].
    """
    return FlashAttnVarlenFunc.apply(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        is_causal,
        is_local,
        is_sparse,
        is_split_kv,
        is_split_qo,
        is_quant,
        pack_gqa,
        softmax_scale,
        window_sizes,
        softmax_threshold,
        num_kv_splits,
        num_qo_splits,
        query_scale,
        key_scale,
        value_scale,
        seqused_q,
        seqused_k,
        is_autotune,
        skip_checks,
        return_lse,
    )
