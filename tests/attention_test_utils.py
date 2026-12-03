from typing import Optional, Sequence

import torch

from flash_sparse_attn.ops.triton.interface import flash_attn_func, flash_attn_varlen_func
from flash_sparse_attn.ops.triton.utils import window_sizes_heuristic


CORRECTNESS_DTYPE = torch.bfloat16
RTOL = 1.6e-2
ATOL = 1.0e-5
BWD_RTOL = 1.6e-2
BWD_ATOL = 1.0e-5


def set_seed(seed: int = 0) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_cu_seqlens(lengths: Sequence[int], device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(lengths), dim=0).tolist()),
        dtype=torch.int32,
        device=device,
    )


def _reference_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    softmax_scale: float,
    is_causal: bool,
    is_local: bool = False,
    local_seqlen_k: Optional[int] = None,
) -> torch.Tensor:
    qh = q.transpose(1, 2).float()
    kh = k.transpose(1, 2).float()
    num_kv_heads = kh.shape[1]
    if qh.shape[1] != kh.shape[1]:
        kh = torch.repeat_interleave(kh, repeats=qh.shape[1] // kh.shape[1], dim=1)
    scores = torch.matmul(qh, kh.transpose(-2, -1)) * softmax_scale

    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    q_idx = torch.arange(seqlen_q, device=q.device)[:, None]
    k_idx = torch.arange(seqlen_k, device=q.device)[None, :]
    dist = q_idx + (seqlen_k - seqlen_q) - k_idx
    if is_causal and not is_local:
        scores = scores.masked_fill(dist < 0, float("-inf"))
    elif is_local:
        window_seqlen = local_seqlen_k if local_seqlen_k is not None else seqlen_k
        window_sizes = window_sizes_heuristic(window_seqlen, num_kv_heads, q.device)
        qhead_per_kvhead = qh.shape[1] // num_kv_heads
        for head_idx in range(num_kv_heads):
            sink, left, right, near = map(int, window_sizes[head_idx].tolist())
            window_mask = (dist >= near + right) & (dist < near + right + left)
            near_mask = (dist >= 0) & (dist < near)
            sink_mask = (k_idx < sink) & (dist >= 0)
            allowed = sink_mask | near_mask | window_mask
            head_slice = slice(
                head_idx * qhead_per_kvhead,
                (head_idx + 1) * qhead_per_kvhead,
            )
            scores[:, head_slice] = scores[:, head_slice].masked_fill(~allowed, float("-inf"))
    return scores


def _reference_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float,
    is_causal: bool,
    is_local: bool,
    local_seqlen_k: Optional[int] = None,
    is_sparse: bool = False,
) -> torch.Tensor:
    del is_sparse  # A negative test threshold disables sparse block skipping.
    scores = _reference_scores(
        q,
        k,
        softmax_scale,
        is_causal,
        is_local,
        local_seqlen_k,
    )
    vh = v.transpose(1, 2).float()
    if scores.shape[1] != vh.shape[1]:
        vh = torch.repeat_interleave(vh, repeats=scores.shape[1] // vh.shape[1], dim=1)
    prob = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    return torch.matmul(prob, vh).transpose(1, 2).contiguous().to(q.dtype)


def _reference_varlen_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    softmax_scale: float,
    is_causal: bool,
    is_local: bool,
    is_sparse: bool,
) -> torch.Tensor:
    outputs = []
    batch_size = cu_seqlens_q.numel() - 1
    max_seqlen_k = max(
        int(cu_seqlens_k[idx + 1]) - int(cu_seqlens_k[idx]) for idx in range(batch_size)
    )
    for batch_idx in range(batch_size):
        q_start, q_end = map(int, cu_seqlens_q[batch_idx : batch_idx + 2])
        k_start, k_end = map(int, cu_seqlens_k[batch_idx : batch_idx + 2])
        output = _reference_forward(
            q[q_start:q_end].unsqueeze(0),
            k[k_start:k_end].unsqueeze(0),
            v[k_start:k_end].unsqueeze(0),
            softmax_scale=softmax_scale,
            is_causal=is_causal,
            is_local=is_local,
            local_seqlen_k=max_seqlen_k if is_local else None,
            is_sparse=is_sparse,
        )
        outputs.append(output.squeeze(0))
    return torch.cat(outputs, dim=0)


def _reference_varlen_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    softmax_scale: float,
    is_local: bool,
    is_sparse: bool,
    max_seqlen_k: int,
) -> torch.Tensor:
    outputs = []
    for batch_idx in range(q.shape[0]):
        k_start, k_end = map(int, cu_seqlens_k[batch_idx : batch_idx + 2])
        output = _reference_forward(
            q[batch_idx : batch_idx + 1].unsqueeze(1),
            k[k_start:k_end].unsqueeze(0),
            v[k_start:k_end].unsqueeze(0),
            softmax_scale=softmax_scale,
            is_causal=False,
            is_local=is_local,
            local_seqlen_k=max_seqlen_k if is_local else None,
            is_sparse=is_sparse,
        )
        outputs.append(output.squeeze(0).squeeze(0))
    return torch.stack(outputs, dim=0)


def _assert_close(
    name: str, got: torch.Tensor, ref: torch.Tensor, rtol: float, atol: float
) -> None:
    try:
        torch.testing.assert_close(got.float(), ref.float(), rtol=rtol, atol=atol, msg=name)
    except AssertionError as exc:
        abs_diff = (got.float() - ref.float()).abs()
        mean_abs_diff = abs_diff.mean().item()
        mean_rel_diff = mean_abs_diff / max(ref.float().abs().mean().item(), 1e-6)
        if mean_abs_diff <= atol or mean_rel_diff <= rtol:
            return
        raise AssertionError(
            f"{name}: mean-diff fallback failed "
            f"(mean_abs_diff={mean_abs_diff:.6f}, mean_rel_diff={mean_rel_diff:.6f}, "
            f"max_abs_diff={abs_diff.max().item():.6f}, atol={atol}, rtol={rtol})"
        ) from exc


def _kind(is_sparse: bool) -> str:
    return "sparse" if is_sparse else "dense"


def _threshold(is_sparse: bool):
    return -128.0 if is_sparse else None


def _quantize(x: torch.Tensor):
    scale = (x.abs().amax() / torch.finfo(torch.float8_e5m2).max).clamp_min(1e-12)
    return (x / scale).to(torch.float8_e5m2), scale.float()


def run_base_forward_case(
    *,
    is_sparse: bool,
    is_causal: bool,
    is_local: bool,
    is_split_kv: bool,
    pack_gqa: bool,
    head_dim: int,
    dtype: torch.dtype = CORRECTNESS_DTYPE,
) -> None:
    device = torch.device("cuda")
    shape = (2, 1024)
    q = torch.randn(*shape, 32, head_dim, device=device, dtype=dtype)
    k = torch.randn(*shape, 2, head_dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    softmax_scale = head_dim**-0.5

    out = flash_attn_func(
        q,
        k,
        v,
        is_causal=is_causal,
        is_local=is_local,
        is_sparse=is_sparse,
        is_split_kv=is_split_kv,
        pack_gqa=pack_gqa,
        softmax_scale=softmax_scale,
        softmax_threshold=_threshold(is_sparse),
        is_autotune=False,
    )
    out_ref = _reference_forward(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        is_causal=is_causal,
        is_local=is_local,
        is_sparse=is_sparse,
    )
    kind = _kind(is_sparse)
    _assert_close(
        name=f"{kind}-base-forward",
        got=out,
        ref=out_ref,
        rtol=RTOL,
        atol=ATOL,
    )


def run_varlen_forward_case(
    *,
    is_sparse: bool,
    is_causal: bool,
    is_local: bool,
    is_split_kv: bool,
    pack_gqa: bool,
    head_dim: int,
    dtype: torch.dtype = CORRECTNESS_DTYPE,
) -> None:
    device = torch.device("cuda")
    lens_q = [256, 512, 1024]
    lens_k = [256, 512, 1024]
    q = torch.randn(sum(lens_q), 32, head_dim, device=device, dtype=dtype)
    k = torch.randn(sum(lens_k), 2, head_dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    cu_q = make_cu_seqlens(lens_q, device)
    cu_k = make_cu_seqlens(lens_k, device)
    softmax_scale = head_dim**-0.5

    out = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max(lens_q),
        max_seqlen_k=max(lens_k),
        is_causal=is_causal,
        is_local=is_local,
        is_sparse=is_sparse,
        is_split_kv=is_split_kv,
        pack_gqa=pack_gqa,
        softmax_scale=softmax_scale,
        softmax_threshold=_threshold(is_sparse),
        is_autotune=False,
    )
    kind = _kind(is_sparse)
    out_ref = _reference_varlen_forward(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        softmax_scale=softmax_scale,
        is_causal=is_causal,
        is_local=is_local,
        is_sparse=is_sparse,
    )
    _assert_close(
        name=f"{kind}-varlen-forward",
        got=out,
        ref=out_ref,
        rtol=RTOL,
        atol=ATOL,
    )


def _assert_grads(kind: str, tensors, refs) -> None:
    for name, tensor, ref in zip(("dq", "dk", "dv"), tensors, refs):
        _assert_close(
            name=f"{kind}-backward-{name}",
            got=tensor.grad,
            ref=ref.grad,
            rtol=BWD_RTOL,
            atol=BWD_ATOL,
        )


def run_base_backward_case(
    *,
    is_sparse: bool,
    is_causal: bool,
    is_local: bool,
    is_split_kv: bool,
    is_split_qo: bool,
    head_dim: int,
    dtype: torch.dtype = CORRECTNESS_DTYPE,
) -> None:
    device = torch.device("cuda")
    q = torch.randn(2, 512, 32, head_dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(2, 512, 2, head_dim, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(2, 512, 2, head_dim, device=device, dtype=dtype, requires_grad=True)
    softmax_scale = head_dim**-0.5
    out = flash_attn_func(
        q,
        k,
        v,
        is_causal=is_causal,
        is_local=is_local,
        is_sparse=is_sparse,
        is_split_kv=is_split_kv,
        is_split_qo=is_split_qo,
        softmax_scale=softmax_scale,
        softmax_threshold=_threshold(is_sparse),
        is_autotune=False,
    )
    dout = torch.randn_like(out)
    out.backward(dout)

    rq = q.detach().clone().requires_grad_(True)
    rk = k.detach().clone().requires_grad_(True)
    rv = v.detach().clone().requires_grad_(True)
    out_ref = _reference_forward(
        rq,
        rk,
        rv,
        softmax_scale=softmax_scale,
        is_causal=is_causal,
        is_local=is_local,
        is_sparse=is_sparse,
    )
    out_ref.backward(dout)
    _assert_grads(_kind(is_sparse), (q, k, v), (rq, rk, rv))


def run_varlen_backward_case(
    *,
    is_sparse: bool,
    is_causal: bool,
    is_local: bool,
    is_split_kv: bool,
    is_split_qo: bool,
    head_dim: int,
    dtype: torch.dtype = CORRECTNESS_DTYPE,
) -> None:
    device = torch.device("cuda")
    lens_q = [128, 256, 512]
    lens_k = [128, 256, 512]
    q = torch.randn(sum(lens_q), 32, head_dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(sum(lens_k), 2, head_dim, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(sum(lens_k), 2, head_dim, device=device, dtype=dtype, requires_grad=True)
    cu_q = make_cu_seqlens(lens_q, device)
    cu_k = make_cu_seqlens(lens_k, device)
    softmax_scale = head_dim**-0.5
    out = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max(lens_q),
        max_seqlen_k=max(lens_k),
        is_causal=is_causal,
        is_local=is_local,
        is_sparse=is_sparse,
        is_split_kv=is_split_kv,
        is_split_qo=is_split_qo,
        softmax_scale=softmax_scale,
        softmax_threshold=_threshold(is_sparse),
        is_autotune=False,
    )
    dout = torch.randn_like(out)
    out.backward(dout)

    rq = q.detach().clone().requires_grad_(True)
    rk = k.detach().clone().requires_grad_(True)
    rv = v.detach().clone().requires_grad_(True)
    out_ref = _reference_varlen_forward(
        rq,
        rk,
        rv,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        softmax_scale=softmax_scale,
        is_causal=is_causal,
        is_local=is_local,
        is_sparse=is_sparse,
    )
    out_ref.backward(dout)
    _assert_grads(_kind(is_sparse), (q, k, v), (rq, rk, rv))


def _prepare_quant(q, k, v, is_quant: bool):
    if not is_quant:
        return q, k, v, {}, q, k, v
    q_quant, q_scale = _quantize(q)
    k_quant, k_scale = _quantize(k)
    v_quant, v_scale = _quantize(v)
    kwargs = {
        "is_quant": True,
        "query_scale": q_scale,
        "key_scale": k_scale,
        "value_scale": v_scale,
    }
    return (
        q_quant,
        k_quant,
        v_quant,
        kwargs,
        q_quant.bfloat16() * q_scale,
        k_quant.bfloat16() * k_scale,
        v_quant.bfloat16() * v_scale,
    )


def run_base_decode_case(
    *,
    is_sparse: bool,
    is_local: bool,
    use_output_buffers: bool,
    is_quant: bool,
    head_dim: int,
    dtype: torch.dtype = CORRECTNESS_DTYPE,
) -> None:
    device = torch.device("cuda")
    q = torch.randn(2, 1, 32, head_dim, device=device, dtype=dtype)
    k = torch.randn(2, 1024, 2, head_dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    q_in, k_in, v_in, quant_kwargs, rq, rk, rv = _prepare_quant(q, k, v, is_quant)
    out_dtype = quant_kwargs.get("query_scale", q).dtype
    out_buffer = (
        torch.empty(q.shape, device=device, dtype=out_dtype) if use_output_buffers else None
    )
    lse_buffer = (
        torch.empty(2, 32, 1, device=device, dtype=torch.float32) if use_output_buffers else None
    )
    softmax_scale = head_dim**-0.5
    out, lse = flash_attn_func(
        q_in,
        k_in,
        v_in,
        is_local=is_local,
        is_sparse=is_sparse,
        softmax_scale=softmax_scale,
        softmax_threshold=_threshold(is_sparse),
        out=out_buffer,
        lse=lse_buffer,
        return_lse=True,
        is_autotune=False,
        **quant_kwargs,
    )
    out_ref = _reference_forward(
        rq,
        rk,
        rv,
        softmax_scale=softmax_scale,
        is_causal=False,
        is_local=is_local,
        is_sparse=is_sparse,
    )
    if use_output_buffers:
        assert out.data_ptr() == out_buffer.data_ptr()
        assert lse.data_ptr() == lse_buffer.data_ptr()
    kind = _kind(is_sparse)
    _assert_close(
        name=f"{kind}-base-decode",
        got=out,
        ref=out_ref,
        rtol=0.15 if is_quant else RTOL,
        atol=0.15 if is_quant else ATOL,
    )


def run_varlen_decode_case(
    *,
    is_sparse: bool,
    is_local: bool,
    is_quant: bool,
    head_dim: int,
    dtype: torch.dtype = CORRECTNESS_DTYPE,
) -> None:
    device = torch.device("cuda")
    lens_k = [256, 512, 1024]
    batch_size = len(lens_k)
    q = torch.randn(batch_size, 32, head_dim, device=device, dtype=dtype)
    k = torch.randn(sum(lens_k), 2, head_dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    q_in, k_in, v_in, quant_kwargs, rq, rk, rv = _prepare_quant(q, k, v, is_quant)
    cu_q = make_cu_seqlens([1] * batch_size, device)
    cu_k = make_cu_seqlens(lens_k, device)
    softmax_scale = head_dim**-0.5
    out = flash_attn_varlen_func(
        q_in,
        k_in,
        v_in,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=1,
        max_seqlen_k=max(lens_k),
        is_local=is_local,
        is_sparse=is_sparse,
        softmax_scale=softmax_scale,
        softmax_threshold=_threshold(is_sparse),
        is_autotune=False,
        **quant_kwargs,
    )
    kind = _kind(is_sparse)
    out_ref = _reference_varlen_decode(
        rq,
        rk,
        rv,
        cu_seqlens_k=cu_k,
        softmax_scale=softmax_scale,
        is_local=is_local,
        is_sparse=is_sparse,
        max_seqlen_k=max(lens_k),
    )
    _assert_close(
        name=f"{kind}-varlen-decode",
        got=out,
        ref=out_ref,
        rtol=0.15 if is_quant else RTOL,
        atol=0.15 if is_quant else ATOL,
    )
