# Backend Guide

**English** | [简体中文](api_reference_zh.md)

Flash Sparse Attention provides a stable package-level API and explicit backend-specific APIs.
The package-level API is recommended for applications; explicit imports are useful for testing,
benchmarking, and backend-specific features.

## Public API

```python
from flash_sparse_attn import flash_attn_func, flash_attn_varlen_func
```

At import time, the package selects:

- **Gluon** on NVIDIA SM80 and SM90 GPUs.
- **Triton** on other architectures and when CUDA is unavailable at import time.

Both functions keep the same tensor layouts:

- Fixed length: `query [B, Sq, Hq, D]`, `key/value [B, Sk, Hkv, D]`.
- Variable length: `query [total_q, Hq, D]`, `key/value [total_k, Hkv, D]`.

See the generated [API reference](api.md) for the complete signatures and parameter descriptions.

## Backend Support

| Capability | Gluon | Triton |
|---|:---:|:---:|
| fixed-length and varlen | Yes | Yes |
| forward and backward | Yes | Yes |
| dense, local, and sparse | Yes | Yes |
| split | Yes | Yes |
| pack_gqa | Yes | Yes |
| fused quant | No | Yes |

## Explicit Backend Selection

```python
from flash_sparse_attn.ops.gluon.interface import (
    flash_attn_func as gluon_flash_attn_func,
    flash_attn_varlen_func as gluon_flash_attn_varlen_func,
)
from flash_sparse_attn.ops.triton.interface import (
    flash_attn_func as triton_flash_attn_func,
    flash_attn_varlen_func as triton_flash_attn_varlen_func,
)
```

## Fixed-Length Example

```python
import torch
from flash_sparse_attn import flash_attn_func

q = torch.randn(2, 4096, 32, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(2, 4096, 8, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn_like(k)

out = flash_attn_func(
    q,
    k,
    v,
    is_causal=True,
    is_local=True,
    is_sparse=True,
    is_split_kv=True,
    is_split_qo=True,
)
```

## Variable-Length Example

```python
from flash_sparse_attn import flash_attn_varlen_func

out = flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_k=cu_seqlens_k,
    max_seqlen_q=max_seqlen_q,
    max_seqlen_k=max_seqlen_k,
    is_causal=True,
    is_local=True,
    is_sparse=True,
    is_split_kv=True,
    is_split_qo=True,
)
```

## Decode Example

```python
q = torch.randn(2, 1, 32, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(2, 4096, 8, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn_like(k)

out = flash_attn_func(q, k, v, is_local=True, is_sparse=True, is_split_kv=True)
```

## Validation and Benchmarking

Run the shared correctness suite against one backend:

```bash
python -m pytest tests --backend triton
python -m pytest tests --backend gluon
```

Run the shared benchmarks with a fixed backend:

```bash
python tests/benchmark_forward.py --backend gluon
python tests/benchmark_backward.py --backend gluon
python tests/benchmark_decode.py --backend gluon
```
