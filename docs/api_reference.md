# Backend Guide

Use the package-level API for automatic backend selection. Import a backend explicitly
to compare implementations or use backend-specific features.

## Public API

```python
from flash_sparse_attn import flash_attn_func, flash_attn_varlen_func
```

At import time, the package checks the current CUDA device and selects:

- **Gluon** on NVIDIA SM80, SM90, and SM100 families (compute capability 8.x, 9.x, and 10.x).
- **Triton** on other architectures and when CUDA is unavailable at import time.

Selection does not depend on the inputs. An unsupported head dimension or option does not
trigger a switch to another backend. CuTe is available separately for benchmarking.

| Input format | Query and output | Key and value | LSE (`return_lse=True`) |
|---|---|---|---|
| Fixed length | `[B, Sq, Hq, D]` | `[B, Sk, Hkv, D]` | `[B, Hq, Sq]` |
| Variable length | `[total_q, Hq, D]` | `[total_k, Hkv, D]` | `[Hq, total_q]` |

See the generated [API reference](api.md) for the complete signatures and parameter descriptions.

## Backend Support

| Capability | Gluon | Triton |
|---|:---:|:---:|
| Head dimension (`D`) | 64, 128 | 32, 64, 128, 256 |
| Fixed-length and varlen forward/backward | Yes | Yes |
| Dense, causal, local, and sparse attention | Yes | Yes |
| Split-KV (forward and decode) | Yes | Yes |
| Split-QO (backward) | Yes | Yes |
| PackGQA (`pack_gqa`) | Power-of-two head ratio | Yes |
| Fused quantization (`is_quant`) | No | Yes |
| Autotuning (`is_autotune`) | No | Yes |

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

Pack sequences of lengths 512 and 768 along the token dimension. The cumulative offsets
start at zero and end at the total number of tokens. For self-attention, Q and KV can
share the same offsets.

```python
import torch
from flash_sparse_attn import flash_attn_varlen_func

cu_seqlens = torch.tensor([0, 512, 1280], device="cuda", dtype=torch.int32)
q = torch.randn(1280, 32, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(1280, 8, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn_like(k)

out, lse = flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q=cu_seqlens,
    cu_seqlens_k=cu_seqlens,
    max_seqlen_q=768,
    max_seqlen_k=768,
    is_causal=True,
    return_lse=True,
)
assert out.shape == q.shape
assert lse.shape == (32, 1280)
```

If the packed sequences include padding, pass the valid lengths in `seqused_q` and
`seqused_k` as `int32` tensors of shape `[B]`. The offsets still locate each sequence.

## Decode Example

For `Sq == 1` or `max_seqlen_q == 1`, both backends automatically enable PackGQA and
disable causal masking. The Gluon head ratio restriction applies even if you omit `pack_gqa`.

```python
import torch
from flash_sparse_attn import flash_attn_func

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
