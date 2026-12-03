# 后端指南

[English](api_reference.md) | **简体中文**

Flash Sparse Attention 提供稳定的 package-level API，以及可以显式选择的后端 API。应用代码推荐使用 package-level API；测试、benchmark 或使用后端专用功能时再显式导入后端。

## 公开 API

```python
from flash_sparse_attn import flash_attn_func, flash_attn_varlen_func
```

Package 在导入时自动选择：

- NVIDIA SM80 和 SM90 GPU 使用 **Gluon**。
- 其他架构，以及导入时 CUDA 不可用的环境使用 **Triton**。

两个接口使用一致的 tensor layout：

- Fixed length：`query [B, Sq, Hq, D]`，`key/value [B, Sk, Hkv, D]`。
- Variable length：`query [total_q, Hq, D]`，`key/value [total_k, Hkv, D]`。

完整函数签名和参数说明请参考自动生成的 [API 文档](api.md)。

## 后端支持

| 功能 | Gluon | Triton |
|---|:---:|:---:|
| fixed-length 和 varlen | 支持 | 支持 |
| forward 和 backward | 支持 | 支持 |
| dense、local 和 sparse | 支持 | 支持 |
| split | 支持 | 支持 |
| pack_gqa | 支持 | 支持 |
| fused quant | 不支持 | 支持 |

## 显式选择后端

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

## Fixed-Length 示例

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

## Variable-Length 示例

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

## Decode 示例

```python
q = torch.randn(2, 1, 32, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(2, 4096, 8, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn_like(k)

out = flash_attn_func(q, k, v, is_local=True, is_sparse=True, is_split_kv=True)
```

## 正确性和性能测试

使用共享 correctness suite 测试指定后端：

```bash
python -m pytest tests --backend triton
python -m pytest tests --backend gluon
```

固定后端运行共享 benchmark：

```bash
python tests/benchmark_forward.py --backend gluon
python tests/benchmark_backward.py --backend gluon
python tests/benchmark_decode.py --backend gluon
```
