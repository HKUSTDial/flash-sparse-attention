<div align="center">
  <img src="https://github.com/HKUSTDial/flash-sparse-attention/releases/download/v2.0.5/logo.png" alt="flash-algo" width="100%">
</div>

<div align="center">


**English** | [简体中文](./README_zh.md)

</div>


Flash-Sparse-Attention is a high-performance trainable sparse attention implementation that combines Flash Attention's memory efficiency with sparse computation for handling extremely long sequences in Transformer models.



# Key Features

> [!NOTE]
> Support for arbitrary mask and bias shapes is available in [this branch](https://github.com/HKUSTDial/flash-sparse-attention/tree/final_mask_version). The current main branch no longer maintains that feature set.

## Supported Features

- Forward and backward passes for dense and sparse attention
- Regular batched inputs and varlen inputs
- Causal attention and local window attention
- Arbitrary combinations of Q and KV sequence lengths
- Grouped Query Attention and Multi Query Attention
- Sparse softmax threshold control
- Flex Local Window Attention with per-head arbitrary window sizes and local ranges
- Split-KV for workload balancing in forward and decode workloads
- Split-QO for workload balancing in backward workloads
- Packed GQA for decode workloads

## Backend Support

| Backend | Selection at import time |
|---|---|
| Gluon | Default on SM80, SM90, and SM100 families |
| Triton | Default on other architectures or when CUDA is unavailable |
| CuTe | Optional for benchmarking; never selected automatically |

[Full API documentation](https://hkustdial.github.io/flash-sparse-attention/)

# Installation

## Requirements

- **Linux**: Ubuntu 22.04 or later
- **Device**: NVIDIA GPU
- **Python**: 3.12 or later
- **PyTorch**: 2.5.1 or later
- **Triton**: current main branch with Gluon support

## Install

Install from PyPI:

```bash
pip install flash-sparse-attn
```

To install from source:

```bash
git clone https://github.com/HKUSTDial/flash-sparse-attention.git
cd flash-sparse-attention
pip install .
```


# Quick Start

## Basic Usage

Below are examples for forward, backward, and decode.

```python
import torch
from flash_sparse_attn import flash_attn_func, flash_attn_varlen_func

dtype = torch.bfloat16
device = torch.device("cuda")
batch_size, seqlen, num_heads, num_kv_heads, head_dim = 2, 4096, 32, 8, 128
```

### Forward

Combine local, sparse, and split.

```python
query = torch.randn(batch_size, seqlen, num_heads, head_dim, dtype=dtype, device=device)
key = torch.randn(batch_size, seqlen, num_kv_heads, head_dim, dtype=dtype, device=device)
value = torch.randn(batch_size, seqlen, num_kv_heads, head_dim, dtype=dtype, device=device)

output = flash_attn_func(
    query, key, value,
    is_causal=True,
    is_sparse=True,
    is_local=True,
    is_split_kv=True,
)
```

### Backward

Combine local, sparse, and split.

```python
query = torch.randn(batch_size, seqlen, num_heads, head_dim, dtype=dtype, device=device, requires_grad=True)
key = torch.randn(batch_size, seqlen, num_kv_heads, head_dim, dtype=dtype, device=device, requires_grad=True)
value = torch.randn(batch_size, seqlen, num_kv_heads, head_dim, dtype=dtype, device=device, requires_grad=True)

output = flash_attn_func(
    query, key, value,
    is_causal=True,
    is_sparse=True,
    is_local=True,
    is_split_qo=True,
)

output.sum().backward()
```

### Decode

Combine local, sparse, and split.

```python
query = torch.randn(batch_size, 1, num_heads, head_dim, dtype=dtype, device=device)
key = torch.randn(batch_size, seqlen, num_kv_heads, head_dim, dtype=dtype, device=device)
value = torch.randn(batch_size, seqlen, num_kv_heads, head_dim, dtype=dtype, device=device)

def fsa_decode_fn():
    return flash_attn_func(
        query, key, value,
        is_local=True,
        is_sparse=True,
        is_split_kv=True,
    )

# Warmup
for _ in range(3):
    fsa_decode_fn()
torch.cuda.synchronize()

# Capture Graph
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    output = fsa_decode_fn()

# Replay
graph.replay()
```

### Explicit Backend Selection

The package-level import is recommended for normal use. Import a backend directly when comparing
implementations or when an application requires Triton-only functionality.

```python
from flash_sparse_attn.ops.gluon.interface import flash_attn_func as gluon_flash_attn_func
from flash_sparse_attn.ops.triton.interface import flash_attn_func as triton_flash_attn_func
```


<!-- # Performance

The following benchmarks cover forward, backward, and decode workloads, using FlashAttention as the baseline.

## NVIDIA GPU


### A100

**Forward Performance**

![Attention forward speed, head dim 128, a100](https://github.com/HKUSTDial/flash-sparse-attention/releases/download/v2.0.5/latency_forward_a100sxm4.png)

**Backward Performance**

![Attention backward speed, head dim 128, a100](https://github.com/HKUSTDial/flash-sparse-attention/releases/download/v2.0.5/latency_backward_a100sxm4.png)

**Decode Performance**

![Attention decode speed, head dim 128, a100](https://github.com/HKUSTDial/flash-sparse-attention/releases/download/v2.0.5/latency_decode_a100sxm4.png)


### H20

**Forward Performance**

![Attention forward speed, head dim 128, h20-3e](https://github.com/HKUSTDial/flash-sparse-attention/releases/download/v2.0.5/latency_forward_h203e.png)

**Backward Performance**

![Attention backward speed, head dim 128, h20-3e](https://github.com/HKUSTDial/flash-sparse-attention/releases/download/v2.0.5/latency_backward_h203e.png)

**Decode Performance**

![Attention decode speed, head dim 128, h20-3e](https://github.com/HKUSTDial/flash-sparse-attention/releases/download/v2.0.5/latency_decode_h203e.png)


### RTX PRO 6000

**Forward Performance**

![Attention forward speed, head dim 128, rtx pro 6000](https://github.com/HKUSTDial/flash-sparse-attention/releases/download/v2.0.5/latency_forward_rtxpro6000.png)

**Backward Performance**

![Attention backward speed, head dim 128, rtx pro 6000](https://github.com/HKUSTDial/flash-sparse-attention/releases/download/v2.0.5/latency_backward_rtxpro6000.png)

**Decode Performance**

![Attention decode speed, head dim 128, rtx pro 6000](https://github.com/HKUSTDial/flash-sparse-attention/releases/download/v2.0.5/latency_decode_rtxpro6000.png) -->


# Benchmarking

Benchmark scripts are located under [tests](tests/), covering forward, backward, and decoding performance.
From the repository root, run `pip install ".[dev]"` for tests or `pip install ".[dev,cute]"` to include CuTe benchmarks.

## Forward Performance

```bash
# Triton backend
python tests/benchmark_forward.py --backend triton

# Gluon backend
python tests/benchmark_forward.py --backend gluon

# CuTe backend
python tests/benchmark_forward_cute.py
```

## Backward Performance

```bash
# Triton backend
python tests/benchmark_backward.py --backend triton

# Gluon backend
python tests/benchmark_backward.py --backend gluon

# CuTe backend
python tests/benchmark_backward_cute.py
```

## Decode Performance

```bash
# Triton backend
python tests/benchmark_decode.py --backend triton

# Gluon backend
python tests/benchmark_decode.py --backend gluon

# CuTe backend
python tests/benchmark_decode_cute.py
```

## Correctness Tests

```bash
python -m pytest tests --backend triton
python -m pytest tests --backend gluon
```


# Citation

If you use FSA in your research, please cite:

```bibtex
@misc{shi2026cowindowattentioncausalcoverage,
      title={CoWindow Attention: Full Causal Coverage Is a Collective Property}, 
      author={Jingze Shi and Zhangyang Peng and Xianduo Li and Yanlin Qi and Xiaotian Lin and Haoxian Chen and Liangdong Wang and Guang Liu and Yuyu Luo},
      year={2026},
      eprint={2609.32704},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2609.32704}, 
}

@misc{shi2026massallocattentionletattention,
      title={MassAlloc Attention: Let Attention Allocate Its Own Compute}, 
      author={Jingze Shi and Zhangyang Peng and Xianduo Li and Yanlin Qi and Xiaotian Lin and Haoxian Chen and Liangdong Wang and Guang Liu and Yuyu Luo},
      year={2026},
      eprint={2609.32712},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2609.32712}, 
}

@misc{shi2025trainabledynamicmasksparse,
      title={Trainable Dynamic Mask Sparse Attention},
      author={Jingze Shi and Yifan Wu and Bingheng Wu and Yiran Peng and Liangdong Wang and Guang Liu and Yuyu Luo},
      year={2025},
      eprint={2508.02124},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2508.02124},
}
```


# Acknowledgments

This project builds upon and integrates several excellent works:

- **[OpenSeek](https://github.com/FlagAI-Open/OpenSeek)** - Kernel development support
- **[Flash-Attention](https://github.com/Dao-AILab/flash-attention)** - Memory-efficient attention computation
- **[NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)** - High-performance matrix operations library

We thank the open-source community for its contributions to efficient Transformer implementations. 🤗
