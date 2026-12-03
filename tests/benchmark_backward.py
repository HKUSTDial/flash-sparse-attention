from dataclasses import dataclass
from typing import List, Optional

import traceback

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from tabulate import tabulate
from tqdm import tqdm
from triton.testing import do_bench

from benchmark_plot import plot_benchmark_results
from flash_sparse_attn.ops.triton.interface import flash_attn_func
from flash_sparse_attn.ops.triton.utils import window_sizes_heuristic
from test_utils import (
    BenchmarkConfig,
    format_ms,
    generate_inputs,
    generate_train_configs,
    quantize_fp8,
)


@dataclass(frozen=True)
class BwdBenchmarkResult:
    config: BenchmarkConfig
    fa_ms: Optional[float] = None
    cudnn_ms: Optional[float] = None
    fsa_base_ms: Optional[float] = None
    fsa_window_ms: Optional[float] = None
    fsa_split_ms: Optional[float] = None
    fsa_quant_ms: Optional[float] = None
    fsa_skip_ms: Optional[float] = None
    fsa_all_ms: Optional[float] = None
    error_message: Optional[str] = None


def _bench_backward(out: torch.Tensor, inputs: tuple[torch.Tensor, ...]) -> float:
    dout = torch.randn_like(out)

    def fn():
        for tensor in inputs:
            tensor.grad = None
        out.backward(dout, retain_graph=True)

    return do_bench(fn, warmup=20, rep=100)


def benchmark_fa_backward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    q, k, v = generate_inputs(
        cfg,
        input_source="synthetic_llm",
        device=device,
        dtype=torch.bfloat16,
        layout="bhsd",
    )
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=cfg.is_causal,
                enable_gqa=True,
            )
        dout = torch.randn_like(out)

        def fn():
            q.grad = None
            k.grad = None
            v.grad = None
            out.backward(dout, retain_graph=True)

        return do_bench(fn, warmup=20, rep=100)
    except Exception:
        return None


def benchmark_cudnn_backward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    q, k, v = generate_inputs(
        cfg,
        input_source="synthetic_llm",
        device=device,
        dtype=torch.bfloat16,
        layout="bhsd",
    )
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    try:
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            out = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=cfg.is_causal,
                enable_gqa=True,
            )
        dout = torch.randn_like(out)

        def fn():
            q.grad = None
            k.grad = None
            v.grad = None
            out.backward(dout, retain_graph=True)

        return do_bench(fn, warmup=20, rep=100)
    except Exception:
        return None


def _benchmark_fsa_backward(
    cfg: BenchmarkConfig,
    *,
    is_local: bool = False,
    is_sparse: bool = False,
    is_split_qo: bool = False,
    is_quant: bool = False,
    device: str = "cuda",
) -> Optional[float]:
    q, k, v = generate_inputs(
        cfg,
        input_source="synthetic_llm",
        device=device,
        dtype=torch.bfloat16,
        layout="bshd",
    )
    kwargs = {}
    if is_quant:
        q, query_scale = quantize_fp8(q)
        k, key_scale = quantize_fp8(k)
        v, value_scale = quantize_fp8(v)
        kwargs.update(
            query_scale=query_scale,
            key_scale=key_scale,
            value_scale=value_scale,
        )
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    window_sizes = (
        window_sizes_heuristic(
            cfg.seqlen_k,
            cfg.num_kv_heads,
            device=torch.device(device),
        )
        if is_local
        else None
    )
    try:
        out = flash_attn_func(
            q,
            k,
            v,
            is_causal=cfg.is_causal,
            is_local=is_local,
            is_sparse=is_sparse,
            is_split_qo=is_split_qo,
            is_quant=is_quant,
            softmax_scale=cfg.head_dim**-0.5,
            window_sizes=window_sizes,
            softmax_threshold=1.0 if is_sparse else None,
            is_autotune=True,
            skip_checks=True,
            **kwargs,
        )
        return _bench_backward(out, (q, k, v))
    except Exception:
        return None


def benchmark_fsa_base_backward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_fsa_backward(cfg, device=device)


def benchmark_fsa_window_backward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_fsa_backward(cfg, is_local=True, device=device)


def benchmark_fsa_split_backward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_fsa_backward(cfg, is_split_qo=True, device=device)


def benchmark_fsa_quant_backward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_fsa_backward(cfg, is_quant=True, device=device)


def benchmark_fsa_skip_backward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_fsa_backward(cfg, is_sparse=True, device=device)


def benchmark_fsa_all_backward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_fsa_backward(
        cfg,
        is_local=True,
        is_sparse=True,
        is_split_qo=True,
        is_quant=True,
        device=device,
    )


def run_benchmark(cfg: BenchmarkConfig) -> BwdBenchmarkResult:
    try:
        return BwdBenchmarkResult(
            config=cfg,
            fa_ms=benchmark_fa_backward(cfg),
            cudnn_ms=benchmark_cudnn_backward(cfg),
            fsa_base_ms=benchmark_fsa_base_backward(cfg),
            fsa_window_ms=benchmark_fsa_window_backward(cfg),
            fsa_split_ms=benchmark_fsa_split_backward(cfg),
            fsa_quant_ms=benchmark_fsa_quant_backward(cfg),
            fsa_skip_ms=benchmark_fsa_skip_backward(cfg),
            fsa_all_ms=benchmark_fsa_all_backward(cfg),
        )
    except Exception as exc:
        return BwdBenchmarkResult(
            config=cfg,
            error_message=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def print_results(results: List[BwdBenchmarkResult]) -> None:
    headers = [
        "B",
        "H",
        "H_kv",
        "D",
        "Sq",
        "Sk",
        "Causal",
        "FA",
        "cuDNN",
        "FSA Base",
        "FSA Window",
        "FSA Split",
        "FSA Quant",
        "FSA Skip",
        "FSA All",
    ]
    rows = []
    for result in results:
        config = result.config
        prefix = [
            config.batch_size,
            config.num_heads,
            config.num_kv_heads,
            config.head_dim,
            config.seqlen_q,
            config.seqlen_k,
            config.is_causal,
        ]
        if result.error_message:
            rows.append(prefix + ["ERR"] * 8)
        else:
            rows.append(
                prefix
                + [
                    format_ms(result.fa_ms),
                    format_ms(result.cudnn_ms),
                    format_ms(result.fsa_base_ms),
                    format_ms(result.fsa_window_ms),
                    format_ms(result.fsa_split_ms),
                    format_ms(result.fsa_quant_ms),
                    format_ms(result.fsa_skip_ms),
                    format_ms(result.fsa_all_ms),
                ]
            )
    print(tabulate(rows, headers=headers, tablefmt="github"))


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA not available, skipping benchmark.")
        return

    torch.manual_seed(0)
    configs = generate_train_configs(
        batch_sizes=[1],
        num_heads=[32],
        num_kv_heads=[8],
        seqlens=[1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072],
        head_dims=[128],
        is_causal=True,
    )

    device_name = torch.cuda.get_device_name(0)
    print(f"Running {len(configs)} backward benchmark configurations on {device_name}...")
    results = [run_benchmark(config) for config in tqdm(configs, desc="Benchmarking backward")]
    print_results(results)
    plot_benchmark_results(results, phase="backward")


if __name__ == "__main__":
    main()
