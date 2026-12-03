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
class FwdBenchmarkResult:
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


def _benchmark_sdpa_forward(
    cfg: BenchmarkConfig,
    backend: SDPBackend,
    device: str = "cuda",
) -> Optional[float]:
    q, k, v = generate_inputs(
        cfg,
        input_source="synthetic_llm",
        device=device,
        dtype=torch.bfloat16,
        layout="bhsd",
    )
    try:
        with sdpa_kernel(backend):

            def fn():
                return torch.nn.functional.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    is_causal=cfg.is_causal,
                    enable_gqa=True,
                )

            return do_bench(fn, warmup=20, rep=100)
    except Exception:
        return None


def benchmark_fa_forward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_sdpa_forward(cfg, SDPBackend.FLASH_ATTENTION, device)


def benchmark_cudnn_forward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_sdpa_forward(cfg, SDPBackend.CUDNN_ATTENTION, device)


def _benchmark_fsa_forward(
    cfg: BenchmarkConfig,
    *,
    is_local: bool = False,
    is_sparse: bool = False,
    is_split_kv: bool = False,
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

        def fn():
            return flash_attn_func(
                q,
                k,
                v,
                is_causal=cfg.is_causal,
                is_local=is_local,
                is_sparse=is_sparse,
                is_split_kv=is_split_kv,
                is_quant=is_quant,
                softmax_scale=cfg.head_dim**-0.5,
                window_sizes=window_sizes,
                softmax_threshold=1.0 if is_sparse else None,
                is_autotune=True,
                skip_checks=True,
                **kwargs,
            )

        return do_bench(fn, warmup=20, rep=100)
    except Exception:
        return None


def benchmark_fsa_base_forward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_fsa_forward(cfg, device=device)


def benchmark_fsa_window_forward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_fsa_forward(cfg, is_local=True, device=device)


def benchmark_fsa_split_forward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_fsa_forward(cfg, is_split_kv=True, device=device)


def benchmark_fsa_quant_forward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_fsa_forward(cfg, is_quant=True, device=device)


def benchmark_fsa_skip_forward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_fsa_forward(cfg, is_sparse=True, device=device)


def benchmark_fsa_all_forward(cfg: BenchmarkConfig, device: str = "cuda") -> Optional[float]:
    return _benchmark_fsa_forward(
        cfg,
        is_local=True,
        is_sparse=True,
        is_split_kv=True,
        is_quant=True,
        device=device,
    )


def run_benchmark(cfg: BenchmarkConfig) -> FwdBenchmarkResult:
    try:
        return FwdBenchmarkResult(
            config=cfg,
            fa_ms=benchmark_fa_forward(cfg),
            cudnn_ms=benchmark_cudnn_forward(cfg),
            fsa_base_ms=benchmark_fsa_base_forward(cfg),
            fsa_window_ms=benchmark_fsa_window_forward(cfg),
            fsa_split_ms=benchmark_fsa_split_forward(cfg),
            fsa_quant_ms=benchmark_fsa_quant_forward(cfg),
            fsa_skip_ms=benchmark_fsa_skip_forward(cfg),
            fsa_all_ms=benchmark_fsa_all_forward(cfg),
        )
    except Exception as exc:
        return FwdBenchmarkResult(
            config=cfg,
            error_message=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def print_results(results: List[FwdBenchmarkResult]) -> None:
    headers = [
        "B",
        "H",
        "H_kv",
        "D",
        "SeqQ",
        "SeqK",
        "Causal",
        "FA (ms)",
        "cuDNN (ms)",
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
    print(f"Running {len(configs)} forward benchmark configurations on {device_name}...")
    results = [run_benchmark(config) for config in tqdm(configs, desc="Benchmarking forward")]
    print_results(results)
    plot_benchmark_results(results, phase="forward")


if __name__ == "__main__":
    main()
