import argparse
from dataclasses import dataclass
from typing import List, Optional

import traceback

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from tabulate import tabulate
from tqdm import tqdm
from triton.testing import do_bench

from attention_backend import (
    SUPPORTED_BACKENDS,
    AttentionBackend,
    get_attention_backend,
)
from benchmark_plot import plot_benchmark_results
from test_utils import (
    BenchmarkConfig,
    format_ms,
    generate_inputs,
    generate_train_configs,
)


@dataclass(frozen=True)
class BwdBenchmarkResult:
    config: BenchmarkConfig
    backend_name: str
    fa_ms: Optional[float] = None
    cudnn_ms: Optional[float] = None
    base_ms: Optional[float] = None
    window_ms: Optional[float] = None
    split_ms: Optional[float] = None
    sparse_ms: Optional[float] = None
    all_ms: Optional[float] = None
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
    backend: AttentionBackend,
    *,
    is_local: bool = False,
    is_sparse: bool = False,
    is_split_qo: bool = False,
    device: str = "cuda",
) -> Optional[float]:
    q, k, v = generate_inputs(
        cfg,
        input_source="synthetic_llm",
        device=device,
        dtype=torch.bfloat16,
        layout="bshd",
    )
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    window_sizes = (
        backend.window_sizes_heuristic(
            cfg.seqlen_k,
            cfg.num_kv_heads,
            device=torch.device(device),
        )
        if is_local
        else None
    )
    try:
        out = backend.flash_attn_func(
            q,
            k,
            v,
            is_causal=cfg.is_causal,
            is_local=is_local,
            is_sparse=is_sparse,
            is_split_qo=is_split_qo,
            softmax_scale=cfg.head_dim**-0.5,
            window_sizes=window_sizes,
            softmax_threshold=1.0 if is_sparse else None,
            is_autotune=False,
            skip_checks=True,
        )
        return _bench_backward(out, (q, k, v))
    except Exception:
        return None


def benchmark_fsa_base_backward(
    cfg: BenchmarkConfig, backend: AttentionBackend, device: str = "cuda"
) -> Optional[float]:
    return _benchmark_fsa_backward(cfg, backend, device=device)


def benchmark_fsa_window_backward(
    cfg: BenchmarkConfig, backend: AttentionBackend, device: str = "cuda"
) -> Optional[float]:
    return _benchmark_fsa_backward(cfg, backend, is_local=True, device=device)


def benchmark_fsa_split_backward(
    cfg: BenchmarkConfig, backend: AttentionBackend, device: str = "cuda"
) -> Optional[float]:
    return _benchmark_fsa_backward(cfg, backend, is_split_qo=True, device=device)


def benchmark_fsa_sparse_backward(
    cfg: BenchmarkConfig, backend: AttentionBackend, device: str = "cuda"
) -> Optional[float]:
    return _benchmark_fsa_backward(cfg, backend, is_sparse=True, device=device)


def benchmark_fsa_all_backward(
    cfg: BenchmarkConfig, backend: AttentionBackend, device: str = "cuda"
) -> Optional[float]:
    return _benchmark_fsa_backward(
        cfg,
        backend,
        is_local=True,
        is_sparse=True,
        is_split_qo=True,
        device=device,
    )


def run_benchmark(
    cfg: BenchmarkConfig,
    backend: AttentionBackend,
    fa_ms: Optional[float],
    cudnn_ms: Optional[float],
) -> BwdBenchmarkResult:
    try:
        return BwdBenchmarkResult(
            config=cfg,
            backend_name=backend.name,
            fa_ms=fa_ms,
            cudnn_ms=cudnn_ms,
            base_ms=benchmark_fsa_base_backward(cfg, backend),
            window_ms=benchmark_fsa_window_backward(cfg, backend),
            split_ms=benchmark_fsa_split_backward(cfg, backend),
            sparse_ms=benchmark_fsa_sparse_backward(cfg, backend),
            all_ms=benchmark_fsa_all_backward(cfg, backend),
        )
    except Exception as exc:
        return BwdBenchmarkResult(
            config=cfg,
            backend_name=backend.name,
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
        "Backend",
        "FA",
        "cuDNN",
        "Base",
        "Window",
        "Split",
        "Sparse",
        "All",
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
            result.backend_name,
        ]
        if result.error_message:
            rows.append(prefix + ["ERR"] * 7)
        else:
            rows.append(
                prefix
                + [
                    format_ms(result.fa_ms),
                    format_ms(result.cudnn_ms),
                    format_ms(result.base_ms),
                    format_ms(result.window_ms),
                    format_ms(result.split_ms),
                    format_ms(result.sparse_ms),
                    format_ms(result.all_ms),
                ]
            )
    print(tabulate(rows, headers=headers, tablefmt="github"))


def parse_args():
    parser = argparse.ArgumentParser(description="FSA backward benchmark")
    parser.add_argument(
        "--backend",
        action="append",
        choices=SUPPORTED_BACKENDS,
        help="Attention backend to benchmark",
    )
    parser.add_argument(
        "--seqlen",
        action="append",
        type=int,
        help="Sequence length to benchmark",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        print("CUDA not available, skipping benchmark.")
        return

    torch.manual_seed(0)
    configs = generate_train_configs(
        batch_sizes=[1],
        num_heads=[32],
        num_kv_heads=[8],
        seqlens=args.seqlen or [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072],
        head_dims=[128],
        is_causal=True,
    )
    backend_names = list(dict.fromkeys(args.backend or SUPPORTED_BACKENDS))
    backends = [get_attention_backend(name) for name in backend_names]

    device_name = torch.cuda.get_device_name(0)
    print(
        f"Running {len(configs)} backward benchmark configurations for "
        f"{', '.join(backend_names)} on {device_name}..."
    )
    results = []
    for config in tqdm(configs, desc="Benchmarking backward"):
        fa_ms = benchmark_fa_backward(config)
        cudnn_ms = benchmark_cudnn_backward(config)
        results.extend(run_benchmark(config, backend, fa_ms, cudnn_ms) for backend in backends)
    print_results(results)
    for backend_name in backend_names:
        backend_results = [r for r in results if r.backend_name == backend_name]
        plot_benchmark_results(backend_results, phase=f"backward_{backend_name}")


if __name__ == "__main__":
    main()
