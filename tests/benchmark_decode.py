import argparse
import traceback
from dataclasses import dataclass
from typing import Callable, List, Literal, Optional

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
    generate_decode_configs,
    generate_inputs,
)


BenchmarkMode = Literal["auto", "eager", "graph"]


@dataclass(frozen=True)
class DecBenchmarkResult:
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


def is_cuda_graph_available() -> bool:
    return (
        torch.cuda.is_available()
        and hasattr(torch.cuda, "CUDAGraph")
        and hasattr(torch.cuda, "graph")
    )


def _capture_cuda_graph(fn: Callable[[], object], capture_warmup: int = 3) -> Callable[[], object]:
    current_stream = torch.cuda.current_stream()
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(current_stream)

    static_output = None
    with torch.cuda.stream(capture_stream):
        for _ in range(capture_warmup):
            static_output = fn()

    current_stream.wait_stream(capture_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        static_output = fn()

    current_stream.wait_stream(capture_stream)

    def replay():
        graph.replay()
        return static_output

    return replay


def do_bench_decode(
    fn: Callable[[], object],
    *,
    mode: BenchmarkMode = "auto",
    warmup: int = 20,
    rep: int = 100,
) -> float:
    if mode == "eager":
        return do_bench(fn, warmup=warmup, rep=rep)
    if not is_cuda_graph_available():
        if mode == "graph":
            raise RuntimeError("CUDA Graph is not available")
        return do_bench(fn, warmup=warmup, rep=rep)
    try:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        return do_bench(_capture_cuda_graph(fn), warmup=warmup, rep=rep)
    except Exception:
        if mode == "graph":
            raise
        return do_bench(fn, warmup=warmup, rep=rep)


def _benchmark_sdpa_decode(
    cfg: BenchmarkConfig,
    backend: SDPBackend,
    *,
    seqlen_q: int = 1,
    device: str = "cuda",
    mode: BenchmarkMode = "auto",
) -> Optional[float]:
    backend_config = BenchmarkConfig(
        batch_size=cfg.batch_size,
        num_heads=cfg.num_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        seqlen_q=seqlen_q,
        seqlen_k=cfg.seqlen_k,
        is_causal=cfg.is_causal,
    )
    q, k, v = generate_inputs(
        backend_config,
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

            return do_bench_decode(fn, mode=mode)
    except Exception:
        return None


def benchmark_fa_decode(
    cfg: BenchmarkConfig,
    device: str = "cuda",
    mode: BenchmarkMode = "auto",
) -> Optional[float]:
    return _benchmark_sdpa_decode(
        cfg,
        SDPBackend.FLASH_ATTENTION,
        device=device,
        mode=mode,
    )


def benchmark_cudnn_decode(
    cfg: BenchmarkConfig,
    device: str = "cuda",
    mode: BenchmarkMode = "auto",
) -> Optional[float]:
    return _benchmark_sdpa_decode(
        cfg,
        SDPBackend.CUDNN_ATTENTION,
        seqlen_q=2,
        device=device,
        mode=mode,
    )


def _benchmark_fsa_decode(
    cfg: BenchmarkConfig,
    backend: AttentionBackend,
    *,
    is_local: bool = False,
    is_sparse: bool = False,
    is_split_kv: bool = False,
    device: str = "cuda",
    mode: BenchmarkMode = "auto",
) -> Optional[float]:
    q, k, v = generate_inputs(
        cfg,
        input_source="synthetic_llm",
        device=device,
        dtype=torch.bfloat16,
        layout="bshd",
    )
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

        def fn():
            return backend.flash_attn_func(
                q,
                k,
                v,
                is_local=is_local,
                is_sparse=is_sparse,
                is_split_kv=is_split_kv,
                pack_gqa=True,
                softmax_scale=cfg.head_dim**-0.5,
                window_sizes=window_sizes,
                softmax_threshold=1.0 if is_sparse else None,
                is_autotune=False,
                skip_checks=True,
            )

        return do_bench_decode(fn, mode=mode)
    except Exception:
        return None


def benchmark_fsa_base_decode(
    cfg: BenchmarkConfig,
    backend: AttentionBackend,
    device: str = "cuda",
    mode: BenchmarkMode = "auto",
) -> Optional[float]:
    return _benchmark_fsa_decode(cfg, backend, device=device, mode=mode)


def benchmark_fsa_window_decode(
    cfg: BenchmarkConfig,
    backend: AttentionBackend,
    device: str = "cuda",
    mode: BenchmarkMode = "auto",
) -> Optional[float]:
    return _benchmark_fsa_decode(cfg, backend, is_local=True, device=device, mode=mode)


def benchmark_fsa_split_decode(
    cfg: BenchmarkConfig,
    backend: AttentionBackend,
    device: str = "cuda",
    mode: BenchmarkMode = "auto",
) -> Optional[float]:
    return _benchmark_fsa_decode(cfg, backend, is_split_kv=True, device=device, mode=mode)


def benchmark_fsa_sparse_decode(
    cfg: BenchmarkConfig,
    backend: AttentionBackend,
    device: str = "cuda",
    mode: BenchmarkMode = "auto",
) -> Optional[float]:
    return _benchmark_fsa_decode(cfg, backend, is_sparse=True, device=device, mode=mode)


def benchmark_fsa_all_decode(
    cfg: BenchmarkConfig,
    backend: AttentionBackend,
    device: str = "cuda",
    mode: BenchmarkMode = "auto",
) -> Optional[float]:
    return _benchmark_fsa_decode(
        cfg,
        backend,
        is_local=True,
        is_sparse=True,
        is_split_kv=True,
        device=device,
        mode=mode,
    )


def run_benchmark(
    cfg: BenchmarkConfig,
    backend: AttentionBackend,
    fa_ms: Optional[float],
    cudnn_ms: Optional[float],
    benchmark_mode: BenchmarkMode = "auto",
) -> DecBenchmarkResult:
    try:
        return DecBenchmarkResult(
            config=cfg,
            backend_name=backend.name,
            fa_ms=fa_ms,
            cudnn_ms=cudnn_ms,
            base_ms=benchmark_fsa_base_decode(cfg, backend, mode=benchmark_mode),
            window_ms=benchmark_fsa_window_decode(cfg, backend, mode=benchmark_mode),
            split_ms=benchmark_fsa_split_decode(cfg, backend, mode=benchmark_mode),
            sparse_ms=benchmark_fsa_sparse_decode(cfg, backend, mode=benchmark_mode),
            all_ms=benchmark_fsa_all_decode(cfg, backend, mode=benchmark_mode),
        )
    except Exception as exc:
        return DecBenchmarkResult(
            config=cfg,
            backend_name=backend.name,
            error_message=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def print_results(results: List[DecBenchmarkResult]) -> None:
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
    parser = argparse.ArgumentParser(description="FSA decode benchmark")
    parser.add_argument(
        "--backend",
        action="append",
        choices=SUPPORTED_BACKENDS,
        help="Attention backend to benchmark",
    )
    parser.add_argument(
        "--benchmark-mode",
        default="auto",
        choices=["auto", "eager", "graph"],
        help="Benchmark mode: auto (try CUDA graph), eager, or graph",
    )
    parser.add_argument(
        "--seqlen-k",
        action="append",
        type=int,
        help="KV sequence length to benchmark",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        print("CUDA not available, skipping benchmark.")
        return

    torch.manual_seed(0)
    configs = generate_decode_configs(
        batch_sizes=[1],
        num_heads=[32],
        num_kv_heads=[8],
        seqlens_k=args.seqlen_k or [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072],
        head_dims=[128],
        is_causal=False,
    )
    backend_names = list(dict.fromkeys(args.backend or SUPPORTED_BACKENDS))
    backends = [get_attention_backend(name) for name in backend_names]

    benchmark_mode: BenchmarkMode = args.benchmark_mode
    device_name = torch.cuda.get_device_name(0)
    print(
        f"Running {len(configs)} decode benchmark configurations for "
        f"{', '.join(backend_names)} on {device_name}..."
    )
    print(f"Benchmark mode: {benchmark_mode}")
    results = []
    for config in tqdm(configs, desc="Benchmarking decode"):
        fa_ms = benchmark_fa_decode(config, mode=benchmark_mode)
        cudnn_ms = benchmark_cudnn_decode(config, mode=benchmark_mode)
        results.extend(
            run_benchmark(
                config,
                backend,
                fa_ms,
                cudnn_ms,
                benchmark_mode=benchmark_mode,
            )
            for backend in backends
        )
    print_results(results)
    for backend_name in backend_names:
        backend_results = [r for r in results if r.backend_name == backend_name]
        plot_benchmark_results(backend_results, phase=f"decode_{backend_name}")


if __name__ == "__main__":
    main()
