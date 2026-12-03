import importlib
import os

import torch
import triton
from triton.runtime.autotuner import Autotuner as TritonAutotuner

from flash_sparse_attn.ops.triton.utils import alloc_fn


def _guarded_tensor_copy(tensor, guard_bytes):
    if tensor.numel() == 0:
        return tensor.clone(), None
    storage_size = 1 + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    guard_elements = max(guard_bytes // tensor.element_size(), 0)
    storage = torch.empty(
        storage_size + 2 * guard_elements,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    sentinel = 91
    storage.fill_(sentinel)
    copied = storage.as_strided(
        tensor.shape,
        tensor.stride(),
        storage_offset=guard_elements,
    )
    copied.copy_(tensor)
    return copied, (storage, guard_elements, storage_size, sentinel)


def _benchmark_config_worker(
    connection,
    module_name,
    kernel_name,
    arg_names,
    args,
    meta,
    mutated_arg_names,
    guard_bytes,
):
    try:
        device = next(
            (arg.device for arg in args if isinstance(arg, torch.Tensor) and arg.is_cuda),
            None,
        )
        if device is not None:
            torch.cuda.set_device(device)

        isolated_args = list(args)
        guards = []
        for index, (name, arg) in enumerate(zip(arg_names, args)):
            if name in mutated_arg_names and isinstance(arg, torch.Tensor):
                isolated_args[index], guard = _guarded_tensor_copy(arg, guard_bytes)
                if guard is not None:
                    guards.append((name, guard))

        triton.set_allocator(alloc_fn)
        kernel = getattr(importlib.import_module(module_name), kernel_name)

        def kernel_call():
            kernel.run(*isolated_args, **meta)

        timings = triton.testing.do_bench(
            kernel_call,
            quantiles=(0.5, 0.2, 0.8),
        )
        for name, (storage, guard_elements, storage_size, sentinel) in guards:
            prefix_ok = torch.all(storage[:guard_elements] == sentinel)
            suffix_ok = torch.all(storage[guard_elements + storage_size :] == sentinel)
            if not bool(prefix_ok and suffix_ok):
                raise RuntimeError(f"out-of-bounds write detected for {name}")
        result = (True, timings)
    except BaseException as exc:
        result = (False, f"{type(exc).__name__}: {exc}")
    finally:
        connection.send(result)
        connection.close()


def _run_isolated_benchmark(args, timeout):
    context = torch.multiprocessing.get_context(os.getenv("FSA_AUTOTUNE_START_METHOD", "spawn"))
    parent_connection, child_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=_benchmark_config_worker,
        args=(child_connection, *args),
    )
    process.start()
    child_connection.close()

    timed_out = not parent_connection.poll(timeout)
    if not timed_out:
        try:
            result = parent_connection.recv()
        except EOFError:
            result = None
    else:
        process.terminate()
        result = None

    process.join()
    exitcode = process.exitcode
    process.close()
    parent_connection.close()
    if result is None:
        if timed_out:
            return False, f"benchmark timed out after {timeout:g}s"
        return False, f"benchmark exited without a result (status {exitcode})"
    success, payload = result
    if success and exitcode:
        return False, f"benchmark exited with status {exitcode}"
    return success, payload


class SkipFailedAutotuner(TritonAutotuner):
    """
    Benchmark each config in an isolated CUDA process.

    Runtime CUDA failures are sticky within a context, so catching an illegal access in
    the caller cannot safely continue tuning. Failed child processes are assigned
    infinite latency while the parent context remains usable.
    """

    def __init__(self, *args, mutated_arg_names=(), benchmark_timeout=300.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.mutated_arg_names = frozenset(mutated_arg_names)
        self.benchmark_timeout = benchmark_timeout
        self.failed_configs = {}
        self._num_configs = 0

    def prune_configs(self, meta):
        configs = super().prune_configs(meta)
        self.failed_configs.clear()
        self._num_configs = len(configs)
        return configs

    def _bench(self, *args, config, **meta):
        conflicts = meta.keys() & config.kwargs.keys()
        if conflicts:
            raise ValueError(
                f"Conflicting meta-parameters: {', '.join(conflicts)}. "
                "Make sure that you don't re-define auto-tuned symbols."
            )

        current = dict(meta, **config.all_kwargs())
        full_nargs = {**self.nargs, **current}
        grid = current.get("grid")
        if callable(grid):
            current["grid"] = grid(full_nargs)

        # CUDA tensor sharing requires spawn or forkserver. Spawn keeps a failed
        # candidate's CUDA context separate from the caller.
        success, payload = _run_isolated_benchmark(
            (
                self.fn.__module__,
                self.fn.__name__,
                tuple(self.nargs),
                args,
                current,
                self.mutated_arg_names,
                int(os.getenv("FSA_AUTOTUNE_GUARD_BYTES", 4 * 1024 * 1024)),
            ),
            self.benchmark_timeout,
        )
        if success:
            return payload

        self.failed_configs[config] = payload
        if os.getenv("TRITON_PRINT_AUTOTUNING") == "1":
            print(f"Skipping failed autotune config {config}: {payload}")
        if len(self.failed_configs) == self._num_configs:
            failures = "; ".join(
                f"{failed_config}: {error}" for failed_config, error in self.failed_configs.items()
            )
            raise RuntimeError(f"All autotune configs failed isolated benchmarking: {failures}")
        return [float("inf"), float("inf"), float("inf")]


def _autotune_with_failed_config_skip(
    jit_kernel,
    *,
    configs,
    key,
    prune_configs_by,
    mutated_arg_names,
):
    return SkipFailedAutotuner(
        jit_kernel,
        jit_kernel.arg_names,
        configs,
        key,
        reset_to_zero=None,
        restore_value=None,
        prune_configs_by=prune_configs_by,
        mutated_arg_names=mutated_arg_names,
    )


def get_seqlen_bucket(seqlen: int) -> int:
    return min(max(triton.next_power_of_2(max(seqlen, 1)), 128), 1024)


def _get_max_shared_mem():
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)


def _smem_bytes_fwd(tile_m, tile_n, tile_k, num_stages, dtype_bytes):
    resident = tile_m * tile_k * dtype_bytes
    pipelined = 2 * tile_n * tile_k * dtype_bytes * num_stages
    return resident + pipelined


def _smem_bytes_bwd(tile_m, tile_n, tile_k, num_stages, dtype_bytes):
    resident = 2 * tile_n * tile_k * dtype_bytes
    pipelined = 2 * tile_m * tile_k * dtype_bytes * num_stages
    return resident + pipelined


def _prune_fwd_configs(configs, named_args, **kwargs):
    tile_k = kwargs.get("TILE_K", named_args.get("TILE_K", 128))
    dtype_bytes = named_args["Q"].element_size()
    max_smem = _get_max_shared_mem() - 4 * 1024
    pruned = []
    for cfg in configs:
        tm, tn, ns = cfg.kwargs["TILE_M"], cfg.kwargs["TILE_N"], cfg.num_stages
        if _smem_bytes_fwd(tm, tn, tile_k, ns, dtype_bytes) <= max_smem:
            pruned.append(cfg)
    if not pruned:
        pruned = [
            min(
                configs,
                key=lambda c: _smem_bytes_fwd(
                    c.kwargs["TILE_M"],
                    c.kwargs["TILE_N"],
                    tile_k,
                    c.num_stages,
                    dtype_bytes,
                ),
            )
        ]
    return pruned


def _prune_bwd_configs(configs, named_args, **kwargs):
    tile_k = kwargs.get("TILE_K", named_args.get("TILE_K", 128))
    dtype_bytes = named_args["Q"].element_size()
    max_smem = _get_max_shared_mem() - 4 * 1024
    pruned = []
    for cfg in configs:
        tm, tn, ns = cfg.kwargs["TILE_M"], cfg.kwargs["TILE_N"], cfg.num_stages
        if _smem_bytes_bwd(tm, tn, tile_k, ns, dtype_bytes) <= max_smem:
            pruned.append(cfg)
    if not pruned:
        pruned = [
            min(
                configs,
                key=lambda c: _smem_bytes_bwd(
                    c.kwargs["TILE_M"],
                    c.kwargs["TILE_N"],
                    tile_k,
                    c.num_stages,
                    dtype_bytes,
                ),
            )
        ]
    return pruned


def get_fwd_autotune_configs():
    configs = []
    for tile_m in [8, 16, 32, 64, 128]:
        for tile_n in [32, 64, 128]:
            for num_warps in [4, 8]:
                for num_stages in [1, 2]:
                    configs.append(
                        triton.Config(
                            {"TILE_M": tile_m, "TILE_N": tile_n},
                            num_warps=num_warps,
                            num_stages=num_stages,
                            num_ctas=1,
                        )
                    )
    return configs


def get_bwd_autotune_configs():
    configs = []
    for tile_m in [32, 64, 128]:
        for tile_n in [32, 64, 128]:
            for num_warps in [4, 8]:
                for num_stages in [1, 2]:
                    configs.append(
                        triton.Config(
                            {"TILE_M": tile_m, "TILE_N": tile_n},
                            num_warps=num_warps,
                            num_stages=num_stages,
                            num_ctas=1,
                        )
                    )
    return configs


def make_fwd_autotuned_kernel(jit_kernel):
    configs = get_fwd_autotune_configs()
    return _autotune_with_failed_config_skip(
        jit_kernel,
        configs=configs,
        key=[
            "SEQLEN_Q_CACHE",
            "SEQLEN_K_CACHE",
            "TILE_K",
            "QHEAD_PER_KVHEAD",
            "PACK_GQA",
            "IS_CAUSAL",
            "IS_LOCAL",
            "IS_SPARSE",
            "IS_SPLIT_KV",
            "IS_QUANT",
        ],
        prune_configs_by={"early_config_prune": _prune_fwd_configs},
        mutated_arg_names=("Out", "Lse"),
    )


def make_bwd_autotuned_kernel(jit_kernel):
    configs = get_bwd_autotune_configs()
    return _autotune_with_failed_config_skip(
        jit_kernel,
        configs=configs,
        key=[
            "SEQLEN_Q_CACHE",
            "SEQLEN_K_CACHE",
            "TILE_K",
            "QHEAD_PER_KVHEAD",
            "IS_CAUSAL",
            "IS_LOCAL",
            "IS_SPARSE",
            "IS_SPLIT_KV",
            "IS_QUANT",
        ],
        prune_configs_by={"early_config_prune": _prune_bwd_configs},
        mutated_arg_names=("dQaccum", "dK", "dV"),
    )


class AutotunedKernel:
    STRIP_KWARGS = {"TILE_M", "TILE_N", "num_warps", "num_stages", "num_ctas"}

    def __init__(self, autotuned_kernel):
        self._autotuned = autotuned_kernel

    def __getitem__(self, grid):
        autotuned = self._autotuned

        class _Launcher:
            def __call__(_, *args, **kwargs):
                for key in AutotunedKernel.STRIP_KWARGS:
                    kwargs.pop(key, None)
                return autotuned[grid](*args, **kwargs)

        return _Launcher()

    def __getattr__(self, name):
        return getattr(self._autotuned, name)
