"""Validate and time 4K causal BF16 GQA on Hygon gfx936.

Run `python tests/benchmark_hygon_prefill.py --blasst` from the repository root
with the Hygon FlashAttention package installed. Each output line is JSON.
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flash_attn import flash_attn_func as vendor_fa
from flash_sparse_attn import flash_attn_func
from flash_sparse_attn.ops.triton.flash_fwd import _flash_attn_forward
from test_utils import BenchmarkConfig, generate_inputs


def references(q, k, v):
    length, groups = q.shape[1], q.shape[2] // k.shape[2]
    out = torch.empty_like(q, dtype=torch.float32)
    lse = torch.empty((1, q.shape[2], length), device=q.device, dtype=torch.float32)
    pos = torch.arange(length, device=q.device)
    for kh in range(k.shape[2]):
        heads = slice(kh * groups, (kh + 1) * groups)
        key = k[0, :, kh].float().T
        value = v[0, :, kh].float()
        for start in range(0, length, 256):
            rows = slice(start, start + 256)
            logits = (
                q[0, rows, heads].float().transpose(0, 1) @ key * q.shape[-1] ** -0.5
            )
            logits.masked_fill_(pos[None, :] > pos[rows, None], -torch.inf)
            lse[0, heads, rows] = logits.logsumexp(-1)
            out[0, rows, heads] = (logits.softmax(-1) @ value).transpose(0, 1)
    return out, lse


def compare(out, ref):
    diff = out.float() - ref
    return dict(
        rel_l2=(diff.norm() / ref.norm()).item(), max_abs=diff.abs().max().item()
    )


def benchmark(calls):
    graphs = {}
    records = {name: dict(graph_us=[], eager_us=[]) for name in calls}
    for name, call in calls.items():
        for _ in range(4):
            call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(8):
                y = call()
        graphs[name] = graph, y
    for trial in range(9):
        names = list(calls)
        shift = trial % len(names)
        for name in names[shift:] + names[:shift]:
            call = calls[name]
            graph = graphs[name][0]
            graph.replay()
            torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(6):
                graph.replay()
            b.record()
            b.synchronize()
            records[name]["graph_us"].append(a.elapsed_time(b) * 1000 / 48)
            t0 = perf_counter_ns()
            for _ in range(32):
                call()
            torch.cuda.synchronize()
            records[name]["eager_us"].append((perf_counter_ns() - t0) / 32000)
    return {
        name: {key: median(values) for key, values in record.items()}
        for name, record in records.items()
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["synthetic_llm", "random", "hot", "negative", "mixed", "near_ties"],
        default=["synthetic_llm", "random"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 421])
    parser.add_argument("--no-bench", action="store_true")
    parser.add_argument(
        "--blasst",
        action="store_true",
        help="Include this DTK image's vendor sparse entry at threshold scale one",
    )
    args = parser.parse_args()
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    if arch.split(":")[0] != "gfx936":
        parser.error("This benchmark requires a gfx936 device.")
    torch.backends.cuda.matmul.allow_tf32 = False
    for source in args.sources:
        for seed in args.seeds:
            torch.manual_seed(seed)
            q, k, v = generate_inputs(
                BenchmarkConfig(1, 32, 8, 128, 4096, 4096, True),
                input_source="synthetic_llm" if source == "synthetic_llm" else "random",
            )
            if source == "hot":
                q.mul_(8)
                k.mul_(8)
            elif source == "negative":
                q.abs_().add_(6)
                k.abs_().add_(6).neg_()
            elif source == "near_ties":
                q.mul_(0.03125).add_(6)
                k.mul_(0.03125).add_(6)
            elif source == "mixed":
                q[:, 1024:2048].abs_().add_(7)
                q[:, 2048:3072].abs_().add_(7).neg_()
                k.abs_().add_(2)

            def public(sparse=False, return_lse=False):
                return flash_attn_func(
                    q, k, v, is_causal=True, is_sparse=sparse, return_lse=return_lse
                )

            def generic(sparse=False):
                # Matching tiles keep the generic sparse block predicate comparable.
                return _flash_attn_forward(
                    q,
                    k,
                    v,
                    is_sparse=sparse,
                    is_causal=True,
                    is_autotune=False,
                    tile_m=128,
                    tile_n=64,
                    softmax_threshold=1.0 if sparse else None,
                )

            calls = {
                "dense": public,
                "vendor": lambda: vendor_fa(q, k, v, causal=True),
                "sparse": lambda: public(True),
                "generic_dense": lambda: generic()[0],
                "generic_sparse": lambda: generic(True)[0],
            }
            if args.blasst:
                from flash_attn import flash_attn_func_blasst

                def blasst():
                    output, _ = flash_attn_func_blasst(
                        q, k, v, causal=True, blasst_threshold_scale_factor=1
                    )
                    return output

                calls["blasst"] = blasst
            dense, lse = public(return_lse=True)
            sparse, slse = public(True, True)
            generic_sparse, generic_lse = generic(True)
            sparse_delta = compare(sparse, generic_sparse.float())
            sparse_lse_delta = (slse - generic_lse).abs().max().item()
            assert sparse_delta["rel_l2"] < 0.0002 and sparse_lse_delta < 0.0005, (
                sparse_delta,
                sparse_lse_delta,
            )
            assert torch.equal(dense[0, 0], v[0, 0].repeat_interleave(4, 0))
            ref, rl = references(q, k, v)
            errors = {
                name: compare(out, ref)
                for name, out in (
                    ("dense", dense),
                    ("sparse", sparse),
                    ("vendor", calls["vendor"]()),
                )
            }
            errors["lse_max_abs"] = (lse - rl).abs().max().item()
            assert torch.isfinite(dense).all() and torch.isfinite(lse).all()
            assert (
                errors["dense"]["rel_l2"] < 0.012 and errors["lse_max_abs"] < 0.005
            ), errors
            row = dict(
                source=source,
                seed=seed,
                full_output=errors,
                sparse_vs_generic=sparse_delta,
                sparse_lse_max_abs_vs_generic=sparse_lse_delta,
            )
            if args.blasst:
                row["blasst_repeats_vs_fp32"] = [
                    compare(calls["blasst"](), ref) for _ in range(5)
                ]
            if not args.no_bench:
                row["median_latency_us"] = benchmark(calls)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
