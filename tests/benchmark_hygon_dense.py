"""Compare dense Triton GQA against the flash_attn shipped with Hygon PyTorch."""

import argparse
import statistics
from pathlib import Path
import sys

import torch
from flash_attn import flash_attn_func as native_attention, flash_attn_with_kvcache
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention_backend import get_attention_backend
from test_utils import BenchmarkConfig, generate_inputs


def capture(fn):
    # Decode is measured with a static KV cache and one query token.
    graph = torch.cuda.CUDAGraph()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        output = fn()

    def replay():
        graph.replay()
        return output

    return replay


def backward_call(out, inputs, dout):
    def run():
        for tensor in inputs:
            tensor.grad = None
        out.backward(dout, retain_graph=True)

    return run


def measure(phase, length):
    backward = phase == "backward"
    decode = phase == "decode"
    torch.manual_seed(47 if backward else 0)
    cfg = BenchmarkConfig(1, 32, 8, 128, 1 if decode else length, length, not decode)
    inputs = generate_inputs(cfg, input_source="synthetic_llm", layout="bshd",
                             device="cuda", dtype=torch.bfloat16)
    for tensor in inputs:
        tensor.requires_grad_(backward)
    triton_attention = get_attention_backend("triton").flash_attn_func

    def fsa():
        return triton_attention(*inputs, is_causal=not decode, pack_gqa=decode,
                                is_autotune=False, skip_checks=True)

    def native():
        if decode:
            return flash_attn_with_kvcache(*inputs, causal=False)
        return native_attention(*inputs, causal=True)

    calls = [fsa, native]
    if backward:
        dout = torch.randn_like(inputs[0])
        calls = [backward_call(fn(), inputs, dout) for fn in calls]
    if decode:
        calls = [capture(fn) for fn in calls]
    times = [[], []]
    rounds = 6 if backward and length <= 4096 else 3
    for i in range(rounds):
        for index in (i % 2, 1 - i % 2):
            times[index].append(do_bench(calls[index], warmup=25 if backward else 20,
                                         rep=120 if backward else 100))
    fsa_ms, native_ms = map(statistics.median, times)
    print(f"{phase} {length}: FSA {fsa_ms:.6f} ms, native {native_ms:.6f} ms, "
          f"native/FSA {native_ms / fsa_ms:.3f}x", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prefill", "decode", "backward"])
    parser.add_argument("lengths", type=int, nargs="*",
                        default=[1024, 2048, 4096, 8192, 16384, 32768])
    args = parser.parse_args()
    torch.set_num_threads(1)
    for length in args.lengths:
        measure(args.phase, length)
